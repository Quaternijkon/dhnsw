#include "../../hnswlib/hnswlib.h"
#include "hdf5_dataset_utils.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <queue>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>
#include <atomic>

namespace {

size_t getEnvSizeOrDefault(const char* name, size_t default_value) {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') {
        return default_value;
    }
    char* endptr = nullptr;
    unsigned long long parsed = std::strtoull(value, &endptr, 10);
    if (endptr == value || *endptr != '\0') {
        throw std::runtime_error(std::string("Invalid integer for env ") + name + ": " + value);
    }
    return static_cast<size_t>(parsed);
}

std::string getEnvStringOrDefault(const char* name, const std::string& default_value) {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') {
        return default_value;
    }
    return std::string(value);
}

template <typename dist_t>
hnswlib::tableint descendFromTopToLevel(
    hnswlib::HierarchicalNSW<dist_t>* index,
    const void* data_point,
    int target_level_exclusive) {
    hnswlib::tableint curr_obj = index->enterpoint_node_;
    dist_t curdist = index->fstdistfunc_(
        data_point,
        index->getDataByInternalId(curr_obj),
        index->dist_func_param_);

    for (int level = index->maxlevel_; level > target_level_exclusive; --level) {
        bool changed = true;
        while (changed) {
            changed = false;
            auto* data = index->get_linklist(curr_obj, level);
            int size = index->getListCount(data);
            auto* datal = reinterpret_cast<hnswlib::tableint*>(data + 1);
            for (int i = 0; i < size; ++i) {
                hnswlib::tableint cand = datal[i];
                if (cand >= index->max_elements_) {
                    throw std::runtime_error("Invalid candidate id while descending upper layers");
                }
                dist_t d = index->fstdistfunc_(
                    data_point,
                    index->getDataByInternalId(cand),
                    index->dist_func_param_);
                if (d < curdist) {
                    curdist = d;
                    curr_obj = cand;
                    changed = true;
                }
            }
        }
    }

    return curr_obj;
}

// 修复点 1：重命名并修改骨架节点的插入逻辑，允许其连接到 Level 0
template <typename dist_t>
hnswlib::tableint addPointStage1(
    hnswlib::HierarchicalNSW<dist_t>* index,
    const void* data_point,
    hnswlib::labeltype label,
    int forced_level) {
    
    std::unique_lock<std::mutex> lock_label(index->getLabelOpMutex(label));

    hnswlib::tableint cur_c = 0;
    {
        std::unique_lock<std::mutex> lock_table(index->label_lookup_lock);
        if (index->label_lookup_.find(label) != index->label_lookup_.end()) {
            throw std::runtime_error("Duplicate label in addPointStage1");
        }
        if (index->cur_element_count >= index->max_elements_) {
            throw std::runtime_error("The number of elements exceeds the specified limit");
        }
        cur_c = index->cur_element_count;
        index->cur_element_count++;
        index->label_lookup_[label] = cur_c;
    }

    std::unique_lock<std::mutex> lock_el(index->link_list_locks_[cur_c]);
    const int curlevel = forced_level;
    index->element_levels_[cur_c] = curlevel;

    std::unique_lock<std::mutex> templock(index->global);
    int maxlevelcopy = index->maxlevel_;
    if (curlevel <= maxlevelcopy) {
        templock.unlock();
    }

    hnswlib::tableint curr_obj = index->enterpoint_node_;
    hnswlib::tableint enterpoint_copy = index->enterpoint_node_;

    // 修复点 2：避免使用越界的 memset，直接调用安全的 API 初始化 Level 0 邻居列表
    std::memcpy(index->getExternalLabeLp(cur_c), &label, sizeof(hnswlib::labeltype));
    std::memcpy(index->getDataByInternalId(cur_c), data_point, index->data_size_);
    index->setListCount(index->get_linklist0(cur_c), 0); 

    if (curlevel > 0) {
        index->linkLists_[cur_c] = static_cast<char*>(std::malloc(index->size_links_per_element_ * curlevel + 1));
        if (index->linkLists_[cur_c] == nullptr) {
            throw std::runtime_error("Not enough memory: addPointStage1 failed to allocate linklist");
        }
        std::memset(index->linkLists_[cur_c], 0, index->size_links_per_element_ * curlevel + 1);
    } else {
        index->linkLists_[cur_c] = nullptr;
    }

    if (static_cast<int>(curr_obj) != -1) {
        if (curlevel < maxlevelcopy) {
            curr_obj = descendFromTopToLevel(index, data_point, curlevel);
        }

        const bool ep_deleted = index->isMarkedDeleted(enterpoint_copy);
        // 修复点 3：将 level >= 1 改为 level >= 0，强制骨架节点连通底层网络
        for (int level = std::min(curlevel, maxlevelcopy); level >= 0; --level) { 
            auto top_candidates = index->searchBaseLayer(curr_obj, data_point, level);
            if (ep_deleted) {
                top_candidates.emplace(
                    index->fstdistfunc_(data_point, index->getDataByInternalId(enterpoint_copy), index->dist_func_param_),
                    enterpoint_copy);
                if (top_candidates.size() > index->ef_construction_) {
                    top_candidates.pop();
                }
            }
            curr_obj = index->mutuallyConnectNewElement(data_point, cur_c, top_candidates, level, false);
        }
    } else {
        index->enterpoint_node_ = cur_c;
        index->maxlevel_ = curlevel;
    }

    if (curlevel > maxlevelcopy) {
        index->enterpoint_node_ = cur_c;
        index->maxlevel_ = curlevel;
    }

    return cur_c;
}

template <typename dist_t>
hnswlib::tableint addPointLevel0Only(
    hnswlib::HierarchicalNSW<dist_t>* index,
    const void* data_point,
    hnswlib::labeltype label) {
    std::unique_lock<std::mutex> lock_label(index->getLabelOpMutex(label));

    hnswlib::tableint cur_c = 0;
    {
        std::unique_lock<std::mutex> lock_table(index->label_lookup_lock);
        if (index->label_lookup_.find(label) != index->label_lookup_.end()) {
            throw std::runtime_error("Duplicate label in addPointLevel0Only");
        }
        if (index->cur_element_count >= index->max_elements_) {
            throw std::runtime_error("The number of elements exceeds the specified limit");
        }
        cur_c = index->cur_element_count;
        index->cur_element_count++;
        index->label_lookup_[label] = cur_c;
    }

    std::unique_lock<std::mutex> lock_el(index->link_list_locks_[cur_c]);
    index->element_levels_[cur_c] = 0;
    index->linkLists_[cur_c] = nullptr;

    hnswlib::tableint enterpoint_copy = index->enterpoint_node_;

    // 修复点 4：同样替换掉越界的 memset
    std::memcpy(index->getExternalLabeLp(cur_c), &label, sizeof(hnswlib::labeltype));
    std::memcpy(index->getDataByInternalId(cur_c), data_point, index->data_size_);
    index->setListCount(index->get_linklist0(cur_c), 0);

    if (static_cast<int>(enterpoint_copy) != -1) {
        hnswlib::tableint curr_obj = descendFromTopToLevel(index, data_point, 0);
        auto top_candidates = index->searchBaseLayer(curr_obj, data_point, 0);
        if (index->isMarkedDeleted(enterpoint_copy)) {
            top_candidates.emplace(
                index->fstdistfunc_(data_point, index->getDataByInternalId(enterpoint_copy), index->dist_func_param_),
                enterpoint_copy);
            if (top_candidates.size() > index->ef_construction_) {
                top_candidates.pop();
            }
        }
        if (!top_candidates.empty()) {
            index->mutuallyConnectNewElement(data_point, cur_c, top_candidates, 0, false);
        }
    } else {
        index->enterpoint_node_ = cur_c;
        index->maxlevel_ = 0;
    }

    return cur_c;
}

}  // namespace

int main() {
    const std::string dataset_path = "/home/taig/dry/dHNSW/hnswlib/datasets/sift-128-euclidean.hdf5";
    int M = 32;                 
    int ef_construction = 100;  
    int ef_search = 40;         
    int k = 10;                  
    std::string metric = getEnvStringOrDefault("HNSW_METRIC", "l2");
    if (metric != "angular" && metric != "l2") {
        throw std::runtime_error("HNSW_METRIC must be 'angular' or 'l2'");
    }

    std::cout << "Loading dataset: " << dataset_path << std::endl;
    Dataset2DFloat train = loadHdf5Float2D(dataset_path, "train");
    Dataset2DFloat test = loadHdf5Float2D(dataset_path, "test");
    Dataset2DInt neighbors = loadHdf5Int2D(dataset_path, "neighbors");
    if (train.cols != test.cols) {
        throw std::runtime_error("Train/Test dimension mismatch in HDF5 dataset");
    }
    if (neighbors.rows != test.rows) {
        throw std::runtime_error("Neighbors/Test row count mismatch in HDF5 dataset");
    }

    size_t max_elements_cap = getEnvSizeOrDefault("HNSW_MAX_ELEMENTS", train.rows);
    size_t max_queries_cap = getEnvSizeOrDefault("HNSW_MAX_QUERIES", test.rows);
    if (max_elements_cap == 0 || max_queries_cap == 0) {
        throw std::runtime_error("HNSW_MAX_ELEMENTS and HNSW_MAX_QUERIES must be > 0");
    }
    size_t max_elements_used = std::min(train.rows, max_elements_cap);
    size_t query_count_used = std::min(test.rows, max_queries_cap);

    std::cout << "Train vectors: " << train.rows << ", dim=" << train.cols << std::endl;
    std::cout << "Test vectors: " << test.rows << ", using queries=" << query_count_used << std::endl;
    std::cout << "Using build elements: " << max_elements_used << std::endl;
    std::cout << "Metric: " << metric << std::endl;

    if (metric == "angular") {
        auto norm_begin = std::chrono::steady_clock::now();
        normalizeRowsL2(train.data, train.rows, train.cols);
        normalizeRowsL2(test.data, test.rows, test.cols);
        auto norm_end = std::chrono::steady_clock::now();
        std::cout << "Normalization seconds: "
                  << std::fixed << std::setprecision(4)
                  << std::chrono::duration<double>(norm_end - norm_begin).count() << std::endl;
    }

    int dim = static_cast<int>(train.cols);
    int max_elements = static_cast<int>(max_elements_used);

    hnswlib::SpaceInterface<float>* space = nullptr;
    if (metric == "angular") {
        space = new hnswlib::InnerProductSpace(dim);
    } else {
        space = new hnswlib::L2Space(dim);
    }
    auto* alg_hnsw = new hnswlib::HierarchicalNSW<float>(space, max_elements, M, ef_construction);
    alg_hnsw->setEf(ef_search);

    std::mt19937 rng(47);
    auto build_begin = std::chrono::steady_clock::now();
    const int build_log_interval = 50000;

    int sample_count = std::max(1, max_elements / std::max(1, M));
    std::vector<int> ids(max_elements);
    std::iota(ids.begin(), ids.end(), 0);
    std::shuffle(ids.begin(), ids.end(), rng);

    std::vector<char> is_sampled(max_elements, 0);
    for (int i = 0; i < sample_count; ++i) {
        is_sampled[ids[i]] = 1;
    }

    // Stage 1: 使用带有 Level 0 连通性的自定义插入方法
#pragma omp parallel for
    for (int i = 0; i < sample_count; ++i) {
        int id = ids[i];
        int forced_level = alg_hnsw->getRandomLevel(alg_hnsw->mult_) + 1;
        addPointStage1<float>(alg_hnsw, train.data.data() + static_cast<size_t>(id) * dim, id, forced_level);
        if ((i + 1) % build_log_interval == 0 || i + 1 == sample_count) {
            auto now = std::chrono::steady_clock::now();
            double elapsed = std::chrono::duration<double>(now - build_begin).count();
            double ips = static_cast<double>(i + 1) / std::max(1e-9, elapsed);
            std::cout << "Build stage1 progress: " << (i + 1) << "/" << sample_count
                      << " (" << std::fixed << std::setprecision(2)
                      << (100.0 * (i + 1) / sample_count) << "%), "
                      << "insert/s=" << ips << std::endl;
        }
    }

    // Stage 2: 只需插入非采样点，它们会自动连接到包含 Stage 1 骨架节点的网络中
    std::atomic<int> stage2_done(0);
    #pragma omp parallel for
    for (int i = 0; i < max_elements; ++i) {
        if (is_sampled[i]) {
            // 修复点 5：彻底删除 connectExistingPointAtLevel0。
            // 因为骨架节点在 Stage 1 已经完全融入网络，这里直接跳过即可。
            stage2_done++;
            continue; 
        } else {
            addPointLevel0Only<float>(alg_hnsw, train.data.data() + static_cast<size_t>(i) * dim, i);
        }
        stage2_done++;
        if (stage2_done % build_log_interval == 0 || stage2_done == max_elements) {
            auto now = std::chrono::steady_clock::now();
            double elapsed = std::chrono::duration<double>(now - build_begin).count();
            double ips = static_cast<double>(stage2_done) / std::max(1e-9, elapsed);
            std::cout << "Build stage2 progress: " << stage2_done << "/" << max_elements
                      << " (" << std::fixed << std::setprecision(2)
                      << (100.0 * stage2_done / std::max(1, max_elements)) << "%), "
                      << "insert/s=" << ips << std::endl;
        }
    }
    std::cout << "Build stage2 done (global L0 for all points)." << std::endl;

    auto build_end = std::chrono::steady_clock::now();
    double build_sec = std::chrono::duration<double>(build_end - build_begin).count();
    std::cout << "Build seconds: " << std::fixed << std::setprecision(4) << build_sec << "\n";

    auto run_search_benchmark = [&](const char* tag) {
        alg_hnsw->metric_hops = 0;
        alg_hnsw->metric_distance_computations = 0;
        alg_hnsw->metric_hops_l0 = 0;
        alg_hnsw->metric_distance_computations_l0 = 0;
        double recall_sum = 0.0;
        const size_t query_count = query_count_used;
        const size_t eval_k = std::min(static_cast<size_t>(k), neighbors.cols);

        auto t0 = std::chrono::steady_clock::now();
        const size_t query_log_interval = 2000;
#pragma omp parallel for reduction(+:recall_sum)
        for (size_t i = 0; i < query_count; ++i) {
            auto result = alg_hnsw->searchKnn(test.data.data() + i * static_cast<size_t>(dim), static_cast<size_t>(k));

            std::unordered_set<int> pred_set;
            while (!result.empty()) {
                pred_set.insert(static_cast<int>(result.top().second));
                result.pop();
            }

            size_t overlap = 0;
            for (size_t j = 0; j < eval_k; ++j) {
                int gt = neighbors.data[i * neighbors.cols + j];
                if (pred_set.find(gt) != pred_set.end()) {
                    overlap++;
                }
            }
            recall_sum += static_cast<double>(overlap) / static_cast<double>(eval_k);

            if ((i + 1) % query_log_interval == 0 || i + 1 == query_count) {
                std::cout << tag << " query progress: " << (i + 1) << "/" << query_count << std::endl;
            }
        }
        auto t1 = std::chrono::steady_clock::now();

        double elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
        double qps = static_cast<double>(query_count) / elapsed_sec;
        double avg_hops = static_cast<double>(alg_hnsw->metric_hops.load()) / static_cast<double>(query_count);
        double avg_hops_l0 = static_cast<double>(alg_hnsw->metric_hops_l0.load()) / static_cast<double>(query_count);
        double avg_distance_computations = static_cast<double>(alg_hnsw->metric_distance_computations.load()) / static_cast<double>(query_count);
        double recall_at_k = recall_sum / static_cast<double>(query_count);

        std::cout << tag << " recall@" << eval_k << ": " << std::fixed << std::setprecision(4) << recall_at_k << "\n";
        std::cout << tag << " QPS: " << std::fixed << std::setprecision(2) << qps << "\n";
        std::cout << tag << " 非底层avg_hops_per_query: " << std::fixed << std::setprecision(2) << (avg_hops - avg_hops_l0) << "\n";
        std::cout << tag << " 底层avg_hops_per_query: " << std::fixed << std::setprecision(2) << avg_hops_l0 << "\n";
        std::cout << tag << " 平均每个query发生的距离计算次数: " << std::fixed << std::setprecision(2) << avg_distance_computations << "\n";
    };

    run_search_benchmark("In-memory");

    std::string hnsw_path = "hnsw_two_stage.bin";
    alg_hnsw->saveIndex(hnsw_path);
    delete alg_hnsw;

    alg_hnsw = new hnswlib::HierarchicalNSW<float>(space, hnsw_path);
    alg_hnsw->setEf(ef_search);
    run_search_benchmark("Deserialized");

    delete alg_hnsw;
    delete space;
    return 0;
}