#include "../../hnswlib/hnswlib.h"
#include "hdf5_dataset_utils.h"

#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <unordered_set>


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


int main() {
    const std::string dataset_path = "/home/taig/dry/dHNSW/hnswlib/datasets/glove-200-angular.hdf5";
    int M = 32;                 // Tightly connected with internal dimensionality of the data
    int ef_construction = 100;  // Controls index search speed/build speed tradeoff
    int ef_search = 2000;         // Controls search accuracy/speed tradeoff
    int k = 10;                  // Search top-k for recall@k
    std::string metric = getEnvStringOrDefault("HNSW_METRIC", "angular");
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
        // Angular metric in hnswlib maps to normalized vectors + inner product space.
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

    // Initing index
    hnswlib::HierarchicalNSW<float>* alg_hnsw = new hnswlib::HierarchicalNSW<float>(space, max_elements, M, ef_construction);
    alg_hnsw->setEf(ef_search);

    // Add data to index
    auto build_begin = std::chrono::steady_clock::now();
    const int build_log_interval = 50000;
#pragma omp parallel for
    for (int i = 0; i < max_elements; i++) {
        alg_hnsw->addPoint(train.data.data() + static_cast<size_t>(i) * dim, i);
        if ((i + 1) % build_log_interval == 0 || i + 1 == max_elements) {
            auto now = std::chrono::steady_clock::now();
            double elapsed = std::chrono::duration<double>(now - build_begin).count();
            double ips = static_cast<double>(i + 1) / std::max(1e-9, elapsed);
            std::cout << "Build progress: " << (i + 1) << "/" << max_elements
                      << " (" << std::fixed << std::setprecision(2)
                      << (100.0 * (i + 1) / max_elements) << "%), "
                      << "insert/s=" << ips << std::endl;
        }
    }
    auto build_end = std::chrono::steady_clock::now();
    double build_sec = std::chrono::duration<double>(build_end - build_begin).count();
    std::cout << "Build seconds: " << std::fixed << std::setprecision(4) << build_sec << "\n";

    auto run_search_benchmark = [&](const char* tag) {
        alg_hnsw->metric_hops = 0;
        alg_hnsw->metric_hops_l0 = 0;
        alg_hnsw->metric_distance_computations = 0;
        alg_hnsw->metric_distance_computations_l0 = 0;
        
        double recall_sum = 0.0;
        const size_t query_count = query_count_used;
        const size_t eval_k = std::min(static_cast<size_t>(k), neighbors.cols);

        auto t0 = std::chrono::steady_clock::now();
        const size_t query_log_interval = 2000;
#pragma omp parallel for reduction(+:recall_sum)
        for (size_t i = 0; i < query_count; i++) {
            std::priority_queue<std::pair<float, hnswlib::labeltype>> result =
                alg_hnsw->searchKnn(test.data.data() + i * static_cast<size_t>(dim), static_cast<size_t>(k));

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

    // Serialize index
    std::string hnsw_path = "hnsw.bin";
    alg_hnsw->saveIndex(hnsw_path);
    delete alg_hnsw;

    // Deserialize index and check recall
    alg_hnsw = new hnswlib::HierarchicalNSW<float>(space, hnsw_path);
    alg_hnsw->setEf(ef_search);
    run_search_benchmark("Deserialized");

    delete alg_hnsw;
    delete space;
    return 0;
}
