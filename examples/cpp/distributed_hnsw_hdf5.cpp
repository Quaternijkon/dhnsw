#include "../../hnswlib/hnswlib.h"
#include "hdf5_dataset_utils.h"
#include <iostream>
#include <vector>
#include <numeric>
#include <random>
#include <algorithm>
#include <chrono>
#include <set>
#include <queue>
#include <unordered_map>

using namespace std;
using namespace hnswlib;

// 简单的 KMeans 实现，用于平衡聚类
class KMeans {
public:
    size_t k;
    size_t dim;
    size_t max_iter;
    std::vector<float> centroids;

    KMeans(size_t k, size_t dim, size_t max_iter = 10) : k(k), dim(dim), max_iter(max_iter) {}

    float dist_sq(const float* a, const float* b) {
        float res = 0;
        for (size_t i = 0; i < dim; i++) {
            float d = a[i] - b[i];
            res += d * d;
        }
        return res;
    }

    void train(const float* data, size_t num_points, const std::vector<size_t>& indices) {
        centroids.resize(k * dim, 0);
        for (size_t i = 0; i < k; i++) {
            size_t idx = indices[i % indices.size()];
            std::copy(data + idx * dim, data + (idx + 1) * dim, centroids.begin() + i * dim);
        }

        for (size_t iter = 0; iter < max_iter; iter++) {
            std::vector<int> counts(k, 0);
            std::vector<float> new_centroids(k * dim, 0);

            for (size_t i = 0; i < indices.size(); i++) {
                size_t p_idx = indices[i];
                const float* p = data + p_idx * dim;
                size_t c = predict(p);
                counts[c]++;
                for (size_t d = 0; d < dim; d++) {
                    new_centroids[c * dim + d] += p[d];
                }
            }

            for (size_t c = 0; c < k; c++) {
                if (counts[c] > 0) {
                    for (size_t d = 0; d < dim; d++) {
                        centroids[c * dim + d] = new_centroids[c * dim + d] / counts[c];
                    }
                }
            }
        }
    }

    size_t predict(const float* vec) {
        float min_dist = std::numeric_limits<float>::max();
        size_t best_c = 0;
        for (size_t c = 0; c < k; c++) {
            float d = dist_sq(vec, centroids.data() + c * dim);
            if (d < min_dist) {
                min_dist = d;
                best_c = c;
            }
        }
        return best_c;
    }
};

int main() {
    // 全局参数设置
    size_t P = 31;                 // 聚类数/分片数
    size_t M_GLOBAL = 32;          // 构建时使用的 M 参数
    size_t EF_CONSTRUCTION = 100;  // 构建时的 ef_construction 参数
    size_t EF_SEARCH_UP = 100;     // up_tier 搜索时的 ef
    size_t EF_SEARCH_DOWN = 100;   // down_tier 每个分片搜索时的 ef

    string hdf5_path = "/home/taig/dry/dHNSW/hnswlib/datasets/glove-200-angular.hdf5";

    cout << "Loading test data from " << hdf5_path << "..." << endl;
    Dataset2DFloat train_data;
    Dataset2DFloat test_data;
    Dataset2DInt neighbors_data;
    try {
        train_data = loadHdf5Float2D(hdf5_path, "train");
        test_data = loadHdf5Float2D(hdf5_path, "test");
        neighbors_data = loadHdf5Int2D(hdf5_path, "neighbors");
    } catch(std::exception& e) {
        cerr << "Failed to load dataset: " << e.what() << endl;
        return 1;
    }

    size_t N = train_data.rows;
    size_t dim = train_data.cols;
    size_t num_queries = test_data.rows;

    bool USE_ANGULAR_DISTANCE = true; // 切换距离计算方式: true为Angular (Cosine/IP), false为Euclidean (L2)
    SpaceInterface<float>* space;
    if (USE_ANGULAR_DISTANCE) {
        space = new InnerProductSpace(dim);
        
        cout << "归一化数据集以支持 Angular (Cosine) 距离..." << endl;
        #pragma omp parallel for
        for (size_t i = 0; i < N; i++) {
            float sum = 0;
            for (size_t j = 0; j < dim; j++) sum += train_data.data[i * dim + j] * train_data.data[i * dim + j];
            float norm = std::sqrt(sum);
            if (norm > 1e-6) {
                for (size_t j = 0; j < dim; j++) train_data.data[i * dim + j] /= norm;
            }
        }
        #pragma omp parallel for
        for (size_t i = 0; i < num_queries; i++) {
            float sum = 0;
            for (size_t j = 0; j < dim; j++) sum += test_data.data[i * dim + j] * test_data.data[i * dim + j];
            float norm = std::sqrt(sum);
            if (norm > 1e-6) {
                for (size_t j = 0; j < dim; j++) test_data.data[i * dim + j] /= norm;
            }
        }
    } else {
        space = new L2Space(dim);
    }

    bool USE_L2_KMEANS = false; // 开启: 严格3阶段嵌套骨干构建(独立抽样); 关闭: 原版一锅端
    bool USE_MULTIPLE_ENTRY_POINTS = true; // 是否在 L0 阶段同时馈入所有收集到的 L1 entry_points
    bool DYNAMIC_EF_SEARCH = true;         // 是否根据入口点数量动态分配该分片的 ef_search
    size_t DYNAMIC_EF_BASE = 40;           // 动态 ef 的基础保底值
    size_t DYNAMIC_EF_FACTOR = 4;          // 动态 ef：每一个入口点增加的大小

    size_t SUBSET_SIZE = N / M_GLOBAL; // 子集一 (L1骨干)
    
    std::vector<size_t> indices(N);
    std::iota(indices.begin(), indices.end(), 0);
    std::mt19937 g(100);
    std::shuffle(indices.begin(), indices.end(), g);
    
    std::vector<size_t> up_tier_indices(indices.begin(), indices.begin() + SUBSET_SIZE);
    
    HierarchicalNSW<float>* up_tier_index = new HierarchicalNSW<float>(space, SUBSET_SIZE, M_GLOBAL, EF_CONSTRUCTION);
    KMeans kmeans(P, dim);
    
    if (USE_L2_KMEANS) {
        // 第一步：构建 top-L2 层 (子子集二)
        size_t L2_SUBSET_SIZE = SUBSET_SIZE / M_GLOBAL; // 子子集二 (L2骨干)
        cout << "启用 USE_L2_KMEANS 模式:" << endl;
        cout << "[阶段 1] 抽取子子集二 (大长老, Size: " << L2_SUBSET_SIZE << ") 构建 top-L2 骨干并训练 KMeans..." << endl;
        
        std::vector<size_t> l2_tier_indices(up_tier_indices.begin(), up_tier_indices.begin() + L2_SUBSET_SIZE);
        
        // 我们利用一个仅含 L2 骨干的小型 HNSW 图先强行让其在内部成型，同时作为 kmeans 聚点
        kmeans.train(train_data.data.data(), N, l2_tier_indices);
        
        cout << "[阶段 2] 用子子集二 (大长老) 优先铺垫 L1，然后接入剩余的子集一 (小长老，Size: " << SUBSET_SIZE << ")..." << endl;
        // 先用子子集二构建L1骨干连接保证连通性
        #pragma omp parallel for
        for (size_t i = 0; i < L2_SUBSET_SIZE; ++i) {
            size_t point_id = l2_tier_indices[i];
            up_tier_index->addPoint(train_data.data.data() + point_id * dim, point_id);
            // 避免并发 addPoint 重复添加，子集一插入时跳过前 L2_SUBSET_SIZE 个
        }
        
        // 再用子集一完成L1层构建
        #pragma omp parallel for
        for (size_t i = L2_SUBSET_SIZE; i < SUBSET_SIZE; ++i) {
            size_t point_id = up_tier_indices[i];
            up_tier_index->addPoint(train_data.data.data() + point_id * dim, point_id);
        }
        cout << "top-L1 分层骨干图构建完成。" << endl;
        
    } else {
        // 原版一锅端
        cout << "构建 up_tier (Size: " << SUBSET_SIZE << ")..." << endl;
        #pragma omp parallel for
        for (size_t i = 0; i < SUBSET_SIZE; ++i) {
            size_t point_id = up_tier_indices[i];
            up_tier_index->addPoint(train_data.data.data() + point_id * dim, point_id);
        }
        cout << "up_tier 构建完成。" << endl;
        cout << "训练 KMeans 进行聚类区分分片..." << endl;
        kmeans.train(train_data.data.data(), N, up_tier_indices);
    }

    // 计算 up_tier 每个点所属的聚类 (基于所属的 L2 分区)
    std::vector<int> point_to_shard(N, -1);
#pragma omp parallel for
    for (size_t i = 0; i < up_tier_indices.size(); ++i) {
        size_t point_id = up_tier_indices[i];
        size_t shard_id = kmeans.predict(train_data.data.data() + point_id * dim);
        point_to_shard[point_id] = shard_id;
    }

    // 将所有剩余的 L0 数据映射到分片
    // 方法: 对于不是 up_tier 的点（L0 层独有的点），通过在 up_tier 中搜索其最接近的点，由其决定其所属的 shard
    cout << "分配所有数据到 down_tier 分片..." << endl;
    up_tier_index->setEf(10); // 随便选一个用于找入口点的 ef

    // 预统计每个分配的 shard 数据大小
    std::vector<size_t> shard_counts(P, 0);

    #pragma omp parallel for
    for (size_t i = 0; i < N; ++i) {
        if (point_to_shard[i] == -1) {
            auto up_q_res = up_tier_index->searchKnn(train_data.data.data() + i * dim, 1);
            if (!up_q_res.empty()) {
                labeltype ep_label = up_q_res.top().second;
                point_to_shard[i] = point_to_shard[ep_label];
// removed
// removed
// removed
// removed
// removed
// removed
// removed
// removed
            } else {
                point_to_shard[i] = i % P; // Fallback
            }
        }
    }

    for (size_t i = 0; i < N; ++i) {
        shard_counts[point_to_shard[i]]++;
    }

    // 3. 构建 down_tier: 将数据划分到各个独立分片中进行本地 HNSW 构建
    cout << "构建 down_tier 各分片..." << endl;
    std::vector<HierarchicalNSW<float>*> shards(P, nullptr);
    for (size_t p = 0; p < P; ++p) {
        cout << "Shard " << p << " size: " << shard_counts[p] << endl;
        cout << "Shard " << p << " size: " << shard_counts[p] << endl;
        if(shard_counts[p] > 0) {
            shards[p] = new HierarchicalNSW<float>(space, shard_counts[p], M_GLOBAL, EF_CONSTRUCTION);
        }
    }

    std::vector<tableint> per_shard_inserted_count(P, 0);
    // 串行分配（可改成并行）
    if (USE_L2_KMEANS) {
        cout << "[阶段 3] 优先将子集一 (小长老) 骨干注入各自的 L0 分片保证骨干连通性..." << endl;
        #pragma omp parallel for
        for (size_t i = 0; i < SUBSET_SIZE; ++i) {
            size_t point_id = up_tier_indices[i];
            int target_shard = point_to_shard[point_id];
            if (target_shard >= 0 && target_shard < P && shards[target_shard] != nullptr) {
                shards[target_shard]->addPoint(train_data.data.data() + point_id * dim, point_id);
            }
        }
        
        cout << "然后注入剩余所有数据全集完成 L0 层的构建..." << endl;
        // 标记所有骨干点，避免后面重复插入
        std::vector<bool> is_up_tier(N, false);
        for(size_t pid : up_tier_indices) is_up_tier[pid] = true;
        
        #pragma omp parallel for
        for (size_t i = 0; i < N; ++i) {
            if (!is_up_tier[i]) {
                int target_shard = point_to_shard[i];
                if (target_shard >= 0 && target_shard < P && shards[target_shard] != nullptr) {
                    shards[target_shard]->addPoint(train_data.data.data() + i * dim, i);
                }
            }
        }
    } else {
        #pragma omp parallel for
        for (size_t i = 0; i < N; ++i) {
            int target_shard = point_to_shard[i];
            if (target_shard >= 0 && target_shard < P && shards[target_shard] != nullptr) {
                shards[target_shard]->addPoint(train_data.data.data() + i * dim, i);
            }
        }
    }
    cout << "down_tier 各分片构建完成。" << endl;

    // 4. 执行两段式查询
    cout << "开启搜索查询测试..." << endl;
    up_tier_index->setEf(EF_SEARCH_UP);
    
    for (size_t p = 0; p < P; ++p) {
        if (shards[p]) shards[p]->setEf(EF_SEARCH_DOWN);
    }

    size_t k_nearest = 10;
    size_t hits = 0;
    size_t total_visited_shards = 0;
    double sum_avg_l0_hops_per_visited_shard = 0.0;
    
    // 清零上层与各分片的 hops 统计
    up_tier_index->metric_hops = 0;
    up_tier_index->metric_distance_computations = 0;
    up_tier_index->metric_hops_l0 = 0;
    up_tier_index->metric_distance_computations_l0 = 0;
    for (size_t p = 0; p < P; ++p) {
        if (shards[p]) {
            shards[p]->metric_hops = 0;
            shards[p]->metric_distance_computations = 0;
            shards[p]->metric_hops_l0 = 0;
            shards[p]->metric_distance_computations_l0 = 0;
        }
    }

    auto start_time = std::chrono::high_resolution_clock::now();

    #pragma omp parallel for reduction(+:hits, total_visited_shards, sum_avg_l0_hops_per_visited_shard)
    for (size_t q = 0; q < num_queries; ++q) {
        const float* query = test_data.data.data() + q * dim;

        // 第一步：在 up_tier 中搜索，并选出发往的 shard
        auto up_q_res = up_tier_index->searchKnn(query, EF_SEARCH_UP); 
        
        std::vector<std::pair<float, labeltype>> candidates;
        while (!up_q_res.empty()) {
            candidates.push_back(up_q_res.top());
            up_q_res.pop();
        }
        std::reverse(candidates.begin(), candidates.end()); // 按距离从小到大排序

        // 提取每个分片的 entry_point (L1传下来的那些点)
        std::unordered_map<int, std::vector<labeltype>> shard_to_eps;
        for (const auto& cand : candidates) {
            int shard = point_to_shard[cand.second];
            if (!USE_MULTIPLE_ENTRY_POINTS) {
                if (shard_to_eps.find(shard) == shard_to_eps.end()) {
                    shard_to_eps[shard].push_back(cand.second); // 只保留最近的
                }
            } else {
                shard_to_eps[shard].push_back(cand.second); // 保留全部
            }
        }
        
        total_visited_shards += shard_to_eps.size();

        // 第二步：在对应的 L0 partition 分区上执行真正的搜索，并以 L1 传递的具体点作 entry_point
        std::priority_queue<std::pair<float, labeltype>> final_results;
        
        long local_query_l0_hops = 0;
        size_t query_visited_shards = 0;

        for (const auto& kv : shard_to_eps) {
            int p_shard = kv.first;
            const auto& ep_global_labels = kv.second;

            if (p_shard >= 0 && p_shard < P && shards[p_shard]) {
                std::vector<tableint> internal_eps;
                for (labeltype ep : ep_global_labels) {
                    auto it = shards[p_shard]->label_lookup_.find(ep);
                    if (it != shards[p_shard]->label_lookup_.end()) {
                        internal_eps.push_back(it->second);
                    }
                }
                
                if (!internal_eps.empty()) {
                    long shard_l0_hops = 0;
                    size_t actual_ef_search = EF_SEARCH_DOWN;
                    if (DYNAMIC_EF_SEARCH) {
                        actual_ef_search = DYNAMIC_EF_BASE + DYNAMIC_EF_FACTOR * internal_eps.size();
                    }
                    
                    auto shard_res = shards[p_shard]->searchBaseLayerST_MultiEP<true, true>(
                        internal_eps, 
                        query, 
                        actual_ef_search, nullptr, nullptr, &shard_l0_hops
                    );
                    
                    
                    query_visited_shards += 1;
                    local_query_l0_hops += shard_l0_hops;

                    // shard_res 里的 second 是 internal_id，需转换为 global_label
                    while (!shard_res.empty()) {
                        auto item = shard_res.top();
                        shard_res.pop();
                        labeltype global_label = shards[p_shard]->getExternalLabel(item.second);
                        final_results.push(std::make_pair(item.first, global_label));
                        if (final_results.size() > k_nearest) {
                            final_results.pop(); // 保持只有 top K
                        }
                    }
                }
            }
        }

        // 计算召回率
        std::vector<labeltype> retrieved_ids;
        while (!final_results.empty()) {
            retrieved_ids.push_back(final_results.top().second);
            final_results.pop();
        }

        if (query_visited_shards > 0) {
            sum_avg_l0_hops_per_visited_shard += ((double)local_query_l0_hops / (double)query_visited_shards);
        }

        for (size_t i = 0; i < k_nearest; i++) {
            int gt_label = neighbors_data.data[q * neighbors_data.cols + i];
            if (std::find(retrieved_ids.begin(), retrieved_ids.end(), gt_label) != retrieved_ids.end()) {
                hits++;
            }
        }
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    double qps = num_queries / std::chrono::duration<double>(end_time - start_time).count();
    double recall = (double)hits / (num_queries * k_nearest);

    cout << "=== 测试结果 ===" << endl;
    cout << "QPS: " << qps << endl;
    cout << "Recall@" << k_nearest << ": " << recall << endl;
    cout << "Avg Visited Shards per Query: " << (double)total_visited_shards / num_queries << " (out of " << P << ")" << endl;

    // 汇总并计算 avg_hops_per_query
    unsigned long total_up_hops = up_tier_index->metric_hops;
    unsigned long total_up_hops_l0 = up_tier_index->metric_hops_l0;
    unsigned long total_up_dist_comps = up_tier_index->metric_distance_computations;

    unsigned long total_down_hops = 0;
    unsigned long total_down_hops_l0 = 0;
    unsigned long total_down_dist_comps = 0;

    for (size_t p = 0; p < P; ++p) {
        if (shards[p]) {
            total_down_hops += shards[p]->metric_hops;
            total_down_hops_l0 += shards[p]->metric_hops_l0;
            total_down_dist_comps += shards[p]->metric_distance_computations;
        }
    }
    
    double avg_up_hops = (double)total_up_hops / num_queries;
    double avg_up_hops_l0 = (double)total_up_hops_l0 / num_queries;
    double avg_down_hops = (double)total_down_hops / num_queries;
    double avg_down_hops_l0 = (double)total_down_hops_l0 / num_queries;
    
    double avg_total_hops = avg_up_hops + avg_down_hops;
    double avg_total_hops_l0 = avg_up_hops_l0 + avg_down_hops_l0;
    double avg_total_dist_comp = (double)(total_up_dist_comps + total_down_dist_comps) / num_queries;

    double final_avg_l0_hops_per_visited_shard = sum_avg_l0_hops_per_visited_shard / num_queries;

    cout << "Avg Hops per Query (Total): " << avg_total_hops << endl;
    cout << "  - 非底层 Avg Hops per Query: " << (avg_total_hops - avg_total_hops_l0) << endl;
    cout << "  - 底层 Avg Hops per Query: " << avg_total_hops_l0 << endl;
    cout << "  - 底层每个访问的分片平均 Avg Hops: " << final_avg_l0_hops_per_visited_shard << endl;
    cout << "平均每个query发生的距离计算次数: " << avg_total_dist_comp << endl;

    // 清理内存
    delete up_tier_index;
    for (auto shard : shards) {
        if (shard) delete shard;
    }

    return 0;
}
