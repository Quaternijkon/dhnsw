#include "hnswlib/hnswlib.h"
#include "examples/cpp/hdf5_dataset_utils.h"
#include <iostream>
#include <vector>
#include <numeric>
#include <random>
#include <algorithm>
#include <chrono>
#include <set>
#include <queue>
#include <unordered_map>
#include <cstdlib>
#include <map>
#include <fstream>
#include <cmath>
#include <omp.h>
#include <metis.h>

using namespace std;
using namespace hnswlib;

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

        std::vector<float> min_dists(indices.size(), std::numeric_limits<float>::max());
        size_t first_idx = indices[rand() % indices.size()];
        std::copy(data + first_idx * dim, data + (first_idx + 1) * dim, centroids.begin());

        for (size_t i = 1; i < k; i++) {
            float total_dist = 0;
            for (size_t j = 0; j < indices.size(); j++) {
                float d = dist_sq(data + indices[j] * dim, &centroids[(i - 1) * dim]);
                if (d < min_dists[j]) min_dists[j] = d;
                total_dist += min_dists[j];
            }
            float r = (rand() / (float)RAND_MAX) * total_dist;
            float curr_sum = 0;
            size_t next_idx = indices[0];
            for (size_t j = 0; j < indices.size(); j++) {
                curr_sum += min_dists[j];
                if (curr_sum >= r) {
                    next_idx = indices[j];
                    break;
                }
            }
            std::copy(data + next_idx * dim, data + (next_idx + 1) * dim, centroids.begin() + i * dim);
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

    std::vector<int> predict_balanced(const float* data, const std::vector<size_t>& indices, const std::vector<size_t>& point_weights) {
        size_t n = indices.size();
        std::vector<int> assignments(n, -1);
        std::vector<std::pair<float, std::pair<size_t, size_t>>> dists;

        for (size_t i = 0; i < n; i++) {
            size_t p_idx = indices[i];
            for (size_t c = 0; c < k; c++) {
                float d = dist_sq(data + p_idx * dim, centroids.data() + c * dim);
                dists.push_back({d, {i, c}});
            }
        }
        std::sort(dists.begin(), dists.end());

        size_t total_weight = 0;
        for (size_t w : point_weights) total_weight += w;
        size_t target_weight_per_cluster = total_weight / k + 1;

        std::vector<size_t> cluster_weight(k, 0);
        for (auto& item : dists) {
            size_t i = item.second.first;
            size_t c = item.second.second;
            if (assignments[i] == -1) {
                if (cluster_weight[c] + point_weights[i] <= target_weight_per_cluster * 1.5) {
                    assignments[i] = c;
                    cluster_weight[c] += point_weights[i];
                }
            }
        }
        for (size_t i = 0; i < n; i++) {
            if (assignments[i] == -1) {
                size_t best_c = 0;
                size_t min_weight = std::numeric_limits<size_t>::max();
                for (size_t c = 0; c < k; c++) {
                    if (cluster_weight[c] < min_weight) {
                        min_weight = cluster_weight[c];
                        best_c = c;
                    }
                }
                assignments[i] = best_c;
                cluster_weight[best_c] += point_weights[i];
            }
        }
        return assignments;
    }
};

int main() {
    size_t P = 31;                 
    size_t M_GLOBAL = 32;          
    size_t EF_CONSTRUCTION = 100;  
    size_t EF_SEARCH_UP = 100;     
    size_t EF_SEARCH_DOWN = 60;    

    string hdf5_path = "/home/taig/dry/dHNSW/hnswlib/datasets/glove-200-angular.hdf5";
    bool USE_ANGULAR_DISTANCE = true;  

    size_t K_OVERLAP = 10;         
    size_t k_nearest = 10;         

    int PARTITION_METHOD = 4;
    if (const char* pm_env = std::getenv("PARTITION_METHOD_OVERRIDE")) {
        PARTITION_METHOD = std::atoi(pm_env);
        cout << "[override] PARTITION_METHOD=" << PARTITION_METHOD << endl;
    }

    const bool USE_MULTIPLE_ENTRY_POINTS = true;
    const bool DYNAMIC_EF_SEARCH = true;
    const size_t DYNAMIC_EF_BASE = 20;
    const size_t DYNAMIC_EF_FACTOR = 4;
    const bool BUILD_L0_HIERARCHICAL = true;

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
    size_t num_queries_eval = num_queries;
    if (const char* nq_env = std::getenv("NUM_QUERIES_OVERRIDE")) {
        size_t v = (size_t)std::strtoull(nq_env, nullptr, 10);
        if (v > 0 && v < num_queries_eval) num_queries_eval = v;
    }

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

    size_t SUBSET_SIZE = N / M_GLOBAL; 

    std::vector<size_t> indices(N);
    std::iota(indices.begin(), indices.end(), 0);
    std::mt19937 g(100);
    std::shuffle(indices.begin(), indices.end(), g);

    std::vector<size_t> up_tier_indices(indices.begin(), indices.begin() + SUBSET_SIZE);

    HierarchicalNSW<float>* up_tier_index = new HierarchicalNSW<float>(space, SUBSET_SIZE, M_GLOBAL, EF_CONSTRUCTION, 100, false);

    cout << "构建 up_tier (Size: " << SUBSET_SIZE << ")..." << endl;
    #pragma omp parallel for
    for (size_t i = 0; i < SUBSET_SIZE; ++i) {
        size_t point_id = up_tier_indices[i];
        up_tier_index->addPoint(train_data.data.data() + point_id * dim, point_id);
    }
    cout << "up_tier 构建完成。" << endl;

    std::vector<labeltype> point_to_l1(N, -1);
    std::vector<std::vector<labeltype>> point_to_l1s(N);
    std::vector<std::vector<int>> point_to_shards(N);
    std::vector<int> point_to_shard(N, -1);
    std::vector<size_t> l1_weights_map(N, 0);

    cout << "计算 L0 到 L1 的挂载权重和归属入口点..." << endl;
    up_tier_index->setEf(100);

    #pragma omp parallel for
    for (size_t i = 0; i < N; ++i) {
        auto up_q_res = up_tier_index->searchKnn(train_data.data.data() + i * dim, K_OVERLAP);
        std::vector<labeltype> l1s;
        while(!up_q_res.empty()) {
            l1s.push_back(up_q_res.top().second);
            up_q_res.pop();
        }
        std::reverse(l1s.begin(), l1s.end());
        if (!l1s.empty()) {
            point_to_l1[i] = l1s[0];
            point_to_l1s[i] = l1s;
        } else {
            point_to_l1[i] = up_tier_indices[0];
            point_to_l1s[i] = {up_tier_indices[0]};
        }
    }

    for (size_t i = 0; i < N; ++i) {
        l1_weights_map[point_to_l1[i]]++;
    }

    std::vector<size_t> up_tier_weights(up_tier_indices.size(), 0);
    for (size_t i = 0; i < up_tier_indices.size(); ++i) {
        up_tier_weights[i] = l1_weights_map[up_tier_indices[i]];
    }

    if (PARTITION_METHOD == 5 || PARTITION_METHOD == 6) {
        cout << "==== L1分片: METIS 严谨拓扑划分 ====" << endl;
        // (保持原样...)
        idx_t nvtxs = SUBSET_SIZE;
        idx_t ncon = 1;
        std::vector<std::set<idx_t>> sym_adj(nvtxs);
        for (idx_t i = 0; i < nvtxs; ++i) {
            hnswlib::linklistsizeint* ll = (hnswlib::linklistsizeint*)up_tier_index->get_linklist0((tableint)i);
            int cnt = *ll;
            hnswlib::tableint* neighbors = (hnswlib::tableint*)(ll + 1);
            for (int j = 0; j < cnt; j++) {
                idx_t neighbor = (idx_t)neighbors[j];
                if (neighbor != i && neighbor < nvtxs) {
                    sym_adj[i].insert(neighbor);
                    sym_adj[neighbor].insert(i); 
                }
            }
        }
        std::vector<idx_t> xadj(nvtxs + 1, 0);
        std::vector<idx_t> adjncy;
        for (idx_t i = 0; i < nvtxs; ++i) {
            xadj[i] = adjncy.size();
            for (idx_t neighbor : sym_adj[i]) {
                adjncy.push_back(neighbor);
            }
        }
        xadj[nvtxs] = adjncy.size();
        std::vector<idx_t> vwgt(nvtxs);
        for (idx_t i = 0; i < nvtxs; ++i) {
            vwgt[i] = up_tier_weights[i] > 0 ? up_tier_weights[i] : 1;
        }
        idx_t nparts = P;
        idx_t objval = 0;
        std::vector<idx_t> part(nvtxs, 0);
        METIS_PartGraphKway(&nvtxs, &ncon, xadj.data(), adjncy.data(), vwgt.data(), NULL, NULL, &nparts, NULL, NULL, NULL, &objval, part.data());
        for (idx_t i = 0; i < nvtxs; ++i) point_to_shard[up_tier_indices[i]] = part[i];
    } else {
        cout << "==== L1分片: 均衡 KMeans 初始分配 ====" << endl;
        KMeans kmeans(P, dim);
        kmeans.train(train_data.data.data(), N, up_tier_indices);
        auto assignments = kmeans.predict_balanced(train_data.data.data(), up_tier_indices, up_tier_weights);
        for (size_t i = 0; i < up_tier_indices.size(); ++i) {
            point_to_shard[up_tier_indices[i]] = assignments[i];
        }
    }

    if (PARTITION_METHOD == 4 || PARTITION_METHOD == 6) {
        cout << "==== 执行 L1 纯粹自然拓扑收敛 (无容量干预) ====" << endl;
        int max_iters = 50; 
        int iter = 0;
        bool changed = true;
        std::vector<int> current_shard = point_to_shard;
        
        while (changed && iter < max_iters) {
            changed = false;
            std::vector<int> next_shard = current_shard;
            int changed_count = 0;

            #pragma omp parallel for reduction(+:changed_count)
            for (size_t i = 0; i < SUBSET_SIZE; ++i) {
                size_t l1_idx = up_tier_indices[i];
                std::map<int, int> shard_votes;
                
                for (size_t j = 0; j < point_to_l1s[l1_idx].size(); ++j) {
                    int ep_l1 = point_to_l1s[l1_idx][j];
                    int p = current_shard[ep_l1];
                    if (p != -1) shard_votes[p]++;
                }
                
                int max_vote = 0;
                std::vector<int> best_shards;
                for (const auto& kv : shard_votes) {
                    if (kv.second > max_vote) {
                        max_vote = kv.second;
                        best_shards.clear();
                        best_shards.push_back(kv.first);
                    } else if (kv.second == max_vote) {
                        best_shards.push_back(kv.first);
                    }
                }
                
                int target_shard = current_shard[l1_idx];
                if (!best_shards.empty()) {
                    if (std::find(best_shards.begin(), best_shards.end(), current_shard[l1_idx]) == best_shards.end()) {
                        target_shard = best_shards[0]; 
                    }
                }
                
                if (target_shard != current_shard[l1_idx]) {
                    next_shard[l1_idx] = target_shard;
                    changed_count++;
                }
            }
            current_shard = next_shard;
            iter++;
            cout << "  - 第 " << iter << " 轮迭代: " << changed_count << " 个 L1 节点发生阵营偏移。" << endl;
            if (changed_count == 0) changed = false;
        }
        cout << "=> L1 拓扑收敛完成。" << endl;
        point_to_shard = current_shard;

        // ==============================================================
        // 【精准修复】：校准权重前先获取多分配开关状态，解决变量未定义错误
        // ==============================================================
        bool USE_MULTI_ASSIGN = true;
        if (const char* ma_env = std::getenv("USE_MULTI_ASSIGN_OVERRIDE")) {
            USE_MULTI_ASSIGN = (std::atoi(ma_env) != 0);
        }

        cout << "正在通过模拟投票重新校准各 L1 骨干的真实挂载负载..." << endl;
        std::fill(up_tier_weights.begin(), up_tier_weights.end(), 0); 
        
        // 建立 O(1) 极速反查表
        std::vector<int> l1_global_to_local(N, -1);
        for (size_t i = 0; i < SUBSET_SIZE; ++i) {
            l1_global_to_local[up_tier_indices[i]] = i;
        }

        #pragma omp parallel
        {
            std::vector<size_t> local_l1_weights(SUBSET_SIZE, 0);
            #pragma omp for
            for (size_t i = 0; i < N; ++i) {
                std::map<int, int> shard_votes;
                for (size_t j = 0; j < point_to_l1s[i].size(); ++j) {
                    int ep_l1 = point_to_l1s[i][j];
                    int p = point_to_shard[ep_l1];
                    if (p != -1) shard_votes[p]++;
                }

                int max_vote = 0;
                for (const auto& kv : shard_votes) {
                    if (kv.second > max_vote) max_vote = kv.second;
                }

                std::vector<int> target_shards;
                if (USE_MULTI_ASSIGN && max_vote >= 2) {
                    for (const auto& kv : shard_votes) {
                        if (kv.second == max_vote) target_shards.push_back(kv.first);
                    }
                }

                if (target_shards.empty()) {
                    for (size_t j = 0; j < point_to_l1s[i].size(); ++j) {
                        int ep_l1 = point_to_l1s[i][j];
                        int p = point_to_shard[ep_l1];
                        if (p != -1) { target_shards.push_back(p); break; }
                    }
                    if (target_shards.empty()) target_shards.push_back(i % (int)P);
                }

                for (int target_p : target_shards) {
                    for (size_t j = 0; j < point_to_l1s[i].size(); ++j) {
                        int ep_l1 = point_to_l1s[i][j];
                        if (point_to_shard[ep_l1] == target_p) {
                            int local_idx = l1_global_to_local[ep_l1];
                            if (local_idx != -1) local_l1_weights[local_idx]++;
                            break; 
                        }
                    }
                }
            }
            #pragma omp critical
            {
                for (size_t i = 0; i < SUBSET_SIZE; ++i) {
                    up_tier_weights[i] += local_l1_weights[i];
                }
            }
        }
        // ==============================================================

        // ==== 启动 Auto-Sharding：巨型分片弹性内部裂变 ====

        // ==============================================================
        // 【全新核心功能】：L1 超级大分片弹性裂变 (Auto-Sharding)
        // ==============================================================
        cout << "==== 启动 Auto-Sharding：巨型分片弹性内部裂变 ====" << endl;
        double ideal_l0_weight = (double)N / P;
        // 容忍度设为 1.5 倍，超过平均值 50% 的巨城将被划分为多个行政区
        double max_allowed_weight = ideal_l0_weight * 1.5; 
        int new_P = P;

        std::vector<int> post_fission_shard = point_to_shard;

        for (int p = 0; p < P; ++p) {
            double expected_weight = 0;
            std::vector<size_t> shard_l1_nodes;
            std::vector<size_t> shard_l1_weights;

            for (size_t i = 0; i < SUBSET_SIZE; ++i) {
                size_t l1_idx = up_tier_indices[i];
                if (point_to_shard[l1_idx] == p) {
                    expected_weight += up_tier_weights[i];
                    shard_l1_nodes.push_back(l1_idx);
                    shard_l1_weights.push_back(up_tier_weights[i]);
                }
            }

            if (expected_weight > max_allowed_weight && shard_l1_nodes.size() > 1) {
                int split_k = std::ceil(expected_weight / ideal_l0_weight);
                cout << "  [裂变检测] 发现超级黑洞 Shard " << p 
                     << " (预期负载: " << (int)expected_weight 
                     << ")，执行就地切割，一分为 " << split_k << "..." << endl;

                // 在这个黑洞内部，执行局部的 KMeans 均衡划分，将其物理拆分，但保留宏观拓扑临近性
                KMeans local_kmeans(split_k, dim);
                local_kmeans.train(train_data.data.data(), N, shard_l1_nodes);
                std::vector<int> sub_assignments = local_kmeans.predict_balanced(train_data.data.data(), shard_l1_nodes, shard_l1_weights);

                for (size_t i = 0; i < shard_l1_nodes.size(); ++i) {
                    int sub_c = sub_assignments[i];
                    if (sub_c == 0) {
                        post_fission_shard[shard_l1_nodes[i]] = p; // 第一部分留守原 ID
                    } else {
                        post_fission_shard[shard_l1_nodes[i]] = new_P + sub_c - 1; // 剩余部分分配崭新 ID
                    }
                }
                new_P += (split_k - 1);
            }
        }
        
        if (new_P > P) {
            cout << "=> 裂变完成！系统分片总数从 " << P << " 弹性扩展至 " << new_P << " 个。" << endl;
            P = new_P; // 更新全局分片数
            point_to_shard = post_fission_shard;
        } else {
            cout << "=> 未发现超过阈值的巨型分片，无需裂变。" << endl;
        }
        // ==============================================================
    }

    bool USE_MULTI_ASSIGN = true;
    if (const char* ma_env = std::getenv("USE_MULTI_ASSIGN_OVERRIDE")) {
        USE_MULTI_ASSIGN = (std::atoi(ma_env) != 0);
    }
    
    // 这里的 shard_counts 初始化移动到了 P 动态扩容之后
    std::vector<size_t> shard_counts(P, 0);
    std::vector<int> reference_l1_shard = point_to_shard; 

    std::vector<bool> is_l1(N, false);
    for (size_t idx : up_tier_indices) is_l1[idx] = true;

    cout << "执行全量数据集投票多分配..." << endl;
    #pragma omp parallel for
    for (size_t i = 0; i < N; ++i) {
        std::vector<int> target_shards;
        std::map<int, int> shard_votes;
        for (size_t j = 0; j < point_to_l1s[i].size(); ++j) {
            int ep_l1 = point_to_l1s[i][j];
            int p = reference_l1_shard[ep_l1];
            if (p != -1) shard_votes[p]++;
        }

        int max_vote = 0;
        for (const auto& kv : shard_votes) {
            if (kv.second > max_vote) max_vote = kv.second;
        }

        if (USE_MULTI_ASSIGN && max_vote >= 2) {
            for (const auto& kv : shard_votes) {
                if (kv.second == max_vote) target_shards.push_back(kv.first);
            }
        }

        if (target_shards.empty()) {
            for (size_t j = 0; j < point_to_l1s[i].size(); ++j) {
                int ep_l1 = point_to_l1s[i][j];
                int p = reference_l1_shard[ep_l1];
                if (p != -1) {
                    target_shards.push_back(p);
                    break;
                }
            }
            if (target_shards.empty()) target_shards.push_back(i % P);
        }

        point_to_shard[i] = target_shards[0];
        point_to_shards[i] = target_shards;
    }

    for (size_t i = 0; i < N; ++i) {
        for (int p : point_to_shards[i]) {
            shard_counts[p]++;
        }
    }

    size_t total_assigned = 0;
    for (size_t i = 0; i < N; ++i) total_assigned += point_to_shards[i].size();
    cout << "[索引膨胀率] 总分配数: " << total_assigned << " / 原始数据量: " << N 
         << " => 膨胀率: " << (double)total_assigned / N << "x" << endl;

    size_t min_c = std::numeric_limits<size_t>::max(), max_c = 0;
    for(size_t p=0; p<P; p++){
        if (shard_counts[p] > max_c) max_c = shard_counts[p];
        if (shard_counts[p] < min_c) min_c = shard_counts[p];
    }
    double mean_size = (double)total_assigned / P;
    double variance = 0;
    for (size_t p = 0; p < P; ++p) variance += (shard_counts[p] - mean_size) * (shard_counts[p] - mean_size);
    variance /= P;
    double std_dev = std::sqrt(variance);

    cout << "\n=== 最终分片数据分布统计 (P=" << P << ") ===" << endl;
    for(size_t p=0; p<P; p++){
        int bar_len = max_c > 0 ? (int)((double)shard_counts[p] / max_c * 40.0) : 0;
        std::string bar(bar_len, '*');
        printf("Shard %2zu | %7zu | %s\n", p, shard_counts[p], bar.c_str());
    }
    cout << "---------------------------------------------" << endl;
    cout << "Shard balance - Max: " << max_c << " Min: " << min_c << endl;
    cout << "Coefficient of Variation (CV): " << (mean_size > 0 ? (std_dev / mean_size * 100.0) : 0.0) << "%" << endl;
    cout << "=============================================\n" << endl;

    cout << "构建 down_tier 各分片..." << endl;
    auto l0_build_start = std::chrono::high_resolution_clock::now();
    std::vector<HierarchicalNSW<float>*> shards(P, nullptr);
    for (size_t p = 0; p < P; ++p) {
        if (shard_counts[p] > 0) shards[p] = new HierarchicalNSW<float>(space, shard_counts[p], M_GLOBAL, EF_CONSTRUCTION);
    }

    {
        int target_l0_build_level = BUILD_L0_HIERARCHICAL ? -1 : 0;
        #pragma omp parallel for
        for (size_t i = 0; i < SUBSET_SIZE; ++i) {
            size_t point_id = up_tier_indices[i];
            for (int target_shard : point_to_shards[point_id]) {
                if (target_shard >= 0 && target_shard < (int)P && shards[target_shard] != nullptr) {
                    shards[target_shard]->addPoint(train_data.data.data() + point_id * dim, point_id, target_l0_build_level);
                }
            }
        }
        #pragma omp parallel for
        for (size_t i = 0; i < N; ++i) {
            if (!is_l1[i]) {
                for (int target_shard : point_to_shards[i]) {
                    if (target_shard >= 0 && target_shard < (int)P && shards[target_shard] != nullptr) {
                        shards[target_shard]->addPoint(train_data.data.data() + i * dim, i, target_l0_build_level);
                    }
                }
            }
        }
    }
    cout << "=> L0 构建总耗时: " << std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - l0_build_start).count() << " 秒" << endl;

    cout << "开启搜索查询测试..." << endl;
    up_tier_index->setEf(EF_SEARCH_UP);
    for (size_t p = 0; p < P; ++p) if (shards[p]) shards[p]->setEf(EF_SEARCH_DOWN);

    // 变量只声明一次
    size_t hits = 0;
    size_t total_visited_shards = 0;
    double sum_avg_l0_hops_per_visited_shard = 0.0;

    // ================= 必须补上的清零逻辑（解决 40万 计算量报错的问题） =================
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
    // ==============================================================================

    auto start_time = std::chrono::high_resolution_clock::now();

    #pragma omp parallel for reduction(+:hits, total_visited_shards, sum_avg_l0_hops_per_visited_shard)
    for (size_t q = 0; q < num_queries_eval; ++q) {
        const float* query = test_data.data.data() + q * dim;
        auto up_q_res = up_tier_index->searchKnn(query, EF_SEARCH_UP);
        std::vector<std::pair<float, labeltype>> candidates;
        while (!up_q_res.empty()) { candidates.push_back(up_q_res.top()); up_q_res.pop(); }
        std::reverse(candidates.begin(), candidates.end());

        std::unordered_map<int, std::vector<labeltype>> shard_to_eps;
        for (const auto& cand : candidates) {
            for (int shard : point_to_shards[cand.second]) shard_to_eps[shard].push_back(cand.second);
        }
        total_visited_shards += shard_to_eps.size();

        std::priority_queue<std::pair<float, labeltype>> final_results;
        std::unordered_set<labeltype> seen_labels;
        long local_query_l0_hops = 0;
        size_t query_visited_shards = 0;

        for (const auto& kv : shard_to_eps) {
            int p_shard = kv.first;
            const auto& ep_global_labels = kv.second;
            if (p_shard >= 0 && p_shard < (int)P && shards[p_shard]) {
                std::vector<tableint> internal_eps;
                for (labeltype ep : ep_global_labels) {
                    auto it = shards[p_shard]->label_lookup_.find(ep);
                    if (it != shards[p_shard]->label_lookup_.end()) internal_eps.push_back(it->second);
                }

                if (!internal_eps.empty()) {
                    long shard_l0_hops = 0;
                    size_t actual_ef_search = DYNAMIC_EF_BASE + DYNAMIC_EF_FACTOR * internal_eps.size();
                    auto shard_res = shards[p_shard]->searchBaseLayerST_MultiEP<true, true>(internal_eps, query, actual_ef_search, nullptr, nullptr, &shard_l0_hops);
                    query_visited_shards += 1;
                    local_query_l0_hops += shard_l0_hops;

                    while (!shard_res.empty()) {
                        auto item = shard_res.top();
                        shard_res.pop();
                        labeltype global_label = shards[p_shard]->getExternalLabel(item.second);
                        if (seen_labels.insert(global_label).second) {
                            final_results.push(std::make_pair(item.first, global_label));
                            if (final_results.size() > k_nearest) final_results.pop();
                        }
                    }
                }
            }
        }

        std::vector<labeltype> retrieved_ids;
        while (!final_results.empty()) { retrieved_ids.push_back(final_results.top().second); final_results.pop(); }
        if (query_visited_shards > 0) sum_avg_l0_hops_per_visited_shard += ((double)local_query_l0_hops / (double)query_visited_shards);

        for (size_t i = 0; i < k_nearest; i++) {
            if (std::find(retrieved_ids.begin(), retrieved_ids.end(), neighbors_data.data[q * neighbors_data.cols + i]) != retrieved_ids.end()) hits++;
        }
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    double qps = num_queries_eval / std::chrono::duration<double>(end_time - start_time).count();
    
    unsigned long total_up_hops = up_tier_index->metric_hops, total_up_dist_comps = up_tier_index->metric_distance_computations;
    unsigned long total_down_hops = 0, total_down_dist_comps = 0;
    for (size_t p = 0; p < P; ++p) {
        if (shards[p]) { total_down_hops += shards[p]->metric_hops; total_down_dist_comps += shards[p]->metric_distance_computations; }
    }

    cout << "=== 测试结果 ===" << endl;
    cout << "QPS: " << qps << endl;
    cout << "Recall@" << k_nearest << ": " << (double)hits / (num_queries_eval * k_nearest) << endl;
    cout << "Avg Visited Shards per Query: " << (double)total_visited_shards / num_queries_eval << " (out of " << P << ")" << endl;
    cout << "Avg Hops per Query (Total): " << (double)(total_up_hops + total_down_hops) / num_queries_eval << endl;
    cout << "  - 底层每个访问的分片平均 Avg Hops: " << sum_avg_l0_hops_per_visited_shard / num_queries_eval << endl;
    cout << "平均每个query发生的距离计算次数: " << (double)(total_up_dist_comps + total_down_dist_comps) / num_queries_eval << endl;

    delete up_tier_index;
    for (auto shard : shards) if (shard) delete shard;
    return 0;
}