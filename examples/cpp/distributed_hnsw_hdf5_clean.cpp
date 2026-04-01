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

        // KMeans++ Seeding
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

    // 对 L1 节点做均衡 KMeans 分配（带负载权重约束）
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
    // 全局参数设置
    size_t P = 31;                 // 聚类数/分片数
    size_t M_GLOBAL = 32;          // 构建时使用的 M 参数
    size_t EF_CONSTRUCTION = 100;  // 构建时的 ef_construction 参数
    size_t EF_SEARCH_UP = 100;    // up_tier 搜索时的 ef
    size_t EF_SEARCH_DOWN = 60;   // down_tier 每个分片搜索时的 ef

    string hdf5_path = "/home/taig/dry/dHNSW/hnswlib/datasets/glove-200-angular.hdf5";

    bool USE_ANGULAR_DISTANCE = true;  // 切换距离计算方式: true为Angular (Cosine/IP), false为Euclidean (L2)

    // L0 分配：投票多分配（并列最高票>=2则分配到全部最高票分片，最高只有1票则只分配到最近分片）
    size_t K_OVERLAP = 10;         // 搜索最近的 K_OVERLAP 个 L1 邻居用于投票
    size_t k_nearest = 10;         // 查询返回的近邻数

    // L1 分片策略选择（通过环境变量覆盖）
    // 0: 纯均衡 KMeans (无拓扑约束)
    // 1: KMeans质心 + 受限 Dijkstra 拓扑染色
    // 2: KMeans质心 + A* 拓扑染色 (引入空间距离惩罚 + 负载同步波前)
    int PARTITION_METHOD = 0;
    if (const char* pm_env = std::getenv("PARTITION_METHOD_OVERRIDE")) {
        PARTITION_METHOD = std::atoi(pm_env);
        cout << "[override] PARTITION_METHOD=" << PARTITION_METHOD << endl;
    }

    // 固定参数（不可配置）
    const bool USE_MULTIPLE_ENTRY_POINTS = true;
    const bool DYNAMIC_EF_SEARCH = true;
    const size_t DYNAMIC_EF_BASE = 20;
    const size_t DYNAMIC_EF_FACTOR = 4;
    const bool BUILD_L0_HIERARCHICAL = true;
    const bool NAIVE_HNSW_BUILD = false;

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
        cout << "[override] NUM_QUERIES_EVAL=" << num_queries_eval << endl;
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

    size_t SUBSET_SIZE = N / M_GLOBAL; // L1骨干子集大小

    std::vector<size_t> indices(N);
    std::iota(indices.begin(), indices.end(), 0);
    std::mt19937 g(100);
    std::shuffle(indices.begin(), indices.end(), g);

    std::vector<size_t> up_tier_indices(indices.begin(), indices.begin() + SUBSET_SIZE);

    HierarchicalNSW<float>* up_tier_index = new HierarchicalNSW<float>(space, SUBSET_SIZE, M_GLOBAL, EF_CONSTRUCTION, 100, false);
    KMeans kmeans(P, dim);

    // 构建 L1 骨干图并训练 KMeans
    cout << "构建 up_tier (Size: " << SUBSET_SIZE << ")..." << endl;
    #pragma omp parallel for
    for (size_t i = 0; i < SUBSET_SIZE; ++i) {
        size_t point_id = up_tier_indices[i];
        up_tier_index->addPoint(train_data.data.data() + point_id * dim, point_id);
    }
    cout << "up_tier 构建完成。" << endl;
    cout << "训练 KMeans 进行聚类区分分片..." << endl;
    kmeans.train(train_data.data.data(), N, up_tier_indices);

    std::vector<labeltype> point_to_l1(N, -1);
    std::vector<std::vector<labeltype>> point_to_l1s(N);
    std::vector<std::vector<int>> point_to_shards(N);
    std::vector<int> point_to_shard(N, -1);
    std::vector<size_t> l1_weights_map(N, 0);

    // 1. 预扫描计算每个 L0 最接近的 L1，形成 L1 的挂载权重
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

    // L1 分片：三种策略由 PARTITION_METHOD 控制
    if (PARTITION_METHOD == 1 || PARTITION_METHOD == 2) {
        cout << (PARTITION_METHOD == 1
            ? "==== L1分片: KMeans质心 + 受限 Dijkstra 拓扑染色 (Method 1) ===="
            : "==== L1分片: KMeans质心 + A* 拓扑染色 + 负载同步波前 (Method 2) ====") << endl;

        size_t L1_SIZE = up_tier_index->cur_element_count;
        std::vector<int> internal_assigned(L1_SIZE, -1);

        // 找出 P 个 KMeans 质心在图中最近的真实节点作为种子
        // 修复：从候选池中去重，保证每个分片使用唯一的种子节点
        std::vector<tableint> seeds;
        std::set<tableint> used_seeds;
        for (size_t p = 0; p < P; ++p) {
            // 搜索最近的若干候选，跳过已被选用的节点
            auto up_q_res = up_tier_index->searchKnn(kmeans.centroids.data() + p * dim, (int)P);
            tableint chosen = (tableint)-1;
            // 结果从远到近，收集后反转
            std::vector<labeltype> cands;
            while (!up_q_res.empty()) {
                cands.push_back(up_q_res.top().second);
                up_q_res.pop();
            }
            std::reverse(cands.begin(), cands.end()); // 现在从近到远
            for (labeltype ep_label : cands) {
                auto it = up_tier_index->label_lookup_.find(ep_label);
                if (it != up_tier_index->label_lookup_.end()) {
                    tableint internal_id = it->second;
                    if (used_seeds.find(internal_id) == used_seeds.end()) {
                        chosen = internal_id;
                        used_seeds.insert(internal_id);
                        break;
                    }
                }
            }
            if (chosen == (tableint)-1) {
                // 极端兜底：找第一个未被选用的节点
                for (tableint u = 0; u < (tableint)L1_SIZE; u++) {
                    if (used_seeds.find(u) == used_seeds.end()) {
                        chosen = u;
                        used_seeds.insert(u);
                        break;
                    }
                }
            }
            seeds.push_back(chosen);
        }

        // 转换权重为 internal ID 对应
        std::vector<size_t> internal_weights(L1_SIZE, 0);
        for (size_t i = 0; i < L1_SIZE; i++)
            internal_weights[i] = l1_weights_map[up_tier_index->getExternalLabel(i)];

        size_t total_weight = 0;
        for (size_t w : internal_weights) total_weight += w;
        // 修复：放宽容量上限至 30%，避免波前被过早截断导致空分片
        size_t cap_per_shard = total_weight / P * 1.3;

        std::vector<size_t> shard_current_weight(P, 0);

        // 优先队列: (f_value, g_value, 节点id, 分片id)
        using QueEle = std::pair<float, std::pair<float, std::pair<int, int>>>;
        std::priority_queue<QueEle, std::vector<QueEle>, std::greater<QueEle>> pq;
        for (size_t p = 0; p < P; ++p)
            pq.push({0.0f, {0.0f, {(int)seeds[p], (int)p}}});

        size_t assigned_count = 0;
        while (!pq.empty()) {
            auto top = pq.top(); pq.pop();
            float g_dist = top.second.first;
            int u = top.second.second.first;
            int p = top.second.second.second;

            if (internal_assigned[u] != -1) continue;
            if (shard_current_weight[p] + internal_weights[u] > cap_per_shard) continue;

            internal_assigned[u] = p;
            shard_current_weight[p] += internal_weights[u];
            assigned_count++;

            linklistsizeint* ll = up_tier_index->get_linklist0((tableint)u);
            int cnt = *((unsigned short int*)ll);
            tableint* neighbors = (tableint*)(ll + 1);
            const void* u_data = up_tier_index->getDataByInternalId(u);

            for (int i = 0; i < cnt; i++) {
                tableint v = neighbors[i];
                if (internal_assigned[v] == -1) {
                    const void* v_data = up_tier_index->getDataByInternalId(v);
                    float edge_dist = up_tier_index->fstdistfunc_(u_data, v_data, up_tier_index->dist_func_param_);
                    float new_g_dist = g_dist + edge_dist;
                    float f_value;

                    if (PARTITION_METHOD == 1) {
                        // Method 1: Dijkstra + 负载惩罚（防止滚雪球效应）
                        float load_ratio = (float)shard_current_weight[p] / ((float)total_weight / P);
                        float load_penalty = 1.0f + 6.0f * (load_ratio * load_ratio);
                        f_value = new_g_dist * load_penalty;
                    } else {
                        // Method 2: A* 启发（到质心距离）+ 二次负载惩罚实现波前同步
                        float h_dist = space->get_dist_func()(
                            v_data,
                            kmeans.centroids.data() + p * dim,
                            space->get_dist_func_param()
                        );
                        float load_ratio = (float)shard_current_weight[p] / ((float)total_weight / P);
                        float load_penalty = 1.0f + 12.0f * (load_ratio * load_ratio);
                        f_value = (new_g_dist + 1.2f * h_dist) * load_penalty;
                    }
                    pq.push({f_value, {new_g_dist, {(int)v, p}}});
                }
            }
        }

        // 兜底：处理因容量超限或不连通而未分配的节点
        if (assigned_count < L1_SIZE) {
            cout << "  - 注意: 有 " << (L1_SIZE - assigned_count)
                 << " 个节点因容量超限或不连通未被拓扑波及，强行指派给最近未满分片..." << endl;
            for (size_t u = 0; u < L1_SIZE; u++) {
                if (internal_assigned[u] == -1) {
                    const float* u_data = train_data.data.data() + up_tier_index->getExternalLabel(u) * dim;
                    int best_p = -1;
                    float min_d = 1e30;
                    // 第一轮：找容量在 1.5x 以内且最近的分片
                    for (int p = 0; p < (int)P; p++) {
                        if (shard_current_weight[p] < cap_per_shard * 1.5) {
                            float d = kmeans.dist_sq(u_data, kmeans.centroids.data() + p * dim);
                            if (d < min_d) { min_d = d; best_p = p; }
                        }
                    }
                    // 第二轮兜底：找当前最空闲的分片
                    if (best_p == -1) {
                        size_t min_w = std::numeric_limits<size_t>::max();
                        for (int p = 0; p < (int)P; p++) {
                            if (shard_current_weight[p] < min_w) {
                                min_w = shard_current_weight[p];
                                best_p = p;
                            }
                        }
                    }
                    internal_assigned[u] = best_p;
                    shard_current_weight[best_p] += internal_weights[u];
                }
            }
        }

        for (size_t i = 0; i < L1_SIZE; i++)
            point_to_shard[up_tier_index->getExternalLabel(i)] = internal_assigned[i];

    } else {
        // PARTITION_METHOD == 0: 均衡 KMeans（按 L0 负载权重均衡分片）
        cout << "==== L1分片: 均衡 KMeans (Method 0) ====" << endl;
        auto assignments = kmeans.predict_balanced(train_data.data.data(), up_tier_indices, up_tier_weights);
        for (size_t i = 0; i < up_tier_indices.size(); ++i)
            point_to_shard[up_tier_indices[i]] = assignments[i];
    }

    // 2. L0 分配
    // USE_MULTI_ASSIGN=true:  投票多分配，max_vote>=2 则分配到所有并列最高票分片，否则只分配到最近分片
    // USE_MULTI_ASSIGN=false: 纯单分配，只分配到最近的 L1 所在分片
    bool USE_MULTI_ASSIGN = true;
    if (const char* ma_env = std::getenv("USE_MULTI_ASSIGN_OVERRIDE")) {
        USE_MULTI_ASSIGN = (std::atoi(ma_env) != 0);
        cout << "[override] USE_MULTI_ASSIGN=" << USE_MULTI_ASSIGN << endl;
    }
    std::vector<size_t> shard_counts(P, 0);

    #pragma omp parallel for
    for (size_t i = 0; i < N; ++i) {
        std::vector<int> target_shards;

        if (USE_MULTI_ASSIGN) {
            // 投票多分配：找最高票，>=2 则多分配，==1 则单分配到最近分片
            std::map<int, int> shard_votes;
            for (size_t j = 0; j < point_to_l1s[i].size(); ++j) {
                int ep_l1 = point_to_l1s[i][j];
                int p = point_to_shard[ep_l1];
                if (p != -1) shard_votes[p]++;
            }
            int max_vote = 0;
            for (const auto& kv : shard_votes)
                if (kv.second > max_vote) max_vote = kv.second;
            if (max_vote >= 2) {
                for (const auto& kv : shard_votes)
                    if (kv.second == max_vote)
                        target_shards.push_back(kv.first);
            }
            // max_vote==1 时 target_shards 为空，走下方兜底单分配
        }

        // 单分配兜底：分配到最近的 L1 所在分片（USE_MULTI_ASSIGN=false 时始终走这里）
        if (target_shards.empty()) {
            for (size_t j = 0; j < point_to_l1s[i].size(); ++j) {
                int p = point_to_shard[point_to_l1s[i][j]];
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
    {
        size_t total_assigned = 0;
        for (size_t i = 0; i < N; ++i) total_assigned += point_to_shards[i].size();
        double inflation = (double)total_assigned / N;
        cout << "[索引膨胀率] 总分配数: " << total_assigned
             << " / 原始数据量: " << N
             << " => 膨胀率: " << inflation << "x"
             << " (" << (100.0 * (inflation - 1.0)) << "% overhead)"
             << endl;
        cout << "[分配策略] L1用均衡KMeans划分分片，L0通过搜索"
             << K_OVERLAP << "个最近L1邻居进行投票:"
             << " max_vote>=2则分配到所有并列最高票分片；最高票数只有1票则只分配到最近分片" << endl;
    }

    // 3. 构建 down_tier: 将数据划分到各个独立分片中进行本地 HNSW 构建
    cout << "构建 down_tier 各分片..." << endl;
    auto l0_build_start = std::chrono::high_resolution_clock::now();
    std::vector<HierarchicalNSW<float>*> shards(P, nullptr);
    for (size_t p = 0; p < P; ++p) {
        cout << "Shard " << p << " size: " << shard_counts[p] << endl;
        if (shard_counts[p] > 0) {
            shards[p] = new HierarchicalNSW<float>(space, shard_counts[p], M_GLOBAL, EF_CONSTRUCTION);
        }
    }

    {
        std::vector<bool> is_up_tier(N, false);
        for (size_t pid : up_tier_indices) is_up_tier[pid] = true;

        int target_l0_build_level = BUILD_L0_HIERARCHICAL ? -1 : 0;

        cout << "优先将 L1 骨干注入各自的 L0 分片保证骨干作为入口点..." << endl;
        #pragma omp parallel for
        for (size_t i = 0; i < SUBSET_SIZE; ++i) {
            size_t point_id = up_tier_indices[i];
            for (int target_shard : point_to_shards[point_id]) {
                if (target_shard >= 0 && target_shard < (int)P && shards[target_shard] != nullptr) {
                    shards[target_shard]->addPoint(train_data.data.data() + point_id * dim, point_id, target_l0_build_level);
                }
            }
        }

        cout << "然后注入剩余所有 L0 数据..." << endl;
        #pragma omp parallel for
        for (size_t i = 0; i < N; ++i) {
            if (!is_up_tier[i]) {
                for (int target_shard : point_to_shards[i]) {
                    if (target_shard >= 0 && target_shard < (int)P && shards[target_shard] != nullptr) {
                        shards[target_shard]->addPoint(train_data.data.data() + i * dim, i, target_l0_build_level);
                    }
                }
            }
        }
    }
    cout << "down_tier 各分片构建完成。" << endl;
    auto l0_build_end = std::chrono::high_resolution_clock::now();
    cout << "=> L0 构建总耗时: " << std::chrono::duration<double>(l0_build_end - l0_build_start).count() << " 秒" << endl;

    // 4. 执行两段式查询
    cout << "开启搜索查询测试..." << endl;
    up_tier_index->setEf(EF_SEARCH_UP);
    for (size_t p = 0; p < P; ++p) {
        if (shards[p]) shards[p]->setEf(EF_SEARCH_DOWN);
    }

    size_t hits = 0;
    size_t total_visited_shards = 0;
    double sum_avg_l0_hops_per_visited_shard = 0.0;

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
    for (size_t q = 0; q < num_queries_eval; ++q) {
        const float* query = test_data.data.data() + q * dim;

        // 第一步：在 up_tier 中搜索
        auto up_q_res = up_tier_index->searchKnn(query, EF_SEARCH_UP);

        std::vector<std::pair<float, labeltype>> candidates;
        while (!up_q_res.empty()) {
            candidates.push_back(up_q_res.top());
            up_q_res.pop();
        }
        std::reverse(candidates.begin(), candidates.end());

        // 提取每个分片的入口点
        std::unordered_map<int, std::vector<labeltype>> shard_to_eps;
        for (const auto& cand : candidates) {
            for (int shard : point_to_shards[cand.second]) {
                shard_to_eps[shard].push_back(cand.second);
            }
        }

        total_visited_shards += shard_to_eps.size();

        // 第二步：在对应 L0 分片上执行搜索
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
                    if (it != shards[p_shard]->label_lookup_.end()) {
                        internal_eps.push_back(it->second);
                    }
                }

                if (!internal_eps.empty()) {
                    long shard_l0_hops = 0;
                    size_t actual_ef_search = DYNAMIC_EF_BASE + DYNAMIC_EF_FACTOR * internal_eps.size();

                    auto shard_res = shards[p_shard]->searchBaseLayerST_MultiEP<true, true>(
                        internal_eps,
                        query,
                        actual_ef_search, nullptr, nullptr, &shard_l0_hops
                    );

                    query_visited_shards += 1;
                    local_query_l0_hops += shard_l0_hops;

                    while (!shard_res.empty()) {
                        auto item = shard_res.top();
                        shard_res.pop();
                        labeltype global_label = shards[p_shard]->getExternalLabel(item.second);
                        if (seen_labels.insert(global_label).second) {
                            final_results.push(std::make_pair(item.first, global_label));
                            if (final_results.size() > k_nearest) {
                                final_results.pop();
                            }
                        }
                    }
                }
            }
        }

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
    double qps = num_queries_eval / std::chrono::duration<double>(end_time - start_time).count();
    double recall = (double)hits / (num_queries_eval * k_nearest);

    cout << "=== 测试结果 ===" << endl;
    cout << "QPS: " << qps << endl;
    cout << "Recall@" << k_nearest << ": " << recall << endl;
    cout << "Avg Visited Shards per Query: " << (double)total_visited_shards / num_queries_eval << " (out of " << P << ")" << endl;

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

    double avg_up_hops = (double)total_up_hops / num_queries_eval;
    double avg_up_hops_l0 = (double)total_up_hops_l0 / num_queries_eval;
    double avg_down_hops = (double)total_down_hops / num_queries_eval;
    double avg_down_hops_l0 = (double)total_down_hops_l0 / num_queries_eval;

    double avg_total_hops = avg_up_hops + avg_down_hops;
    double avg_total_hops_l0 = avg_up_hops_l0 + avg_down_hops_l0;
    double avg_total_dist_comp = (double)(total_up_dist_comps + total_down_dist_comps) / num_queries_eval;
    double final_avg_l0_hops_per_visited_shard = sum_avg_l0_hops_per_visited_shard / num_queries_eval;

    cout << "Avg Hops per Query (Total): " << avg_total_hops << endl;
    cout << "  - 非底层 Avg Hops per Query: " << (avg_total_hops - avg_total_hops_l0) << endl;
    cout << "  - 底层 Avg Hops per Query: " << avg_total_hops_l0 << endl;
    cout << "  - 底层每个访问的分片平均 Avg Hops: " << final_avg_l0_hops_per_visited_shard << endl;
    cout << "平均每个query发生的距离计算次数: " << avg_total_dist_comp << endl;
    cout << "平均每次Hop发生的距离计算次数 (反映平均度数): " << avg_total_dist_comp / avg_total_hops << endl;

    // 图度数统计
    auto evaluate_graph_degree = [](hnswlib::HierarchicalNSW<float>* index, const char* name) {
        size_t total_edges = 0;
        size_t valid_nodes = 0;
        size_t max_elements = index->cur_element_count;
        for (size_t i = 0; i < max_elements; ++i) {
            unsigned char *ll_cur = ((unsigned char*)index->get_linklist0(i)) + 2;
            if (!(*ll_cur & 1)) {
                int count = *((hnswlib::linklistsizeint*)index->get_linklist0(i));
                total_edges += count;
                valid_nodes++;
            }
        }
        if (valid_nodes > 0) {
            std::cout << name << " 真实 L0 平均度数: "
                      << (double)total_edges / valid_nodes
                      << " (Nodes: " << valid_nodes << ")" << std::endl;
        }
    };

    std::cout << "--- 真实图度数统计 ---" << std::endl;
    evaluate_graph_degree(up_tier_index, "up_tier (L1-only)");
    for (size_t p = 0; p < P; ++p) {
        if (shards[p]) {
            std::string sname = "Shard " + std::to_string(p);
            evaluate_graph_degree(shards[p], sname.c_str());
        }
    }

    // 清理内存
    delete up_tier_index;
    for (auto shard : shards) {
        if (shard) delete shard;
    }

    return 0;
} 