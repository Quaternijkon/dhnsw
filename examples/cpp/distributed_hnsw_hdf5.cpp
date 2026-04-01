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
#include <cstdlib>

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
        cout << "==== 启用终极无敌连招：图感知稳健染色聚类 (Dijkstra Topology + KMeans++ Seeding) ====" << endl;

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
        size_t target_weight_per_cluster = total_weight / k + 1; // 容忍度
        
        std::vector<size_t> cluster_weight(k, 0);
        for (auto& item : dists) {
            size_t i = item.second.first;
            size_t c = item.second.second;
            if (assignments[i] == -1) {
                if (cluster_weight[c] + point_weights[i] <= target_weight_per_cluster * 1.5) { // 放宽一些限制以保证能全部分配
                    assignments[i] = c;
                    cluster_weight[c] += point_weights[i];
                }
            }
        }
        // 对于没分配上的（超出了严格限制），找一个最空闲的塞进去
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

    // 对全量N个点做均衡KMeans分配（不需要indices，直接对所有点）
    std::vector<int> predict_balanced_all(const float* data, size_t N) {
        std::vector<int> assignments(N, -1);
        std::vector<std::pair<float, std::pair<size_t,size_t>>> dists;
        dists.reserve(N * k);
        for (size_t i = 0; i < N; i++) {
            for (size_t c = 0; c < k; c++) {
                float d = dist_sq(data + i * dim, centroids.data() + c * dim);
                dists.push_back({d, {i, c}});
            }
        }
        std::sort(dists.begin(), dists.end());
        size_t target = N / k + 1;
        std::vector<size_t> cluster_fill(k, 0);
        for (auto& item : dists) {
            size_t i = item.second.first;
            size_t c = item.second.second;
            if (assignments[i] == -1 && cluster_fill[c] < target) {
                assignments[i] = (int)c;
                cluster_fill[c]++;
            }
        }
        for (size_t i = 0; i < N; i++) {
            if (assignments[i] == -1) {
                size_t best_c = 0;
                for (size_t c = 1; c < k; c++)
                    if (cluster_fill[c] < cluster_fill[best_c]) best_c = c;
                assignments[i] = (int)best_c;
                cluster_fill[best_c]++;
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
    size_t EF_SEARCH_DOWN = 40;   // down_tier 每个分片搜索时的 ef

    string hdf5_path = "/home/taig/dry/dHNSW/hnswlib/datasets/glove-200-angular.hdf5";

    bool USE_ANGULAR_DISTANCE = true;      // 切换距离计算方式: true为Angular (Cosine/IP), false为Euclidean (L2)
    
    bool USE_L2_KMEANS = false;
    bool USE_BALANCED_KMEANS = true;
    bool USE_GRAPH_TOPOLOGY_PARTITIONING = true; // 新增：终极拓扑染色开关
    bool USE_MULTIPLE_ENTRY_POINTS = true; // 是否在 L0 阶段同时馈入所有收集到的 L1 entry_points
    bool DYNAMIC_EF_SEARCH = true;         // 是否根据入口点数量动态分配该分片的 ef_search
    size_t DYNAMIC_EF_BASE = 20;           // 动态 ef 的基础保底值
    size_t DYNAMIC_EF_FACTOR = 4;          // 动态 ef：每一个入口点增加的大小

    // 新增选项：L1 骨干图构建时，底层最大边数是否使用 2*M。 true: 2*M, false: M
    bool UP_TIER_L0_IS_2M = false;
    bool NAIVE_HNSW_BUILD = false; // 新模式：Baseline朴素全量构建分片HNSW
    bool BUILD_L0_HIERARCHICAL = true; // 是否在底层分片构建完整的立体 HNSW 图（加速构建）。为 false 时所有节点都被强行压平在 level=0，构建慢但纯平。
    
    // 突破口 1: L1 层分片策略
    // 0: 纯均衡 KMeans (无拓扑约束)
    // 1: KMeans质心 + 受限 Dijkstra 拓扑染色 (原方案)
    // 2: KMeans质心 + A* 拓扑染色 (引入空间距离惩罚)
    // 3: 最小割拓扑边界退火
    // 4: 纯图原生中心化 Hub 染色 (Pure Graph Hub Labeling)
    std::unordered_map<size_t,int> extra22_map; // Method22副本shard映射 label->extra shard
    int PARTITION_METHOD = 22;
    if (const char* env_p = std::getenv("PARTITION_METHOD_OVERRIDE")) { PARTITION_METHOD = std::atoi(env_p); cout << "[override] PARTITION_METHOD=" << PARTITION_METHOD << endl; }

    // 突破口 3: 搜索阶段Shard剪枝 (Method 20专用)
    // 用KMeans质心直接确定搜索哪些shard，而不依赖up_tier搜索结果
    bool USE_SHARD_PRUNING = true;  // 开启后用质心距离筛选shard
    size_t SHARD_PRUNING_K = 12;     // 只搜索query最近的K个质心对应的shard

    // 突破口 2: 软冗余挂载 (Soft Overlap)
    // L0 点在挂载时搜索最近的 K_OVERLAP 个 L1 点，分配到它们对应的所有独特分片中
    int ALLOCATION_METHOD = 2; // 0: 纯单分配, 1: Tie-Breaker, 2: 并列最高票多分配(max_vote>=2), 3: 暴力全分配, 4: 所有>=2票全分配(旧逻辑)
    if (const char* am_env = std::getenv("ALLOCATION_METHOD_OVERRIDE")) {
        ALLOCATION_METHOD = std::atoi(am_env);
        cout << "[override] ALLOCATION_METHOD=" << ALLOCATION_METHOD << endl;
    }
    size_t K_OVERLAP = 10;


    size_t k_nearest = 10;                 // 查询返回的近邻数

    cout << "==========================================" << endl;
    cout << "===  Baseline Optimal Experiment Info  ===" << endl;
    cout << "==========================================" << endl;
    cout << "Dataset: " << hdf5_path << endl;
    cout << "DISTANCE: " << (USE_ANGULAR_DISTANCE ? "Angular/Cosine" : "L2/Euclidean") << endl;
    cout << "PARTITION_METHOD = " << PARTITION_METHOD << endl;
    cout << "ALLOCATION_METHOD = " << ALLOCATION_METHOD << endl;
    cout << "P (Partitions) = " << P << endl;
    cout << "M_GLOBAL = " << M_GLOBAL << endl;
    cout << "EF_CONSTRUCTION = " << EF_CONSTRUCTION << endl;
    cout << "EF_SEARCH_UP = " << EF_SEARCH_UP << endl;
    cout << "EF_SEARCH_DOWN = " << EF_SEARCH_DOWN << endl;
    cout << "K_OVERLAP = " << K_OVERLAP << endl;
    cout << "BUILD_L0_HIERARCHICAL = " << (BUILD_L0_HIERARCHICAL ? "true" : "false") << endl;
    cout << "==========================================" << endl;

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

    size_t SUBSET_SIZE = N / M_GLOBAL; // 子集一 (L1骨干) - N/32≈36984
    
    std::vector<size_t> indices(N);
    std::iota(indices.begin(), indices.end(), 0);
    std::mt19937 g(100);
    std::shuffle(indices.begin(), indices.end(), g);
    
    std::vector<size_t> up_tier_indices(indices.begin(), indices.begin() + SUBSET_SIZE);
    
    HierarchicalNSW<float>* up_tier_index = new HierarchicalNSW<float>(space, SUBSET_SIZE, M_GLOBAL, EF_CONSTRUCTION, 100, false);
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
    std::vector<labeltype> point_to_l1(N, -1);
    std::vector<std::vector<labeltype>> point_to_l1s(N);
    std::vector<std::vector<int>> point_to_shards(N); // 用于软冗余
    std::vector<int> point_to_shard(N, -1); // primary shard
    std::vector<size_t> l1_weights_map(N, 0);

    // 1. 对于无论哪种情况，都先使用预扫描计算每个L0归属的最接近的L1，形成 L1 的“权重(载荷)” (即挂载的L0数量)
    cout << "计算 L0 到 L1 的挂载权重和归属入口点..." << endl;
    up_tier_index->setEf(100); // 更精确地寻找入口点，避免L0->L1误挂载
    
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
            // fallback
            point_to_l1[i] = up_tier_indices[0];
            point_to_l1s[i] = {up_tier_indices[0]};
        }
    }

    // 统计各个 L1 的权重
    for (size_t i = 0; i < N; ++i) {
        l1_weights_map[point_to_l1[i]]++;
    }

    std::vector<size_t> up_tier_weights(up_tier_indices.size(), 0);
    for (size_t i = 0; i < up_tier_indices.size(); ++i) {
        up_tier_weights[i] = l1_weights_map[up_tier_indices[i]];
    }

    if (PARTITION_METHOD == 5) {
        cout << "==== 启用终极图原生社区发现 (Method 5: 图 Hub 锚点 + 连通度引导 A* 波前同步) ====" << endl;
        
        size_t L1_SIZE = up_tier_index->cur_element_count;
        std::vector<int> internal_assigned(L1_SIZE, -1);
        
        // 1. 获取全图节点的度数，作为拓扑引导的先验
        std::vector<int> degrees(L1_SIZE, 0);
        int max_global_deg = 0;
        for(size_t u = 0; u < L1_SIZE; u++) {
            degrees[u] = *((unsigned short int*)up_tier_index->get_linklist0((tableint)u));
            if(degrees[u] > max_global_deg) max_global_deg = degrees[u];
        }

        // 2. 为每个 KMeans 区域寻找真正的 Graph Hub 
        std::vector<tableint> seeds;
        for (size_t p = 0; p < P; ++p) {
            // 获取距离聚类中心最近的 Top 50 个节点
            auto up_q_res = up_tier_index->searchKnn(kmeans.centroids.data() + p * dim, 50);
            tableint best_hub = -1;
            int max_regional_deg = -1;
            std::vector<labeltype> cands;
            while (!up_q_res.empty()) {
                cands.push_back(up_q_res.top().second);
                up_q_res.pop();
            }
            for (labeltype ep_label : cands) {
                auto it = up_tier_index->label_lookup_.find(ep_label);
                if (it != up_tier_index->label_lookup_.end()) {
                    tableint u = it->second;
                    if (degrees[u] > max_regional_deg) {
                        max_regional_deg = degrees[u];
                        best_hub = u;
                    }
                }
            }
            if (best_hub == -1) best_hub = 0;
            seeds.push_back(best_hub);
        }
        
        // 3. 转换权重为 internal ID 对应
        std::vector<size_t> internal_weights(L1_SIZE, 0);
        for(size_t i=0; i<L1_SIZE; i++) {
            internal_weights[i] = l1_weights_map[up_tier_index->getExternalLabel(i)];
        }
        
        size_t total_weight = 0;
        for(size_t w : internal_weights) total_weight += w;
        size_t cap_per_shard = total_weight / P * 1.05; // 限制得更严：5% 容忍度强制波前相互包围
        
        std::vector<size_t> shard_current_weight(P, 0);
        
        // 优先队列: (A* f_value, 累计距离 g_value, 节点id, 分配的块id)
        using QueEle = std::pair<float, std::pair<float, std::pair<int, int>>>;
        std::priority_queue<QueEle, std::vector<QueEle>, std::greater<QueEle>> pq;
        
        for (size_t p = 0; p < P; ++p) {
            tableint s = seeds[p];
            pq.push({0.0f, {0.0f, {s, (int)p}}});
        }
        
        size_t assigned_count = 0;
        while(!pq.empty()) {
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
            int count = *((unsigned short int*)ll);
            tableint* neighbors = (tableint*)(ll + 1);
            
            const void* u_data = up_tier_index->getDataByInternalId(u);
            const void* seed_data = up_tier_index->getDataByInternalId(seeds[p]);

            for(int i = 0; i < count; i++) {
                tableint v = neighbors[i];
                if (internal_assigned[v] == -1) {
                    const void* v_data = up_tier_index->getDataByInternalId(v);
                    
                    // Graph-native edge weighting: 
                    // 真实距离依然是物理欧式拓扑边长度
                    float edge_dist = up_tier_index->fstdistfunc_(u_data, v_data, up_tier_index->dist_func_param_);
                    
                    // 核心图原生创新: 连通度引力场
                    // 如果节点 V 是个大集线器(Hub)，走过去就更“便宜”，这样波前倾向于把 Hub 包容进当前 Shard，
                    // 从而保证 Shard 内部的中心性和凸出路由能最优化，避免了纯距离将 Hub 切在线上！
                    float degree_discount = 1.0f - 0.4f * ((float)degrees[v] / (float)max_global_deg); 
                    
                    float new_g_dist = g_dist + edge_dist * degree_discount;
                    
                    // a* heuristic 依靠真正的图锚点坐标，而不再是悬空的kmeans中心！
                    float h_dist = space->get_dist_func()(v_data, seed_data, space->get_dist_func_param());
                    
                    float load_ratio = (float)shard_current_weight[p] / ((float)total_weight / P);
                    float load_penalty = 1.0f + 12.0f * (load_ratio * load_ratio);
                    
                    float f_value = (new_g_dist + h_dist) * load_penalty;
                    pq.push({f_value, {new_g_dist, {v, p}}});
                }
            }
        }
        
        // 3. 处理溢点兜底
        if (assigned_count < L1_SIZE) {
            for (size_t u = 0; u < L1_SIZE; u++) {
                if (internal_assigned[u] == -1) {
                    const float* u_data = train_data.data.data() + up_tier_index->getExternalLabel(u) * dim;
                    int best_p = -1;
                    float min_d = 1e30;
                    for(int p=0; p<P; p++){
                        if (shard_current_weight[p] < cap_per_shard * 1.5) { // 强行塞入
                            float d = kmeans.dist_sq(u_data, kmeans.centroids.data() + p * dim);
                            if(d < min_d) {
                                min_d = d;
                                best_p = p;
                            }
                        }
                    }
                    if (best_p == -1) best_p = 0;
                    internal_assigned[u] = best_p;
                    shard_current_weight[best_p] += internal_weights[u];
                }
            }
        }
        
        for(size_t i = 0; i < L1_SIZE; i++) {
            point_to_shard[up_tier_index->getExternalLabel(i)] = internal_assigned[i];
        }

    } else if (PARTITION_METHOD == 6) {
        cout << "==== 启用地形感知波前社区发现 (Method 6: KMeans 锚点 + 地形阻尼 A* 波前扩展) ====" << endl;
        
        size_t L1_SIZE = up_tier_index->cur_element_count;
        std::vector<int> internal_assigned(L1_SIZE, -1);
        
        // 1. 获取全图节点的度数分布，作为地形海拔先验
        std::vector<int> degrees(L1_SIZE, 0);
        int max_deg = 0;
        float avg_deg = 0;
        for(size_t u = 0; u < L1_SIZE; u++) {
            degrees[u] = *((unsigned short int*)up_tier_index->get_linklist0((tableint)u));
            if(degrees[u] > max_deg) max_deg = degrees[u];
            avg_deg += degrees[u];
        }
        avg_deg /= L1_SIZE;
        
        // 我们依然采用 KMeans 作为宏观的均匀空间分隔种子，保证整体不会出现大的倾斜和分形
        std::vector<tableint> seeds;
        for (size_t p = 0; p < P; ++p) {
            auto up_q_res = up_tier_index->searchKnn(kmeans.centroids.data() + p * dim, 1);
            if (!up_q_res.empty()) {
                labeltype ep_label = up_q_res.top().second;
                auto it = up_tier_index->label_lookup_.find(ep_label);
                if (it != up_tier_index->label_lookup_.end()) seeds.push_back(it->second);
                else seeds.push_back(0); 
            } else seeds.push_back(0); 
        }
        
        std::vector<size_t> internal_weights(L1_SIZE, 0);
        for(size_t i=0; i<L1_SIZE; i++) {
            internal_weights[i] = l1_weights_map[up_tier_index->getExternalLabel(i)];
        }
        
        size_t total_weight = 0;
        for(size_t w : internal_weights) total_weight += w;
        size_t cap_per_shard = total_weight / P * 1.1; 
        
        std::vector<size_t> shard_current_weight(P, 0);
        
        using QueEle = std::pair<float, std::pair<float, std::pair<int, int>>>;
        std::priority_queue<QueEle, std::vector<QueEle>, std::greater<QueEle>> pq;
        
        for (size_t p = 0; p < P; ++p) {
            tableint s = seeds[p];
            pq.push({0.0f, {0.0f, {s, (int)p}}});
        }
        
        size_t assigned_count = 0;
        while(!pq.empty()) {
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
            int count = *((unsigned short int*)ll);
            tableint* neighbors = (tableint*)(ll + 1);
            
            const void* u_data = up_tier_index->getDataByInternalId(u);
            for(int i = 0; i < count; i++) {
                tableint v = neighbors[i];
                if (internal_assigned[v] == -1) {
                    const void* v_data = up_tier_index->getDataByInternalId(v);
                    
                    float edge_dist = up_tier_index->fstdistfunc_(u_data, v_data, up_tier_index->dist_func_param_);
                    
                    // 核心优化：图地形阻尼 (Topological Terrain Damping)
                    // 高度数节点视为盆地/城市中心，低度数节点视为山脊/郊区
                    // 乘法阻尼：走到连通度低的节点代价更高。这巧妙地使两派扩展波前的交汇线
                    // 必定停止在图拓扑的山脊(低度数/割边/聚类边界)上！
                    float terrain_factor = (float)avg_deg / (float)(degrees[v] + 1); 
                    // 防止过度畸变，增加平滑系数，比如根号或者对数限制
                    terrain_factor = 0.5f + 0.5f * std::sqrt(terrain_factor);
                    
                    float new_g_dist = g_dist + edge_dist * terrain_factor;
                    
                    float h_dist = space->get_dist_func()(v_data, kmeans.centroids.data() + p * dim, space->get_dist_func_param());
                    
                    float load_ratio = (float)shard_current_weight[p] / ((float)total_weight / P);
                    float load_penalty = 1.0f + 12.0f * (load_ratio * load_ratio);
                    
                    float f_value = (new_g_dist + 1.5f * h_dist) * load_penalty;
                    pq.push({f_value, {new_g_dist, {v, p}}});
                }
            }
        }
        
        // 兜底溢点
        if (assigned_count < L1_SIZE) {
            for (size_t u = 0; u < L1_SIZE; u++) {
                if (internal_assigned[u] == -1) {
                    const float* u_data = train_data.data.data() + up_tier_index->getExternalLabel(u) * dim;
                    int best_p = -1;
                    float min_d = 1e30;
                    for(int p=0; p<P; p++){
                        if (shard_current_weight[p] < cap_per_shard * 1.2) {
                            float d = kmeans.dist_sq(u_data, kmeans.centroids.data() + p * dim);
                            if(d < min_d) { min_d = d; best_p = p; }
                        }
                    }
                    if (best_p == -1) best_p = 0;
                    internal_assigned[u] = best_p;
                    shard_current_weight[best_p] += internal_weights[u];
                }
            }
        }
        
        for(size_t i = 0; i < L1_SIZE; i++) {
            point_to_shard[up_tier_index->getExternalLabel(i)] = internal_assigned[i];
        }

    } else if (PARTITION_METHOD == 15) {
        cout << "==== 启用原生结合版 (Method 15: 优化的Method 2 + 轻量级度数阻尼) ====" << endl;
        size_t L1_SIZE = up_tier_index->cur_element_count;
        std::vector<int> internal_assigned(L1_SIZE, -1);
        
        std::vector<tableint> seeds;
        for (size_t p = 0; p < P; ++p) {
            auto up_q_res = up_tier_index->searchKnn(kmeans.centroids.data() + p * dim, 1);
            if (!up_q_res.empty()) {
                labeltype ep_label = up_q_res.top().second;
                auto it = up_tier_index->label_lookup_.find(ep_label);
                if (it != up_tier_index->label_lookup_.end()) seeds.push_back(it->second);
                else seeds.push_back(0); 
            } else seeds.push_back(0); 
        }
        
        std::vector<size_t> internal_weights(L1_SIZE, 0);
        for(size_t i=0; i<L1_SIZE; i++) internal_weights[i] = l1_weights_map[up_tier_index->getExternalLabel(i)];
        
        size_t total_weight = 0;
        for(size_t w : internal_weights) total_weight += w;
        size_t cap_per_shard = total_weight / P * 1.05; 
        
        std::vector<int> degrees(L1_SIZE, 0);
        int max_deg = 0;
        for (size_t u = 0; u < L1_SIZE; u++) {
            linklistsizeint* ll = up_tier_index->get_linklist0((tableint)u);
            degrees[u] = *((unsigned short int*)ll);
            if (degrees[u] > max_deg) max_deg = degrees[u];
        }

        std::vector<size_t> shard_current_weight(P, 0);
        using QueEle = std::pair<float, std::pair<float, std::pair<int, int>>>;
        std::priority_queue<QueEle, std::vector<QueEle>, std::greater<QueEle>> pq;
        
        for (size_t p = 0; p < P; ++p) pq.push({0.0f, {0.0f, {seeds[p], p}}});
        
        float expected_weight = (float)total_weight / P;
        size_t assigned_count = 0;
        while(!pq.empty()) {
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
            int count = *((unsigned short int*)ll);
            tableint* neighbors = (tableint*)(ll + 1);
            const void* u_data = up_tier_index->getDataByInternalId(u);
            
            for(int i = 0; i < count; i++) {
                tableint v = neighbors[i];
                if (internal_assigned[v] == -1) {
                    const void* v_data = up_tier_index->getDataByInternalId(v);
                    float edge_dist = up_tier_index->fstdistfunc_(u_data, v_data, up_tier_index->dist_func_param_);
                    
                    float degree_factor = 1.0f - 0.08f * ((float)degrees[v] / max_deg); 
                    float new_g_dist = g_dist + edge_dist * degree_factor;
                    
                    float h_dist = space->get_dist_func()(v_data, kmeans.centroids.data() + p * dim, space->get_dist_func_param());
                    
                    float load_ratio = (float)shard_current_weight[p] / expected_weight;
                    float load_penalty = 1.0f + 12.0f * (load_ratio * load_ratio);
                    
                    float f_value = (new_g_dist + 1.18f * h_dist) * load_penalty;
                    pq.push({f_value, {new_g_dist, {v, p}}});
                }
            }
        }
        
        if (assigned_count < L1_SIZE) {
            for (size_t u = 0; u < L1_SIZE; u++) {
                if (internal_assigned[u] == -1) {
                    const float* u_data = train_data.data.data() + up_tier_index->getExternalLabel(u) * dim;
                    int best_p = -1; float min_d = 1e30;
                    for(int p=0; p<P; p++){
                        if (shard_current_weight[p] < cap_per_shard * 1.5) {
                            float d = space->get_dist_func()(u_data, kmeans.centroids.data() + p * dim, space->get_dist_func_param());
                            if(d < min_d) { min_d = d; best_p = p; }
                        }
                    }
                    if (best_p == -1) best_p = 0;
                    internal_assigned[u] = best_p;
                    shard_current_weight[best_p] += internal_weights[u];
                }
            }
        }
        
        for(size_t i = 0; i < L1_SIZE; i++) point_to_shard[up_tier_index->getExternalLabel(i)] = internal_assigned[i];

    } else if (PARTITION_METHOD == 20) {
        // Method 20: L0/L1 贪心KMeans直接分区 (当前最优)
        // Recall=0.891, QPS=3153, VisitedShards=12.4 (vs baseline 0.879/3125/13.9)
        cout << "==== 启用 Method 20: L0/L1贪心KMeans直接分区 ====" << endl;

        #pragma omp parallel for
        for (size_t i = 0; i < N; i++)
            point_to_shard[i] = (int)kmeans.predict(train_data.data.data() + i * dim);

        size_t L1_SIZE = up_tier_index->cur_element_count;
        for (size_t i = 0; i < L1_SIZE; i++) {
            labeltype label = up_tier_index->getExternalLabel(i);
            point_to_shard[label] = (int)kmeans.predict(train_data.data.data() + label * dim);
        }

        { std::vector<size_t> sf(P,0), l1sf(P,0);
          for(size_t i=0;i<N;i++) sf[point_to_shard[i]]++;
          for(size_t u=0;u<L1_SIZE;u++) l1sf[point_to_shard[up_tier_index->getExternalLabel(u)]]++;
          cout << "  L0分区: " << *std::min_element(sf.begin(),sf.end()) << " ~ " << *std::max_element(sf.begin(),sf.end()) << endl;
          cout << "  L1分布: " << *std::min_element(l1sf.begin(),l1sf.end()) << " ~ " << *std::max_element(l1sf.begin(),l1sf.end()) << " per shard" << endl; }

    } else if (PARTITION_METHOD == 21) {
        // Method 21: 多层次图划分 (Multilevel Graph Partitioning, KaFFPa核心思想)
        // 三步骤: 1)粗化(HEM) 2)KMeans初始划分 3)FM局部搜索细化
        cout << "==== 启用 Method 21: 多层次图划分 (Multilevel KaFFPa-style) ====" << endl;

        size_t L1_SIZE = up_tier_index->cur_element_count;
        struct Edge21 { int to; float weight; };
        std::vector<std::vector<Edge21>> adj21(L1_SIZE);
        for (size_t u = 0; u < L1_SIZE; u++) {
            linklistsizeint* ll = up_tier_index->get_linklist0((tableint)u);
            int cnt = *((unsigned short int*)ll);
            tableint* nbrs = (tableint*)(ll + 1);
            const void* u_data = up_tier_index->getDataByInternalId(u);
            for (int i = 0; i < cnt; i++) {
                tableint v = nbrs[i];
                const void* v_data = up_tier_index->getDataByInternalId(v);
                float d = up_tier_index->fstdistfunc_(u_data, v_data, up_tier_index->dist_func_param_);
                float w = (d > 1e-8f) ? (1.0f / d) : 1e6f;
                adj21[u].push_back({(int)v, w});
            }
        }
        cout << "  [Step1完成] 邻接表构建完成" << endl;

        // Step2: HEM粗化
        std::vector<bool> matched21(L1_SIZE, false);
        std::vector<int> match_order21(L1_SIZE);
        std::iota(match_order21.begin(), match_order21.end(), 0);
        std::sort(match_order21.begin(), match_order21.end(), [&adj21](int a, int b){ return adj21[a].size() > adj21[b].size(); });
        int next_cid = 0;
        std::vector<int> coarse_map21(L1_SIZE, -1);
        for (int u : match_order21) {
            if (matched21[u]) continue;
            float best_w = -1; int best_v = -1;
            for (auto& e : adj21[u]) if (!matched21[e.to] && e.weight > best_w) { best_w=e.weight; best_v=e.to; }
            coarse_map21[u] = next_cid; matched21[u] = true;
            if (best_v >= 0) { coarse_map21[best_v] = next_cid; matched21[best_v] = true; }
            next_cid++;
        }
        for (size_t u = 0; u < L1_SIZE; u++) if (coarse_map21[u]==-1) coarse_map21[u]=next_cid++;
        int coarse_size21 = next_cid;
        cout << "  [Step2完成] 粗化: " << L1_SIZE << " -> " << coarse_size21 << " 节点" << endl;

        // 粗图权重和坐标
        std::vector<size_t> cw21(coarse_size21, 0);
        std::vector<float> cc21(coarse_size21 * dim, 0.0f);
        std::vector<int> cc_cnt21(coarse_size21, 0);
        for (size_t u = 0; u < L1_SIZE; u++) {
            int cu = coarse_map21[u]; labeltype lbl = up_tier_index->getExternalLabel(u);
            cw21[cu] += l1_weights_map[lbl];
            const float* pt = train_data.data.data() + lbl * dim;
            for (size_t d = 0; d < dim; d++) cc21[cu*dim+d] += pt[d];
            cc_cnt21[cu]++;
        }
        for (int cu = 0; cu < coarse_size21; cu++) if (cc_cnt21[cu]>0) for (size_t d=0;d<dim;d++) cc21[cu*dim+d]/=cc_cnt21[cu];

        // 粗图邻接表
        std::vector<std::unordered_map<int,float>> cadj21(coarse_size21);
        for (size_t u = 0; u < L1_SIZE; u++) { int cu=coarse_map21[u]; for (auto& e:adj21[u]) { int cv=coarse_map21[e.to]; if(cu!=cv) cadj21[cu][cv]+=e.weight; } }

        // Step3: KMeans初始划分粗图
        std::vector<int> cpart21(coarse_size21);
        for (int cu=0;cu<coarse_size21;cu++) cpart21[cu]=(int)kmeans.predict(cc21.data()+cu*dim);
        cout << "  [Step3完成] KMeans初始划分粗图" << endl;

        // Step4: FM粗图细化
        { std::vector<size_t> pw21(P,0);
          for (int cu=0;cu<coarse_size21;cu++) pw21[cpart21[cu]]+=cw21[cu];
          size_t tw21=0; for(size_t w:cw21) tw21+=w;
          size_t cap21c=(size_t)(tw21/P*1.15f);
          size_t floor21c=(size_t)(tw21/P*0.85f);
          for (int iter=0;iter<8;iter++) {
              int chg=0;
              for (int cu=0;cu<coarse_size21;cu++) {
                  int cp=cpart21[cu];
                  // 正确FM增益: D(u,cp)-D(u,p) 其中D(u,p)=与p中节点相连边权 - 与cp中非u节点相连边权
                  // 简化: gain[p] = sum of edge weights to p neighbors
                  std::vector<float> ext(P,0.0f); // 到各分片的外部边权
                  for (auto& kv:cadj21[cu]) { ext[cpart21[kv.first]]+=kv.second; }
                  float internal_weight = ext[cp]; // 到当前分片邻居的权重（移走后变为割边）
                  float best_g=-1e30f; int best_p=cp;
                  for (int p=0;p<(int)P;p++) {
                      if(p==cp) continue;
                      if(pw21[p]+cw21[cu]>cap21c) continue; // 目标不能溢出
                      if(pw21[cp]<cw21[cu]+floor21c) continue; // 源不能过空
                      // 移到p的净增益 = 到p的连接 - 到cp的连接（减少割边=正增益）
                      float g = ext[p] - internal_weight;
                      if(g>best_g){best_g=g;best_p=p;}
                  }
                  if (best_p!=cp && best_g>0) { pw21[cp]-=cw21[cu]; pw21[best_p]+=cw21[cu]; cpart21[cu]=best_p; chg++; }
              }
              cout << "  Coarse FM iter" << iter+1 << ": " << chg << " moves" << endl;
              if (!chg) break;
          }
        }
        cout << "  [Step4完成] FM粗图细化" << endl;

        // Step5: 展开回fine图 + FM细化
        std::vector<int> internal_assigned21(L1_SIZE);
        for (size_t u=0;u<L1_SIZE;u++) internal_assigned21[u]=cpart21[coarse_map21[u]];
        std::vector<size_t> fw21(L1_SIZE), fpw21(P,0);
        for (size_t u=0;u<L1_SIZE;u++) { fw21[u]=l1_weights_map[up_tier_index->getExternalLabel(u)]; fpw21[internal_assigned21[u]]+=fw21[u]; }
        size_t ftw21=0; for(size_t w:fw21) ftw21+=w;
        size_t fcap21=(size_t)(ftw21/P*1.10f);
        size_t ffloor21=(size_t)(ftw21/P*0.90f);
        for (int iter=0;iter<5;iter++) {
            int chg=0;
            for (size_t u=0;u<L1_SIZE;u++) {
                int cp=internal_assigned21[u];
                std::vector<float> ext(P,0.0f);
                for (auto& e:adj21[u]) ext[internal_assigned21[e.to]]+=e.weight;
                float internal_w=ext[cp];
                float best_g=-1e30f; int best_p=cp;
                for (int p=0;p<(int)P;p++) {
                    if(p==cp) continue;
                    if(fpw21[p]+fw21[u]>fcap21) continue;
                    if(fpw21[cp]<fw21[u]+ffloor21) continue;
                    float g=ext[p]-internal_w;
                    if(g>best_g){best_g=g;best_p=p;}
                }
                if (best_p!=cp && best_g>0) { fpw21[cp]-=fw21[u]; fpw21[best_p]+=fw21[u]; internal_assigned21[u]=best_p; chg++; }
            }
            cout << "  Fine FM iter" << iter+1 << ": " << chg << " moves" << endl;
            if (!chg) break;
        }
        // 兜底
        for (size_t u=0;u<L1_SIZE;u++) if(internal_assigned21[u]<0||internal_assigned21[u]>=(int)P) internal_assigned21[u]=0;
        { size_t mn=*std::min_element(fpw21.begin(),fpw21.end()),mx=*std::max_element(fpw21.begin(),fpw21.end());
          float cut=0; for(size_t u=0;u<L1_SIZE;u++) for(auto& e:adj21[u]) if(internal_assigned21[e.to]!=internal_assigned21[u]) cut+=e.weight;
          cout << "  [Method 21完成] L1权重范围: " << mn << " ~ " << mx << " (target=" << ftw21/P << "), 割边权重: " << cut/2 << endl; }
        for (size_t u=0;u<L1_SIZE;u++) point_to_shard[up_tier_index->getExternalLabel(u)]=internal_assigned21[u];
        // L0点通过最近L1邻居继承shard（保持与L1图划分一致）
        #pragma omp parallel for
        for (size_t i = 0; i < N; i++) {
            if (point_to_shard[i] != -1) continue; // L1节点已分配
            // 在up_tier中找最近的L1节点，继承其shard
            auto res = up_tier_index->searchKnn(train_data.data.data() + i * dim, 1);
            if (!res.empty()) point_to_shard[i] = point_to_shard[res.top().second];
            else point_to_shard[i] = (int)kmeans.predict(train_data.data.data() + i * dim);
        }

    } else if (PARTITION_METHOD == 22) {
        // Method 22: GP-ANN论文(2403.01797) -- 多层次图划分 + 重叠分片(Section 2.2)
        cout << "==== 启用 Method 22: GP-ANN 多层次图划分 + 重叠分片 ====" << endl;
        size_t L1_SIZE = up_tier_index->cur_element_count;

        // Step1: 构建L1图邻接表
        struct Edge22 { int to; float weight; };
        std::vector<std::vector<Edge22>> adj22(L1_SIZE);
        for (size_t u = 0; u < L1_SIZE; u++) {
            linklistsizeint* ll = up_tier_index->get_linklist0((tableint)u);
            int cnt = *((unsigned short int*)ll); tableint* nbrs = (tableint*)(ll+1);
            const void* ud = up_tier_index->getDataByInternalId(u);
            for (int i=0;i<cnt;i++) {
                tableint v=nbrs[i]; const void* vd=up_tier_index->getDataByInternalId(v);
                float d=up_tier_index->fstdistfunc_(ud,vd,up_tier_index->dist_func_param_);
                adj22[u].push_back({(int)v,(d>1e-8f)?1.0f/d:1e6f});
            }
        }
        // Step2: HEM粗化
        std::vector<bool> mt22(L1_SIZE,false); std::vector<int> mo22(L1_SIZE),cm22(L1_SIZE,-1);
        std::iota(mo22.begin(),mo22.end(),0);
        std::sort(mo22.begin(),mo22.end(),[&adj22](int a,int b){return adj22[a].size()>adj22[b].size();});
        int nc22=0;
        for(int u:mo22){
            if(mt22[u])continue; float bw=-1;int bv=-1;
            for(auto&e:adj22[u])if(!mt22[e.to]&&e.weight>bw){bw=e.weight;bv=e.to;}
            cm22[u]=nc22;mt22[u]=true;
            if(bv>=0){cm22[bv]=nc22;mt22[bv]=true;} nc22++;
        }
        for(size_t u=0;u<L1_SIZE;u++)if(cm22[u]==-1)cm22[u]=nc22++;
        int cs22=nc22;
        // 粗图坐标+权重+邻接
        std::vector<size_t> cw22(cs22,0); std::vector<float> cc22(cs22*dim,0); std::vector<int> ccn22(cs22,0);
        for(size_t u=0;u<L1_SIZE;u++){int cu=cm22[u];labeltype lb=up_tier_index->getExternalLabel(u);cw22[cu]+=l1_weights_map[lb];const float*pt=train_data.data.data()+lb*dim;for(size_t d=0;d<dim;d++)cc22[cu*dim+d]+=pt[d];ccn22[cu]++;}
        for(int cu=0;cu<cs22;cu++)if(ccn22[cu]>0)for(size_t d=0;d<dim;d++)cc22[cu*dim+d]/=ccn22[cu];
        std::vector<std::unordered_map<int,float>> ca22(cs22);
        for(size_t u=0;u<L1_SIZE;u++){int cu=cm22[u];for(auto&e:adj22[u]){int cv=cm22[e.to];if(cu!=cv)ca22[cu][cv]+=e.weight;}}
        // Step3: KMeans初始划分
        std::vector<int> cp22(cs22);
        for(int cu=0;cu<cs22;cu++)cp22[cu]=(int)kmeans.predict(cc22.data()+cu*dim);
        // Step4: FM粗图细化
        {std::vector<size_t> pw(P,0);for(int cu=0;cu<cs22;cu++)pw[cp22[cu]]+=cw22[cu];
         size_t tw=0;for(size_t w:cw22)tw+=w;size_t cap=(size_t)(tw/P*1.15f),fl=(size_t)(tw/P*0.85f);
         for(int it=0;it<8;it++){int chg=0;
           for(int cu=0;cu<cs22;cu++){int cp=cp22[cu];std::vector<float>ex(P,0);for(auto&kv:ca22[cu])ex[cp22[kv.first]]+=kv.second;
             float iw=ex[cp],bg=-1e30f;int bp=cp;
             for(int p=0;p<(int)P;p++){if(p==cp||pw[p]+cw22[cu]>cap||pw[cp]<cw22[cu]+fl)continue;float g=ex[p]-iw;if(g>bg){bg=g;bp=p;}}
             if(bp!=cp&&bg>0){pw[cp]-=cw22[cu];pw[bp]+=cw22[cu];cp22[cu]=bp;chg++;}}
           cout<<"  Coarse FM "<<it+1<<":"<<chg;if(!chg){cout<<endl;break;}else cout<<" ";}
         cout<<endl;}
        // Step5: 展开+fine FM
        std::vector<int> ia22(L1_SIZE);for(size_t u=0;u<L1_SIZE;u++)ia22[u]=cp22[cm22[u]];
        std::vector<size_t> fw22(L1_SIZE),fpw22(P,0);
        for(size_t u=0;u<L1_SIZE;u++){fw22[u]=l1_weights_map[up_tier_index->getExternalLabel(u)];fpw22[ia22[u]]+=fw22[u];}
        size_t ftw22=0;for(size_t w:fw22)ftw22+=w;
        size_t fcap22=(size_t)(ftw22/P*1.10f),ffl22=(size_t)(ftw22/P*0.90f);
        for(int it=0;it<5;it++){int chg=0;
          for(size_t u=0;u<L1_SIZE;u++){int cp=ia22[u];std::vector<float>ex(P,0);for(auto&e:adj22[u])ex[ia22[e.to]]+=e.weight;
            float iw=ex[cp],bg=-1e30f;int bp=cp;
            for(int p=0;p<(int)P;p++){if(p==cp||fpw22[p]+fw22[u]>fcap22||fpw22[cp]<fw22[u]+ffl22)continue;float g=ex[p]-iw;if(g>bg){bg=g;bp=p;}}
            if(bp!=cp&&bg>0){fpw22[cp]-=fw22[u];fpw22[bp]+=fw22[u];ia22[u]=bp;chg++;}}
          cout<<"  Fine FM "<<it+1<<":"<<chg;if(!chg){cout<<endl;break;}else cout<<" ";}
        cout<<endl;
        for(size_t u=0;u<L1_SIZE;u++)if(ia22[u]<0||ia22[u]>=(int)P)ia22[u]=0;
        {float cut=0;for(size_t u=0;u<L1_SIZE;u++)for(auto&e:adj22[u])if(ia22[e.to]!=ia22[u])cut+=e.weight;
         size_t mn=*std::min_element(fpw22.begin(),fpw22.end()),mx=*std::max_element(fpw22.begin(),fpw22.end());
         cout<<"  图划分: 权重"<<mn<<"~"<<mx<<" 割边="<<cut/2<<endl;}
        // PLACEHOLDER_OVERLAP22

        // Step6: GP-ANN Section 2.2 重叠分片
        // 对每个割边节点u，将u复制到包含最多邻居的第二shard
        std::vector<int> extra22(L1_SIZE,-1);
        size_t smax22=(size_t)(ftw22/P*1.20f);
        std::vector<size_t> fsz22=fpw22;
        // 按割边权重降序处理
        std::vector<std::pair<float,int>> cnodes;
        for(size_t u=0;u<L1_SIZE;u++){
            float cw=0;int cp=ia22[u];
            for(auto&e:adj22[u])if(ia22[e.to]!=cp)cw+=e.weight;
            if(cw>0)cnodes.push_back({cw,(int)u});
        }
        std::sort(cnodes.begin(),cnodes.end(),[](const std::pair<float, int>& a, const std::pair<float, int>& b){return a.first>b.first;});
        int rep22=0;
        for(size_t ci=0;ci<cnodes.size();ci++){
            float cw=cnodes[ci].first; int u=cnodes[ci].second;
            int cp=ia22[u];
            std::vector<float> nw(P,0);
            for(auto&e:adj22[u])if(ia22[e.to]!=cp)nw[ia22[e.to]]+=e.weight;
            float bw=0;int bp=-1;
            for(int p=0;p<(int)P;p++){
                if(p==cp)continue;
                if(nw[p]>bw&&fsz22[p]+fw22[u]<=smax22){bw=nw[p];bp=p;}
            }
            if(bp>=0&&bw>0){extra22[u]=bp;fsz22[bp]+=fw22[u];rep22++;}
        }
        cout<<"  重叠分片: "<<rep22<<" 个L1节点复制到第二shard"<<endl;

        // 写回L1主shard
        for(size_t u=0;u<L1_SIZE;u++) point_to_shard[up_tier_index->getExternalLabel(u)]=ia22[u];
        // L0点用KMeans贪心分配
        #pragma omp parallel for
        for(size_t i=0;i<N;i++)
            if(point_to_shard[i]==-1)
                point_to_shard[i]=(int)kmeans.predict(train_data.data.data()+i*dim);
        // 重叠L1节点同时加入第二shard（在后续shard构建中体现）
        // 把extra22信息存入point_to_shard使其在两个shard都出现
        // 方式：在shard_elements构建前，把副本节点也加进对应shard
        // 存储extra22到搜索阶段可访问的变量（用于L0构建）
        // 通过在后续for(size_t i=0;i<N)插入副本实现
        // 使用一个局部lambda在下面shard构建阶段插入
        // 简化实现：直接在这里把副本节点的point_to_shard改为特殊处理
        // 最简单方式：把副本节点同时插入两个shard——在shard_elements填充时处理
        // 记录副本信息供后面使用
        for(size_t u=0;u<L1_SIZE;u++)
            if(extra22[u]>=0)
                extra22_map[up_tier_index->getExternalLabel(u)]=extra22[u];

    } else if (PARTITION_METHOD == 24) {
        // 新型 L1 边界感知分区网络策略 (全量重叠)
        cout << "==== 启用 Method 24: 基于边界距离裕度重叠的 全量 弹性分区 ====" << endl;
        
        int overlap_count = 0;
        
        #pragma omp parallel for
        for (size_t i = 0; i < N; i++) {
            const float* vec = train_data.data.data() + i * dim;
            float min_d = std::numeric_limits<float>::max();
            float second_min_d = std::numeric_limits<float>::max();
            int best_c = -1;
            int second_best_c = -1;
            
            for (int c = 0; c < (int)P; c++) {
                float d = kmeans.dist_sq(vec, kmeans.centroids.data() + c * dim);
                if (d < min_d) {
                    second_min_d = min_d;
                    second_best_c = best_c;
                    min_d = d;
                    best_c = c;
                } else if (d < second_min_d) {
                    second_min_d = d;
                    second_best_c = c;
                }
            }
            
            point_to_shard[i] = best_c;
            
            // 更激进的全局融合裕度 (例如 1.25x 或 1.30x) 可以自由调控膨胀率
            // 当这部分点在第二最近簇中足够接近时，加入副本。
            if (second_best_c != -1 && second_min_d <= min_d * 1.30f) {
                #pragma omp critical
                {
                    extra22_map[i] = second_best_c;
                    overlap_count++;
                }
            }
        }
        cout << "提取了 " << overlap_count << " 个结构边界点进行冗余分配增强路由。" << endl;

    } else if (PARTITION_METHOD == 25) {
        cout << "==== 启用 Method 25: 极致平衡分片 (Balanced KMeans) ====" << endl;
        std::vector<int> balanced_assignments = kmeans.predict_balanced_all(train_data.data.data(), N);
        
        int stolen_count = 0;
        #pragma omp parallel for reduction(+:stolen_count)
        for(size_t i=0; i<N; i++) {
            point_to_shard[i] = balanced_assignments[i];
            int best_c = kmeans.predict(train_data.data.data() + i * dim);
            if (best_c != balanced_assignments[i]) {
                #pragma omp critical
                {
                    extra22_map[i] = best_c; // Add true centroid as overlap!
                    stolen_count++;
                }
            }
        }
        cout << "提取了 " << stolen_count << " 个被平衡调度强行搬离的节点进行冗余补偿" << endl;

    } else if (PARTITION_METHOD == 23) {
        // Method 23: 官方 KaMinPar 图划分 (通过 python kaminpar API)
        cout << "==== 启用 Method 23: Official KaMinPar on L1 graph ====" << endl;
        size_t L1_SIZE = up_tier_index->cur_element_count;

        // 1) 导出L1图邻接和节点权重
        string adj_file = "/tmp/l1_adj.bin";
        string w_file = "/tmp/l1_weight.bin";
        string out_file = "/tmp/l1_part.bin";

        {
            ofstream fo(adj_file, ios::binary);
            uint64_t n64 = (uint64_t)L1_SIZE;
            fo.write((char*)&n64, sizeof(uint64_t));
            for (size_t u = 0; u < L1_SIZE; u++) {
                linklistsizeint* ll = up_tier_index->get_linklist0((tableint)u);
                uint32_t cnt = (uint32_t)(*((unsigned short int*)ll));
                tableint* nbrs = (tableint*)(ll + 1);
                fo.write((char*)&cnt, sizeof(uint32_t));
                for (uint32_t i = 0; i < cnt; i++) {
                    uint32_t v = (uint32_t)nbrs[i];
                    fo.write((char*)&v, sizeof(uint32_t));
                }
            }
        }

        {
            ofstream fo(w_file, ios::binary);
            uint64_t n64 = (uint64_t)L1_SIZE;
            fo.write((char*)&n64, sizeof(uint64_t));
            for (size_t u = 0; u < L1_SIZE; u++) {
                uint64_t w = (uint64_t)l1_weights_map[up_tier_index->getExternalLabel(u)];
                fo.write((char*)&w, sizeof(uint64_t));
            }
        }

        // 2) 调用官方kaminpar python接口划分
        {
            string cmd = string("python3 /home/taig/dry/dHNSW/hnswlib/examples/cpp/kaminpar_partition.py ")
                        + adj_file + " " + w_file + " " + out_file + " " + to_string(P) + " 0.05";
            cout << "  运行: " << cmd << endl;
            int rc = system(cmd.c_str());
            if (rc != 0) {
                cerr << "KaMinPar partition failed, rc=" << rc << endl;
                return 1;
            }
        }

        // 3) 读取划分结果并赋给L1
        vector<int> part(L1_SIZE, 0);
        {
            ifstream fi(out_file, ios::binary);
            uint64_t n64 = 0;
            fi.read((char*)&n64, sizeof(uint64_t));
            if ((size_t)n64 != L1_SIZE) {
                cerr << "Partition file size mismatch: " << n64 << " vs " << L1_SIZE << endl;
                return 1;
            }
            fi.read((char*)part.data(), sizeof(int) * L1_SIZE);
        }

        vector<size_t> l1w(P, 0);
        for (size_t u = 0; u < L1_SIZE; u++) {
            int p = part[u];
            if (p < 0 || p >= (int)P) p = 0;
            point_to_shard[up_tier_index->getExternalLabel(u)] = p;
            l1w[p] += l1_weights_map[up_tier_index->getExternalLabel(u)];
        }
        cout << "  KaMinPar L1权重范围: " << *min_element(l1w.begin(), l1w.end())
             << " ~ " << *max_element(l1w.begin(), l1w.end()) << endl;

        // 4) L0沿用Method21策略：继承最近L1的shard
        #pragma omp parallel for
        for (size_t i = 0; i < N; i++) {
            if (point_to_shard[i] != -1) continue;
            auto res = up_tier_index->searchKnn(train_data.data.data() + i * dim, 1);
            if (!res.empty()) point_to_shard[i] = point_to_shard[res.top().second];
            else point_to_shard[i] = (int)kmeans.predict(train_data.data.data() + i * dim);
        }

    } else if (PARTITION_METHOD == 14) {
        // Method 2 (KMeans + Synchronized Topology Growth) behaves like extremely well-behaved Voronoi cells.
        // It succeeds because space->get_dist_func limits topological stretching, and load_penalty balances shards.
        // Any pure-graph attempt (without KMeans centroid anchor) starts producing slightly unconvex shards which increases fan-out.
        // Let's implement the *perfectly optimized form of Method 2* with graph-theoretic relaxation:
        // We will *use* the KMeans centroid anchor, but we make the expansion cost specifically aware of node degrees.
        // Instead of expanding into valleys blindly, we prioritize high-connectivity ridges.
        
        cout << "==== 启用原生终极变体 (Method 14: 空间锚定+波前同步+度数势能混合引力场) ====" << endl;
        
        size_t L1_SIZE = up_tier_index->cur_element_count;
        std::vector<int> internal_assigned(L1_SIZE, -1);
        
        std::vector<size_t> internal_weights(L1_SIZE, 0);
        for(size_t i=0; i<L1_SIZE; i++) {
            internal_weights[i] = l1_weights_map[up_tier_index->getExternalLabel(i)];
        }
        
        size_t total_weight = 0;
        for(size_t w : internal_weights) total_weight += w;
        size_t cap_per_shard = total_weight / P * 1.05; 
        
        // Find KMeans seeds precisely
        std::vector<tableint> seeds;
        for (size_t p = 0; p < P; ++p) {
            auto up_q_res = up_tier_index->searchKnn(kmeans.centroids.data() + p * dim, 1);
            if (!up_q_res.empty()) {
                labeltype ep_label = up_q_res.top().second;
                auto it = up_tier_index->label_lookup_.find(ep_label);
                if (it != up_tier_index->label_lookup_.end()) seeds.push_back(it->second);
                else seeds.push_back(0); 
            } else {
                seeds.push_back(0); 
            }
        }
        
        // Calculate degree potentials
        std::vector<int> degrees(L1_SIZE, 0);
        int max_deg = 0;
        for (size_t u = 0; u < L1_SIZE; u++) {
            linklistsizeint* ll = up_tier_index->get_linklist0((tableint)u);
            degrees[u] = *((unsigned short int*)ll);
            if (degrees[u] > max_deg) max_deg = degrees[u];
        }

        std::vector<size_t> shard_current_weight(P, 0);
        
        // (A* f_value, 累计距离 g_value, 节点id, 分配的块id)
        using QueEle = std::pair<float, std::pair<float, std::pair<int, int>>>;
        std::priority_queue<QueEle, std::vector<QueEle>, std::greater<QueEle>> pq;
        
        for (size_t p = 0; p < P; ++p) {
            pq.push({0.0f, {0.0f, {seeds[p], p}}});
        }
        
        float expected_weight = (float)total_weight / P;
        size_t assigned_count = 0;

        while(!pq.empty()) {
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
            int count = *((unsigned short int*)ll);
            tableint* neighbors = (tableint*)(ll + 1);
            
            const void* u_data = up_tier_index->getDataByInternalId(u);
            
            for(int i = 0; i < count; i++) {
                tableint v = neighbors[i];
                if (internal_assigned[v] == -1) {
                    const void* v_data = up_tier_index->getDataByInternalId(v);
                    float edge_dist = up_tier_index->fstdistfunc_(u_data, v_data, up_tier_index->dist_func_param_);
                    
                    // Degree potential: High-degree nodes have lower cost, sucking the boundary towards them.
                    // This forces the boundaries to cut through *low degree* segments (bottlenecks)
                    float degree_factor = 1.0f - 0.2f * ((float)degrees[v] / max_deg);
                    
                    float new_g_dist = g_dist + edge_dist * degree_factor;
                    
                    float h_dist = space->get_dist_func()(
                        v_data,
                        kmeans.centroids.data() + p * dim,
                        space->get_dist_func_param()
                    );
                    
                    float load_ratio = (float)shard_current_weight[p] / expected_weight;
                    float load_penalty = 1.0f + 12.0f * (load_ratio * load_ratio); 
                    
                    // The tension between Spatial Convexity (h_dist) and Graph Connectivity (degree_factor)
                    float f_value = (new_g_dist + 1.15f * h_dist) * load_penalty;
                    
                    pq.push({f_value, {new_g_dist, {v, p}}});
                }
            }
        }
        
        if (assigned_count < L1_SIZE) {
            for (size_t u = 0; u < L1_SIZE; u++) {
                if (internal_assigned[u] == -1) {
                    const float* u_data = train_data.data.data() + up_tier_index->getExternalLabel(u) * dim;
                    int best_p = -1;
                    float min_d = 1e30;
                    for(int p=0; p<P; p++){
                        if (shard_current_weight[p] < cap_per_shard * 1.5) {
                            float d = space->get_dist_func()(u_data, kmeans.centroids.data() + p * dim, space->get_dist_func_param());
                            if(d < min_d) { min_d = d; best_p = p; }
                        }
                    }
                    if (best_p == -1) best_p = 0;
                    internal_assigned[u] = best_p;
                    shard_current_weight[best_p] += internal_weights[u];
                }
            }
        }
        
        for(size_t i = 0; i < L1_SIZE; i++) {
            point_to_shard[up_tier_index->getExternalLabel(i)] = internal_assigned[i];
        }

    } else if (PARTITION_METHOD == 1 || PARTITION_METHOD == 2) {
        cout << "==== 启用图原生社区发现 (KMeans 中心 -> 受限 Dijkstra 拓扑染色) ====" << endl;
        
        size_t L1_SIZE = up_tier_index->cur_element_count;
        std::vector<int> internal_assigned(L1_SIZE, -1);
        
        // 1. 找出P个KMeans质心在图中最近的真实节点作为种子
        std::vector<tableint> seeds;
        for (size_t p = 0; p < P; ++p) {
            auto up_q_res = up_tier_index->searchKnn(kmeans.centroids.data() + p * dim, 1);
            if (!up_q_res.empty()) {
                labeltype ep_label = up_q_res.top().second;
                auto it = up_tier_index->label_lookup_.find(ep_label);
                if (it != up_tier_index->label_lookup_.end()) {
                    seeds.push_back(it->second);
                } else {
                    seeds.push_back(0); // fallback
                }
            } else {
                seeds.push_back(0); // fallback
            }
        }
        
        // 2. 转换权重为 internal ID 对应
        std::vector<size_t> internal_weights(L1_SIZE, 0);
        for(size_t i=0; i<L1_SIZE; i++) {
            internal_weights[i] = l1_weights_map[up_tier_index->getExternalLabel(i)];
        }
        
        size_t total_weight = 0;
        for(size_t w : internal_weights) total_weight += w;
        size_t cap_per_shard = total_weight / P * 1.1; // 10% 容忍度
        
        std::vector<size_t> shard_current_weight(P, 0);
        
        // 优先队列: (A* f_value, 累计距离 g_value, 节点id, 分配的块id)
        using QueEle = std::pair<float, std::pair<float, std::pair<int, int>>>;
        std::priority_queue<QueEle, std::vector<QueEle>, std::greater<QueEle>> pq;
        
        for (size_t p = 0; p < P; ++p) {
            tableint s = seeds[p];
            pq.push({0.0f, {0.0f, {s, p}}});
        }
        
        size_t assigned_count = 0;
        while(!pq.empty()) {
            auto top = pq.top(); pq.pop();
            float g_dist = top.second.first;
            int u = top.second.second.first;
            int p = top.second.second.second;
            
            if (internal_assigned[u] != -1) continue; 
            if (shard_current_weight[p] + internal_weights[u] > cap_per_shard) {
                // 如果当前扩展满了，这个分片将不再扩展此节点，其他分片可以接管这个节点
                continue;
            }
            
            internal_assigned[u] = p;
            shard_current_weight[p] += internal_weights[u];
            assigned_count++;
            
            // 顺着短边向邻居拓扑扩散
            linklistsizeint* ll = up_tier_index->get_linklist0((tableint)u);
            int count = *((unsigned short int*)ll);
            tableint* neighbors = (tableint*)(ll + 1);
            
            const void* u_data = up_tier_index->getDataByInternalId(u);
            for(int i = 0; i < count; i++) {
                tableint v = neighbors[i];
                if (internal_assigned[v] == -1) {
                    const void* v_data = up_tier_index->getDataByInternalId(v);
                    float edge_dist = up_tier_index->fstdistfunc_(u_data, v_data, up_tier_index->dist_func_param_);
                    float new_g_dist = g_dist + edge_dist;
                    float f_value = new_g_dist;
                    
                    if (PARTITION_METHOD == 2) {
                        float h_dist = space->get_dist_func()(
                            v_data,
                            kmeans.centroids.data() + p * dim,
                            space->get_dist_func_param()
                        );
                        // 深入思考后的结论：
                        // 1. 为什么不能等到 50% 之后才施加惩罚？
                        // 答：如果不从零开始施加连续惩罚，生长快的区域会以滚雪球的速度无惩罚地吞噬空间，导致包围并且“饿死”周边的慢速分片（这就是为什么产生了数百个节点的极小分片）。
                        // 2. 连续二次惩罚 (Quadratic Penalty) 带来的“波前同步”效应：
                        // 它为所有 31 个分片在多源 Dijkstra 生成了强制性的“生长速度同步”（Volume-Synchronized Wavefront Expansion）。
                        float load_ratio = (float)shard_current_weight[p] / ((float)total_weight / P);
                        float load_penalty = 1.0f + 12.0f * (load_ratio * load_ratio);
                        f_value = (new_g_dist + 1.2f * h_dist) * load_penalty;
                    }
                    pq.push({f_value, {new_g_dist, {v, p}}});
                }
            }
        }
        
        // 3. 处理可能因为容量上限被遗漏的边缘点
        if (assigned_count < L1_SIZE) {
            cout << "  - 注意: 有 " << (L1_SIZE - assigned_count) << " 个节点因容量超限或不连通未被拓扑波及，强行指派给附近的未满分片..." << endl;
            for (size_t u = 0; u < L1_SIZE; u++) {
                if (internal_assigned[u] == -1) {
                    const float* u_data = train_data.data.data() + up_tier_index->getExternalLabel(u) * dim;
                    
                    int best_p = -1;
                    float min_d = 1e30;
                    for(int p=0; p<P; p++){
                        if (shard_current_weight[p] < cap_per_shard * 1.5) { // 强行塞入
                            float d = kmeans.dist_sq(u_data, kmeans.centroids.data() + p * dim);
                            if(d < min_d) {
                                min_d = d;
                                best_p = p;
                            }
                        }
                    }
                    if (best_p == -1) {
                        for(int p=0; p<P; p++){
                            if (shard_current_weight[p] < cap_per_shard * 5) {
                                best_p = p; break;
                            }
                        }
                        if(best_p == -1) best_p = 0; 
                    }
                    
                    internal_assigned[u] = best_p;
                    shard_current_weight[best_p] += internal_weights[u];
                }
            }
        }
        
        for(size_t i = 0; i < L1_SIZE; i++) {
            point_to_shard[up_tier_index->getExternalLabel(i)] = internal_assigned[i];
        }

    } else if (PARTITION_METHOD == 3) {
        cout << "==== 启用图原生社区发现 (均衡 KMeans 初始分配 + 最小割拓扑边界退火) ====" << endl;
        
        auto initial_assignments = kmeans.predict_balanced(train_data.data.data(), up_tier_indices, up_tier_weights);
        
        size_t L1_SIZE = up_tier_index->cur_element_count;
        std::vector<int> internal_assigned(L1_SIZE, -1);
        std::unordered_map<labeltype, int> ext_to_initial_p;
        for (size_t i = 0; i < up_tier_indices.size(); ++i) {
            ext_to_initial_p[up_tier_indices[i]] = initial_assignments[i];
        }
        std::vector<size_t> internal_weights(L1_SIZE, 0);
        for(size_t u=0; u<L1_SIZE; u++) {
            labeltype ext_label = up_tier_index->getExternalLabel(u);
            internal_assigned[u] = ext_to_initial_p[ext_label];
            internal_weights[u] = l1_weights_map[ext_label];
        }
        
        size_t total_weight = 0;
        for(size_t w : internal_weights) total_weight += w;
        size_t cap_per_shard = total_weight / P * 1.05; // 5% capacity tolerance
        
        std::vector<size_t> shard_current_weight(P, 0);
        for(size_t u=0; u<L1_SIZE; u++) {
            shard_current_weight[internal_assigned[u]] += internal_weights[u];
        }

        int max_refine_iters = 10;
        int total_changes = 0;
        
        for (int iter = 0; iter < max_refine_iters; iter++) {
            int changes = 0;
            for (size_t u = 0; u < L1_SIZE; u++) {
                int curr_p = internal_assigned[u];
                
                linklistsizeint* ll = up_tier_index->get_linklist0((tableint)u);
                int count = *((unsigned short int*)ll);
                tableint* neighbors = (tableint*)(ll + 1);
                
                std::vector<int> neighbor_p_counts(P, 0);
                for(int i = 0; i < count; i++) {
                    tableint v = neighbors[i];
                    neighbor_p_counts[internal_assigned[v]]++; 
                }

                const void* u_data = up_tier_index->getDataByInternalId(u);

                int best_p = curr_p;
                float best_score = std::numeric_limits<float>::max();
                
                for (int p = 0; p < P; ++p) {
                    float dist_p = space->get_dist_func()(
                        u_data,
                        kmeans.centroids.data() + p * dim,
                        space->get_dist_func_param()
                    );
                    
                    int non_neighbor_count = count - neighbor_p_counts[p];
                    
                    float load_ratio = (float)shard_current_weight[p] / ((float)total_weight / P);
                    float load_penalty = 1.0f;
                    if (p != curr_p) {
                        if (shard_current_weight[p] + internal_weights[u] > cap_per_shard) {
                            continue; 
                        }
                        load_penalty = 1.0f + 2.0f * (load_ratio * load_ratio);
                    }

                    float alpha = 0.05f; 
                    float score = (dist_p + alpha * non_neighbor_count) * load_penalty;
                    
                    if (score < best_score) {
                        best_score = score;
                        best_p = p;
                    }
                }
                
                if (best_p != curr_p) {
                    internal_assigned[u] = best_p;
                    shard_current_weight[curr_p] -= internal_weights[u];
                    shard_current_weight[best_p] += internal_weights[u];
                    changes++;
                    total_changes++;
                }
            }
            if (changes == 0) break;
        }
        cout << "  - 拓扑平滑优化迭代完成，共移动节点 " << total_changes << " 次。" << endl;

        for(size_t u = 0; u < L1_SIZE; u++) {
            point_to_shard[up_tier_index->getExternalLabel(u)] = internal_assigned[u];
        }

    } else if (PARTITION_METHOD == 4) {
        cout << "==== 启用图原生社区发现 (Method 4: 纯图原生 Hub 种子选举 + 阻尼波前扩散) ====" << endl;
        
        size_t L1_SIZE = up_tier_index->cur_element_count;
        std::vector<int> internal_assigned(L1_SIZE, -1);
        
        // 1. 无 KMeans 图原生种子选举 (PageRank / Degree / Centrality)
        // 在 HNSW L1 中，度数和距离分布本身就编码了空间密度。
        // 我们选取度数最高且彼此在图中尽可能相远的 P 个节点作为 Hub 种子。
        std::vector<tableint> seeds;
        std::vector<int> degrees(L1_SIZE, 0);
        for(size_t u = 0; u < L1_SIZE; u++) {
            linklistsizeint* ll = up_tier_index->get_linklist0((tableint)u);
            degrees[u] = *((unsigned short int*)ll);
        }
        
        // 找第一个种子：全局度数最大的节点
        tableint first_seed = std::distance(degrees.begin(), std::max_element(degrees.begin(), degrees.end()));
        seeds.push_back(first_seed);
        
        // 找剩余 P-1 个种子：Farthest First Traversal (图上跳数距离最大化)
        std::vector<float> min_g_dist_to_seeds(L1_SIZE, std::numeric_limits<float>::max());
        
        for (size_t p = 1; p < P; ++p) {
            // 用简单的 BFS 更新最新加入种子的最短路径
            tableint last_seed = seeds.back();
            std::queue<std::pair<tableint, float>> q;
            std::vector<bool> visited(L1_SIZE, false);
            
            q.push({last_seed, 0.0f});
            visited[last_seed] = true;
            min_g_dist_to_seeds[last_seed] = 0.0f;
            
            while (!q.empty()) {
                auto curr = q.front(); q.pop();
                tableint u = curr.first;
                float d = curr.second;
                
                linklistsizeint* ll = up_tier_index->get_linklist0(u);
                int count = *((unsigned short int*)ll);
                tableint* neighbors = (tableint*)(ll + 1);
                const void* u_data = up_tier_index->getDataByInternalId(u);
                
                for(int i = 0; i < count; i++) {
                    tableint v = neighbors[i];
                    if (!visited[v]) {
                        visited[v] = true;
                        const void* v_data = up_tier_index->getDataByInternalId(v);
                        float edge_dist = up_tier_index->fstdistfunc_(u_data, v_data, up_tier_index->dist_func_param_);
                        float new_d = d + edge_dist;
                        if (new_d < min_g_dist_to_seeds[v]) {
                            min_g_dist_to_seeds[v] = new_d;
                        }
                        q.push({v, new_d});
                    }
                }
            }
            
            // 选出距离现有种子集合最远，同时适当考虑度数影响的节点作为新种子
            float max_score = -1.0f;
            tableint best_next = 0;
            for(size_t u = 0; u < L1_SIZE; u++) {
                // 排除孤岛点 (min_g_dist == max)
                if (min_g_dist_to_seeds[u] < std::numeric_limits<float>::max() / 2) {
                    float score = min_g_dist_to_seeds[u] * std::log(1.0f + degrees[u]);
                    if (score > max_score && std::find(seeds.begin(), seeds.end(), u) == seeds.end()) {
                        max_score = score;
                        best_next = u;
                    }
                }
            }
            seeds.push_back(best_next);
        }
        
        // 2. 将权重转换到 internal 维度并设置容量天花板
        std::vector<size_t> internal_weights(L1_SIZE, 0);
        for(size_t i=0; i<L1_SIZE; i++) {
            internal_weights[i] = l1_weights_map[up_tier_index->getExternalLabel(i)];
        }
        
        size_t total_weight = 0;
        for(size_t w : internal_weights) total_weight += w;
        size_t cap_per_shard = total_weight / P * 1.1; 
        std::vector<size_t> shard_current_weight(P, 0);
        
        // 3. 基于边距和动态阻尼的全局多源图扩散 (Multi-source Dijkstra with Volume Damping)
        using QueEle = std::pair<float, std::pair<float, std::pair<int, int>>>;
        std::priority_queue<QueEle, std::vector<QueEle>, std::greater<QueEle>> pq;
        
        for (size_t p = 0; p < P; ++p) {
            pq.push({0.0f, {0.0f, {seeds[p], p}}});
        }
        
        size_t assigned_count = 0;
        while(!pq.empty()) {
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
            int count = *((unsigned short int*)ll);
            tableint* neighbors = (tableint*)(ll + 1);
            const void* u_data = up_tier_index->getDataByInternalId(u);
            
            for(int i = 0; i < count; i++) {
                tableint v = neighbors[i];
                if (internal_assigned[v] == -1) {
                    const void* v_data = up_tier_index->getDataByInternalId(v);
                    float edge_dist = up_tier_index->fstdistfunc_(u_data, v_data, up_tier_index->dist_func_param_);
                    
                    float new_g_dist = g_dist + edge_dist;
                    
                    // 完全摒弃空间位置(不再有KMeans中心坐标)，只依赖图的物理边延展
                    float load_ratio = (float)shard_current_weight[p] / ((float)total_weight / P);
                    float load_penalty = 1.0f + 12.0f * (load_ratio * load_ratio);
                    
                    float f_value = new_g_dist * load_penalty;
                    
                    pq.push({f_value, {new_g_dist, {v, p}}});
                }
            }
        }
        
        // 4. 清理死胡同断层点
        if (assigned_count < L1_SIZE) {
            cout << "  - 注意: 有 " << (L1_SIZE - assigned_count) << " 个图上孤岛节点被遗漏，正在强行分配..." << endl;
            for (size_t u = 0; u < L1_SIZE; u++) {
                if (internal_assigned[u] == -1) {
                    int best_p = -1;
                    float min_d = 1e30;
                    const float* u_data = train_data.data.data() + up_tier_index->getExternalLabel(u) * dim;
                    
                    for(int p=0; p<P; p++){
                        if (shard_current_weight[p] < cap_per_shard * 1.5) { 
                            const float* c_data = train_data.data.data() + up_tier_index->getExternalLabel(seeds[p]) * dim;
                            float d = space->get_dist_func()(u_data, c_data, space->get_dist_func_param());
                            if(d < min_d) { min_d = d; best_p = p; }
                        }
                    }
                    if(best_p == -1) best_p = 0; 
                    internal_assigned[u] = best_p;
                    shard_current_weight[best_p] += internal_weights[u];
                }
            }
        }
        
        for(size_t i = 0; i < L1_SIZE; i++) {
            point_to_shard[up_tier_index->getExternalLabel(i)] = internal_assigned[i];
        }

    } else if (USE_BALANCED_KMEANS) {
        cout << "使用平衡 KMeans 将 L1 节点及挂载的 L0 划分到聚类..." << endl;
        auto assignments = kmeans.predict_balanced(train_data.data.data(), up_tier_indices, up_tier_weights);
        for (size_t i = 0; i < up_tier_indices.size(); ++i) {
            point_to_shard[up_tier_indices[i]] = assignments[i];
        }
    } else {
        cout << "使用标准 KMeans 将 L1 节点划分到聚类..." << endl;
        #pragma omp parallel for
        for (size_t i = 0; i < up_tier_indices.size(); ++i) {
            size_t point_id = up_tier_indices[i];
            size_t shard_id = kmeans.predict(train_data.data.data() + point_id * dim);
            point_to_shard[point_id] = shard_id;
        }
    }

    // 2. 把L1的shard继承给对应的L0 (支持软冗余分配)
    // 注意: PARTITION_METHOD==20时L0已直接分配shard，跳过此步
    std::vector<size_t> shard_counts(P, 0);


    std::vector<int> l1_point_to_shard = point_to_shard; // Save canonical L1 shard assignments

    std::vector<bool> is_up_tier_flag(N, false);
    for(size_t pid : up_tier_indices) is_up_tier_flag[pid] = true;

    // Unified L0 Allocation
    #pragma omp parallel for
    for (size_t i = 0; i < N; ++i) {
        std::vector<int> target_shards;

        
        if (ALLOCATION_METHOD == 0) {
            // 方法0：纯单分配，只挂载到最近的 1 个 L1 所在的独立分片
            bool found = false;
            for (size_t j = 0; j < point_to_l1s[i].size(); ++j) {
                int p = l1_point_to_shard[point_to_l1s[i][j]];
                if (p != -1) {
                    target_shards.push_back(p);
                    found = true;
                    break;
                }
            }
            if (!found) target_shards.push_back(i % P); // extreme fallback
        } else if (ALLOCATION_METHOD == 1) {
            // 方法1：最高票平局冗余 (Tie-Breaker Majority Voting) - 保留了绝大多数单分配，只在边界处打平时产生冗余

            std::map<int, int> shard_votes;
            for (size_t j = 0; j < point_to_l1s[i].size(); ++j) {
                int ep_l1 = point_to_l1s[i][j];
                int p = l1_point_to_shard[ep_l1];
                if (p != -1) shard_votes[p]++;
            }

            
            int max_vote = 0;
            for (const auto& kv : shard_votes) {
                if (kv.second > max_vote) max_vote = kv.second;
            }

            if (max_vote >= 2) {
                for (const auto& kv : shard_votes) {
                    if (kv.second == max_vote) {
                        target_shards.push_back(kv.first);
                    }
                }
            }
        } else if (ALLOCATION_METHOD == 2) {
            // 方法2：最高票多分配 (Max-Vote Multi-Assign)
            // 找出最高票数，若max_vote>=2则分配到所有并列最高票分片
            // 若max_vote==1（所有分片均只1票），则只分配到搜索结果中距离最近的L1所在分片

            std::map<int, int> shard_votes;
            for (size_t j = 0; j < point_to_l1s[i].size(); ++j) {
                int ep_l1 = point_to_l1s[i][j];
                int p = l1_point_to_shard[ep_l1];
                if (p != -1) shard_votes[p]++;
            }

            int max_vote = 0;
            for (const auto& kv : shard_votes) {
                if (kv.second > max_vote) max_vote = kv.second;
            }
            if (max_vote >= 2) {
                // 分配到所有并列最高票的分片
                for (const auto& kv : shard_votes) {
                    if (kv.second == max_vote) {
                        target_shards.push_back(kv.first);
                    }
                }
            }
            // max_vote==1时target_shards保持为空，由兜底策略分配到最近分片
        } else if (ALLOCATION_METHOD == 3) {
            // 方法3：激尔多分配 (Brute-force Overlap) - 只要前 K_OVERLAP 个 L1 涉及到的所有独特分片，统统挂载过去。这是召回率最高的配置。
            std::set<int> unique_shards;
            for (size_t j = 0; j < point_to_l1s[i].size(); ++j) {
                int p = l1_point_to_shard[point_to_l1s[i][j]];
                if (p != -1) unique_shards.insert(p);
            }
            for (int p : unique_shards) {
                target_shards.push_back(p);
            }
        } else if (ALLOCATION_METHOD == 4) {
            // 方法4：阈值多分配-旧逻辑 (Threshold Voting, All->=2)
            // 所有得票数>=2的分片全部分配（不限于最高票），若全部1票则兜底到最近分片

            std::map<int, int> shard_votes;
            for (size_t j = 0; j < point_to_l1s[i].size(); ++j) {
                int ep_l1 = point_to_l1s[i][j];
                int p = l1_point_to_shard[ep_l1];
                if (p != -1) shard_votes[p]++;
            }

            for (const auto& kv : shard_votes) {
                if (kv.second >= 2) {
                    target_shards.push_back(kv.first);
                }
            }
            // 若全部1票，target_shards为空，由兜底策略分配到最近分片
        }

        // 兜底策略：如果因为某些原因分配失败了，或者最高票数不足 2，强制分配到第一名
        if (target_shards.empty()) {
             bool found = false;
             for (size_t j = 0; j < point_to_l1s[i].size(); ++j) {
                 int p = l1_point_to_shard[point_to_l1s[i][j]];
                 if (p != -1) {
                     target_shards.push_back(p);
                     found = true;
                     break;
                 }
             }
             if (!found) target_shards.push_back(i % P); // extreme fallback
        }
        

        point_to_shard[i] = target_shards[0]; // primary
        point_to_shards[i] = target_shards; // all redundancies
        
        // 【关键修复】如果是 L1 骨干点，强制保证它必须属于其原本被划分的分片！
        // 因为 L1 节点用于路由，如果不属于自己原定的 shard，会导致该 shard 缺失入口点！
        if (is_up_tier_flag[i]) {
            int original_shard = l1_point_to_shard[i];
            if (std::find(point_to_shards[i].begin(), point_to_shards[i].end(), original_shard) == point_to_shards[i].end()) {
                point_to_shards[i].push_back(original_shard);
            }
            point_to_shard[i] = original_shard; // primary 必须也恢复过来
        }

        
        if (PARTITION_METHOD == 22 || PARTITION_METHOD == 24 || PARTITION_METHOD == 25) {
            auto it = extra22_map.find(i);
            if (it != extra22_map.end()) {
                int eshard = it->second;
                if (std::find(point_to_shards[i].begin(), point_to_shards[i].end(), eshard) == point_to_shards[i].end()) {
                    point_to_shards[i].push_back(eshard);
                }
            }
        }
    }

    // 预统计每个分配的 shard 数据大小
    size_t total_assigned = 0;
    for (size_t i = 0; i < N; ++i) {
        for (int p : point_to_shards[i]) {
            shard_counts[p]++;
        }
        total_assigned += point_to_shards[i].size();
    }
    {
        double inflation = (double)total_assigned / N;
        cout << "[索引膨胀率] 总分配数: " << total_assigned
             << " / 原始数据量: " << N
             << " => 膨胀率: " << inflation << "x"
             << " (" << (100.0 * (inflation - 1.0)) << "% overhead)"
             << endl;
        cout << "[分配策略说明] L1用KMeans划分分片，L0通过搜索"
             << K_OVERLAP << "个最近L1邻居进行投票:" << endl;
        if (ALLOCATION_METHOD == 2) {
            cout << "  ALLOCATION_METHOD=2: 找出最高票数，若max_vote>=2则分配到所有并列最高票分片；"
                 << "若最高票数只有1票则只分配到最近的那个分片" << endl;
        } else if (ALLOCATION_METHOD == 4) {
            cout << "  ALLOCATION_METHOD=4: 所有得票>=2的分片全部分配（不限最高票）；"
                 << "若全部1票则分配到最近的那个分片" << endl;
        }
    }

    // 3. 构建 down_tier: 将数据划分到各个独立分片中进行本地 HNSW 构建
    cout << "构建 down_tier 各分片..." << endl;
auto l0_build_start = std::chrono::high_resolution_clock::now();
    std::vector<HierarchicalNSW<float>*> shards(P, nullptr);
    for (size_t p = 0; p < P; ++p) {
        cout << "Shard " << p << " size: " << shard_counts[p] << endl;
        if(shard_counts[p] > 0) {
            shards[p] = new HierarchicalNSW<float>(space, shard_counts[p], M_GLOBAL, EF_CONSTRUCTION);
        }
    }

    std::vector<tableint> per_shard_inserted_count(P, 0);
    if (NAIVE_HNSW_BUILD) {
        cout << "【新模式】原生构建完整HNSW（同KMeans Baseline）：无视骨干优先级，直接灌入数据..." << endl;
        #pragma omp parallel for
        for (size_t i = 0; i < N; ++i) {
            for (int target_shard : point_to_shards[i]) {
                if (target_shard >= 0 && target_shard < P && shards[target_shard] != nullptr) {
                    shards[target_shard]->addPoint(train_data.data.data() + i * dim, i);
                }
            }
        }
    } else if (USE_L2_KMEANS) {
        int target_l0_build_level = BUILD_L0_HIERARCHICAL ? -1 : 0;
        cout << "[阶段 3] 优先将子集一 (小长老) 骨干注入各自的 L0 分片保证骨干连通性..." << endl;
        #pragma omp parallel for
        for (size_t i = 0; i < SUBSET_SIZE; ++i) {
            size_t point_id = up_tier_indices[i];
            for (int target_shard : point_to_shards[point_id]) {
                if (target_shard >= 0 && target_shard < P && shards[target_shard] != nullptr) {
                    shards[target_shard]->addPoint(train_data.data.data() + point_id * dim, point_id, target_l0_build_level);
                }
            }
        }
        
        cout << "然后注入剩余所有数据全集完成 L0 层的构建..." << endl;
        // 标记所有骨干点，避免后面重复插入
        std::vector<bool> is_up_tier(N, false);
        for(size_t pid : up_tier_indices) is_up_tier[pid] = true;
        
        #pragma omp parallel for
        for (size_t i = 0; i < N; ++i) {
            if (!is_up_tier[i]) {
                for (int target_shard : point_to_shards[i]) {
                    if (target_shard >= 0 && target_shard < P && shards[target_shard] != nullptr) {
                        shards[target_shard]->addPoint(train_data.data.data() + i * dim, i, target_l0_build_level);
                    }
                }
            }
        }    } else {
        std::vector<bool> is_up_tier(N, false);
        for(size_t pid : up_tier_indices) is_up_tier[pid] = true;
        
        int target_l0_build_level = BUILD_L0_HIERARCHICAL ? -1 : 0;
        
        cout << "优先将子集一 (L1/小长老) 骨干注入各自的 L0 分片保证骨干作为入口点..." << endl;
        #pragma omp parallel for
        for (size_t i = 0; i < SUBSET_SIZE; ++i) {
            size_t point_id = up_tier_indices[i];
            for (int target_shard : point_to_shards[point_id]) {
                if (target_shard >= 0 && target_shard < P && shards[target_shard] != nullptr) {
                    shards[target_shard]->addPoint(train_data.data.data() + point_id * dim, point_id, target_l0_build_level);
                }
            }
        }
        
        cout << "然后基于预先寻找的 L1 入口点注入剩余的所有 L0 数据..." << endl;
        #pragma omp parallel for
        for (size_t i = 0; i < N; ++i) {
            if (!is_up_tier[i]) {
                for (int target_shard : point_to_shards[i]) {
                    if (target_shard >= 0 && target_shard < P && shards[target_shard] != nullptr) {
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
    for (size_t q = 0; q < num_queries_eval; ++q) {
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

        if (USE_SHARD_PRUNING && PARTITION_METHOD == 20) {
            // Shard剪枝：用KMeans质心距离确定访问哪些shard，再从up_tier结果里找对应入口点
            // Step1: 找query最近的SHARD_PRUNING_K个质心
            std::vector<std::pair<float,int>> centroid_dists;
            centroid_dists.reserve(P);
            for (int c = 0; c < (int)P; c++) {
                float d = kmeans.dist_sq(query, kmeans.centroids.data() + c * dim);
                centroid_dists.push_back({d, c});
            }
            std::sort(centroid_dists.begin(), centroid_dists.end());
            std::unordered_set<int> allowed_shards;
            for (size_t ci = 0; ci < std::min(SHARD_PRUNING_K, P); ci++)
                allowed_shards.insert(centroid_dists[ci].second);
            // Step2: 从up_tier候选里只保留allowed_shards里的入口点
            for (const auto& cand : candidates) {
                for (int shard : point_to_shards[cand.second]) {
                    if (allowed_shards.count(shard) == 0) continue;
                    if (!USE_MULTIPLE_ENTRY_POINTS) {
                        if (shard_to_eps.find(shard) == shard_to_eps.end())
                            shard_to_eps[shard].push_back(cand.second);
                    } else {
                        shard_to_eps[shard].push_back(cand.second);
                    }
                }
            }
            // Step3: 对于allowed_shards里没有up_tier入口点的shard，用质心最近的L1节点作入口
            for (int c : allowed_shards) {
                if (shard_to_eps.find(c) == shard_to_eps.end() && shards[c] != nullptr) {
                    // 找这个shard里距离query最近的L1节点（通过up_tier全量候选找）
                    bool found = false;
                    for (const auto& cand : candidates) {
                        for (int shard : point_to_shards[cand.second]) {
                            if (shard == c) {
                                shard_to_eps[c].push_back(cand.second);
                                found = true;
                                break;
                            }
                        }
                        if (found) break;
                    }
                    // 如果up_tier里也没有，用shard内任意一个L1骨干
                    if (shard_to_eps.find(c) == shard_to_eps.end()) {
                        for (size_t u = 0; u < up_tier_index->cur_element_count; u++) {
                            labeltype lbl = up_tier_index->getExternalLabel(u);
                            if (point_to_shard[lbl] == c) {
                                shard_to_eps[c].push_back(lbl);
                                break;
                            }
                        }
                    }
                }
            }
        } else {
            for (const auto& cand : candidates) {
                for (int shard : point_to_shards[cand.second]) {
                    if (!USE_MULTIPLE_ENTRY_POINTS) {
                        if (shard_to_eps.find(shard) == shard_to_eps.end()) {
                            shard_to_eps[shard].push_back(cand.second); // 只保留最近的
                        }
                    } else {
                        shard_to_eps[shard].push_back(cand.second); // 保留全部
                    }
                }
            }
        }
        
        total_visited_shards += shard_to_eps.size();

        // 第二步：在对应的 L0 partition 分区上执行真正的搜索，并以 L1 传递的具体点作 entry_point
        std::priority_queue<std::pair<float, labeltype>> final_results;
        std::unordered_set<labeltype> seen_labels;
        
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
                        if (seen_labels.insert(global_label).second) {
                            final_results.push(std::make_pair(item.first, global_label));
                            if (final_results.size() > k_nearest) {
                                final_results.pop(); // 保持只有 top K
                            }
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
    double qps = num_queries_eval / std::chrono::duration<double>(end_time - start_time).count();
    double recall = (double)hits / (num_queries_eval * k_nearest);

    cout << "=== 测试结果 ===" << endl;
    cout << "QPS: " << qps << endl;
    cout << "Recall@" << k_nearest << ": " << recall << endl;
    cout << "Avg Visited Shards per Query: " << (double)total_visited_shards / num_queries_eval << " (out of " << P << ")" << endl;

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

    // 清理内存
    
    auto evaluate_graph_degree = [](hnswlib::HierarchicalNSW<float>* index, const char* name) {
        size_t total_edges = 0;
        size_t valid_nodes = 0;
        size_t max_elements = index->cur_element_count;
        for (size_t i = 0; i < max_elements; ++i) {
            unsigned char *ll_cur = ((unsigned char*)index->get_linklist0(i)) + 2;
            if (!(*ll_cur & 1)) { // not deleted
                int count = *((hnswlib::linklistsizeint*)index->get_linklist0(i));
                total_edges += count;
                valid_nodes++;
            }
        }
        if (valid_nodes > 0) {
            std::cout << name << " 真实 L0 平均度数: " << (double)total_edges / valid_nodes << " (Nodes: " << valid_nodes << ")" << std::endl;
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
            
    delete up_tier_index;
    for (auto shard : shards) {
        if (shard) delete shard;
    }

    return 0;
}
