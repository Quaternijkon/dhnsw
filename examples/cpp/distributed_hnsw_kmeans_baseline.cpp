#include "../../hnswlib/hnswlib.h"
#include "hdf5_dataset_utils.h"
#include <iostream>
#include <vector>
#include <numeric>
#include <random>
#include <algorithm>
#include <chrono>
#include <set>
#include <unordered_set>
#include <queue>
#include <unordered_map>
#include <cstdlib>
#include <omp.h>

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

    std::vector<int> predict_balanced_all(const float* data, size_t N) {
        std::vector<int> assignments(N, -1);
        std::vector<std::pair<float, std::pair<size_t, size_t>>> dists;

        for (size_t i = 0; i < N; i++) {
            for (size_t c = 0; c < k; c++) {
                float d = dist_sq(data + i * dim, centroids.data() + c * dim);
                dists.push_back({d, {i, c}});
            }
        }
        std::sort(dists.begin(), dists.end());

        // 引入 1.05 的松弛因子，避免最后阶段被分配到极其离谱的分片导致图断裂
        size_t target_weight_per_cluster = (N / k + 1) * 1.05; 
        std::vector<size_t> cluster_weight(k, 0);

        for (auto& item : dists) {
            size_t i = item.second.first;
            size_t c = item.second.second;
            if (assignments[i] == -1) {
                if (cluster_weight[c] < target_weight_per_cluster) {
                    assignments[i] = c;
                    cluster_weight[c] += 1;
                }
            }
        }

        // 兜底策略：强制塞给目前最空闲的分片
        for (size_t i = 0; i < N; i++) {
            if (assignments[i] == -1) {
                size_t best_c = 0;
                size_t min_w = cluster_weight[0];
                for(size_t c=1; c<k; c++) {
                    if (cluster_weight[c] < min_w) { min_w = cluster_weight[c]; best_c = c; }
                }
                assignments[i] = best_c;
                cluster_weight[best_c] += 1;
            }
        }
        return assignments;
    }
};

int main() {
    omp_set_num_threads(16);
    size_t P = 31;
    size_t M_GLOBAL = 32;
    size_t EF_CONSTRUCTION = 100;
    size_t EF_SEARCH_UP = 100;
    size_t EF_SEARCH_DOWN = 40;

    string hdf5_path = "/home/taig/dry/dHNSW/hnswlib/datasets/glove-200-angular.hdf5";

    bool USE_ANGULAR_DISTANCE = true;
    bool DYNAMIC_EF_SEARCH = true;
    size_t DYNAMIC_EF_BASE = 20;
    size_t DYNAMIC_EF_FACTOR = 4;
    size_t k_nearest = 10;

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
    cout << "Num queries for eval: " << num_queries_eval << endl;

    SpaceInterface<float>* space;
    if (USE_ANGULAR_DISTANCE) {
        space = new InnerProductSpace(dim);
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

    auto t_start_kmeans = std::chrono::high_resolution_clock::now();
    cout << "KMeans partitioning..." << endl;
    KMeans kmeans(P, dim);
    std::vector<size_t> sample_indices(N);
    std::iota(sample_indices.begin(), sample_indices.end(), 0);
    std::mt19937 g(100);
    std::shuffle(sample_indices.begin(), sample_indices.end(), g);
    std::vector<size_t> kmeans_train(sample_indices.begin(), sample_indices.begin() + std::min(N, (size_t)10000));
    kmeans.train(train_data.data.data(), N, kmeans_train);

    bool USE_BALANCED_KMEANS = false;
    if (const char* env_bk = std::getenv("USE_BALANCED_KMEANS_OVERRIDE")) {
        USE_BALANCED_KMEANS = (std::atoi(env_bk) != 0);
    }
    cout << "Use Balanced KMeans: " << (USE_BALANCED_KMEANS ? "Yes" : "No") << endl;

    std::vector<int> balanced_assignments;
    if (USE_BALANCED_KMEANS) {
        cout << "Calculating balanced assignments for all L0 points (this may take a few seconds)..." << endl;
        balanced_assignments = kmeans.predict_balanced_all(train_data.data.data(), N);
    }

    std::vector<int> point_to_shard(N, -1);
    std::vector<std::vector<int>> point_to_shards(N);
    std::vector<size_t> shard_counts(P, 0);

    double ALPHA_ASSIGN = 1.0;
    if (const char* alpha_env = std::getenv("ALPHA_ASSIGN")) {
        ALPHA_ASSIGN = std::atof(alpha_env);
        if (ALPHA_ASSIGN < 1.0) ALPHA_ASSIGN = 1.0;
    }
    cout << "Alpha multi-assignment factor: " << ALPHA_ASSIGN << endl;

    #pragma omp parallel for
    for (size_t i = 0; i < N; ++i) {
        const float* p = train_data.data.data() + i * dim;
        std::vector<float> dists_sq(P);
        float min_dist_sq = std::numeric_limits<float>::max();
        int closest_c = 0;
        
        for (size_t c = 0; c < P; ++c) {
            float d = kmeans.dist_sq(p, kmeans.centroids.data() + c * dim);
            dists_sq[c] = d;
            if (d < min_dist_sq) {
                min_dist_sq = d;
                closest_c = (int)c;
            }
        }

        int best_c = USE_BALANCED_KMEANS ? balanced_assignments[i] : closest_c;
        point_to_shard[i] = best_c;
        
        // 彻底修复：严格以 best_c 作为唯一基底
        point_to_shards[i].push_back(best_c);
        
        // 只有明确开启多分配时，才遍历添加其它符合条件的冗余质心
        if (ALPHA_ASSIGN > 1.0) {
            float threshold_sq = (float)((double)min_dist_sq * ALPHA_ASSIGN * ALPHA_ASSIGN);
            for (size_t c = 0; c < P; ++c) {
                if ((int)c != best_c && dists_sq[c] <= threshold_sq) {
                    point_to_shards[i].push_back((int)c);
                }
            }
        }
    }

    size_t min_c = std::numeric_limits<size_t>::max(), max_c = 0;
    size_t total_replicas = 0;
    for (size_t i = 0; i < N; ++i) {
        total_replicas += point_to_shards[i].size();
        for (int s : point_to_shards[i]) shard_counts[s]++;
    }
    for(size_t p=0; p<P; p++){
        if (shard_counts[p] > max_c) max_c = shard_counts[p];
        if (shard_counts[p] < min_c) min_c = shard_counts[p];
        cout << "Shard " << p << " size: " << shard_counts[p] << endl;
    }
    cout << "Shard balance - Max: " << max_c << " Min: " << min_c << endl;
    cout << "Average replicas per point: " << (double)total_replicas / N << endl;
    cout << "Index size inflation rate: " << (double)total_replicas / N << "x  ("
         << (100.0 * ((double)total_replicas / N - 1.0)) << "% overhead)" << endl;

    size_t SUBSET_SIZE = N / M_GLOBAL;
    HierarchicalNSW<float>* up_tier_index = new HierarchicalNSW<float>(space, SUBSET_SIZE, M_GLOBAL, EF_CONSTRUCTION, 100, false);
    std::vector<HierarchicalNSW<float>*> shards(P, nullptr);

    std::vector<size_t> up_tier_indices;
    std::vector<std::vector<size_t>> shard_elements(P);

    for (size_t i = 0; i < N; ++i) {
        shard_elements[point_to_shard[i]].push_back(i);
    }

    for(size_t p=0; p<P; p++){
        std::shuffle(shard_elements[p].begin(), shard_elements[p].end(), g);
        size_t sample_size = shard_elements[p].size() / M_GLOBAL;
        for(size_t i=0; i<sample_size; i++) {
            up_tier_indices.push_back(shard_elements[p][i]);
        }
    }
    auto t_end_kmeans = std::chrono::high_resolution_clock::now();
    cout << "KMeans partitioning & data split finished in "
         << std::chrono::duration<double>(t_end_kmeans - t_start_kmeans).count() << " seconds." << endl;

    auto t_start_uptier = std::chrono::high_resolution_clock::now();
    cout << "构建 up_tier (Size: " << up_tier_indices.size() << ")..." << endl;
    #pragma omp parallel for
    for (size_t i = 0; i < up_tier_indices.size(); ++i) {
        size_t point_id = up_tier_indices[i];
        up_tier_index->addPoint(train_data.data.data() + point_id * dim, point_id);
    }
    auto t_end_uptier = std::chrono::high_resolution_clock::now();

    auto t_start_downtier = std::chrono::high_resolution_clock::now();
    cout << "构建 down_tier 各分片..." << endl;
    for (size_t p = 0; p < P; ++p) {
        if(shard_counts[p] > 0) {
            shards[p] = new HierarchicalNSW<float>(space, shard_counts[p], M_GLOBAL, EF_CONSTRUCTION);
        }
    }

    #pragma omp parallel for
    for (size_t i = 0; i < N; ++i) {
        for (int target_shard : point_to_shards[i]) {
            if (target_shard >= 0 && target_shard < (int)P && shards[target_shard] != nullptr) {
                shards[target_shard]->addPoint(train_data.data.data() + i * dim, i);
            }
        }
    }
    auto t_end_downtier = std::chrono::high_resolution_clock::now();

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

        auto up_q_res = up_tier_index->searchKnn(query, EF_SEARCH_UP);

        std::vector<std::pair<float, labeltype>> candidates;
        while (!up_q_res.empty()) {
            candidates.push_back(up_q_res.top());
            up_q_res.pop();
        }
        std::reverse(candidates.begin(), candidates.end());

        std::unordered_map<int, std::vector<labeltype>> shard_to_eps;
        for (const auto& cand : candidates) {
            int shard = point_to_shard[cand.second];
            shard_to_eps[shard].push_back(cand.second);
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
    cout << "Avg Visited Shards per Query: " << (double)total_visited_shards / num_queries_eval << endl;

    unsigned long total_up_hops = up_tier_index->metric_hops;
    unsigned long total_up_hops_l0 = up_tier_index->metric_hops_l0;
    unsigned long total_down_hops = 0;
    unsigned long total_down_hops_l0 = 0;
    unsigned long total_up_dist_comps = up_tier_index->metric_distance_computations;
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

    return 0;
}