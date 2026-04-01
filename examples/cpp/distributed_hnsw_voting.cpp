// distributed_hnsw_voting.cpp
// L1: Balanced KMeans partition
// L0: Max-vote multi-assignment (max_vote >= 2 -> all tied-max shards; else nearest shard)

#include "../../hnswlib/hnswlib.h"
#include "hdf5_dataset_utils.h"
#include <iostream>
#include <vector>
#include <numeric>
#include <random>
#include <algorithm>
#include <chrono>
#include <map>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <queue>
#include <cstdlib>
#include <omp.h>

using namespace std;
using namespace hnswlib;

// -------------------------------------------------------
// Balanced KMeans
// -------------------------------------------------------
class KMeans {
public:
    size_t k, dim;
    vector<float> centroids;

    KMeans(size_t k, size_t dim) : k(k), dim(dim) {}

    float dist_sq(const float* a, const float* b) const {
        float r = 0;
        for (size_t i = 0; i < dim; i++) { float d = a[i]-b[i]; r += d*d; }
        return r;
    }

    void train(const float* data, const vector<size_t>& indices, size_t max_iter = 10) {
        centroids.resize(k * dim);
        // KMeans++ seeding
        vector<float> min_d(indices.size(), numeric_limits<float>::max());
        size_t first = indices[rand() % indices.size()];
        copy(data + first*dim, data + (first+1)*dim, centroids.begin());
        for (size_t ci = 1; ci < k; ci++) {
            float total = 0;
            for (size_t j = 0; j < indices.size(); j++) {
                float d = dist_sq(data + indices[j]*dim, centroids.data() + (ci-1)*dim);
                if (d < min_d[j]) min_d[j] = d;
                total += min_d[j];
            }
            float r = (rand()/(float)RAND_MAX) * total, sum = 0;
            size_t nx = indices[0];
            for (size_t j = 0; j < indices.size(); j++) {
                sum += min_d[j];
                if (sum >= r) { nx = indices[j]; break; }
            }
            copy(data + nx*dim, data + (nx+1)*dim, centroids.begin() + ci*dim);
        }
        // Lloyd iterations
        for (size_t it = 0; it < max_iter; it++) {
            vector<int> cnt(k, 0);
            vector<float> nc(k * dim, 0);
            #pragma omp parallel
            {
                vector<int> lcnt(k, 0);
                vector<float> lnc(k * dim, 0);
                #pragma omp for nowait
                for (size_t j = 0; j < indices.size(); j++) {
                    size_t idx = indices[j];
                    size_t c = predict(data + idx*dim);
                    lcnt[c]++;
                    for (size_t d = 0; d < dim; d++) lnc[c*dim+d] += data[idx*dim+d];
                }
                #pragma omp critical
                {
                    for (size_t c = 0; c < k; c++) {
                        cnt[c] += lcnt[c];
                        for (size_t d = 0; d < dim; d++) nc[c*dim+d] += lnc[c*dim+d];
                    }
                }
            }
            for (size_t c = 0; c < k; c++)
                if (cnt[c] > 0)
                    for (size_t d = 0; d < dim; d++) centroids[c*dim+d] = nc[c*dim+d] / cnt[c];
        }
    }

    size_t predict(const float* v) const {
        float best = numeric_limits<float>::max(); size_t bc = 0;
        for (size_t c = 0; c < k; c++) {
            float d = dist_sq(v, centroids.data() + c*dim);
            if (d < best) { best = d; bc = c; }
        }
        return bc;
    }

    // Balanced assignment: weight-aware, greedy sort
    vector<int> predict_balanced(const float* data,
                                  const vector<size_t>& indices,
                                  const vector<size_t>& weights) const {
        size_t n = indices.size();
        // Compute all (dist, point_idx, cluster) triples in parallel
        vector<tuple<float,size_t,size_t>> trips(n * k);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; i++)
            for (size_t c = 0; c < k; c++)
                trips[i*k+c] = {dist_sq(data + indices[i]*dim, centroids.data() + c*dim), i, c};
        sort(trips.begin(), trips.end());

        size_t total_w = 0;
        for (size_t w : weights) total_w += w;
        // cap controls load balancing: total_w/k = strict, *1.5 = loose, SIZE_MAX = pure KMeans
        size_t cap = (total_w / k + 1) * 3 / 2; // 1.5x average load cap
        if (const char* e = getenv("BALANCED_CAP_FACTOR")) {
            double f = atof(e);
            cap = (f <= 0) ? SIZE_MAX : (size_t)((total_w / k + 1) * f);
        }

        vector<int> assign(n, -1);
        vector<size_t> cw(k, 0);
        for (auto& [d, i, c] : trips) {
            if (assign[i] == -1 && cw[c] + weights[i] <= cap) {
                assign[i] = (int)c;
                cw[c] += weights[i];
            }
        }
        // fallback for uncovered points
        for (size_t i = 0; i < n; i++) {
            if (assign[i] == -1) {
                size_t bc = min_element(cw.begin(), cw.end()) - cw.begin();
                assign[i] = (int)bc;
                cw[bc] += weights[i];
            }
        }
        return assign;
    }
};

int main() {
    omp_set_num_threads(16);

    // ---- Parameters ----
    const size_t P              = 31;
    const size_t M_GLOBAL       = 32;
    const size_t EF_CONSTRUCTION = 100;
    const size_t EF_SEARCH_UP   = 100;
    const size_t EF_SEARCH_DOWN = 60;
    const size_t K_OVERLAP      = 10;   // L1 neighbours for voting
    const size_t DYNAMIC_EF_BASE   = 20;
    const size_t DYNAMIC_EF_FACTOR = 4;
    const size_t k_nearest      = 10;
    const string hdf5_path = "/home/taig/dry/dHNSW/hnswlib/datasets/glove-200-angular.hdf5";

    // Runtime overrides
    size_t num_queries_eval = 0; // 0 = use all
    if (const char* e = getenv("NUM_QUERIES_OVERRIDE")) num_queries_eval = strtoull(e,nullptr,10);

    // ---- Load data ----
    cout << "Loading dataset..." << endl;
    Dataset2DFloat train_data, test_data;
    Dataset2DInt   neighbors_data;
    try {
        train_data     = loadHdf5Float2D(hdf5_path, "train");
        test_data      = loadHdf5Float2D(hdf5_path, "test");
        neighbors_data = loadHdf5Int2D(hdf5_path, "neighbors");
    } catch (exception& e) { cerr << e.what() << endl; return 1; }

    const size_t N   = train_data.rows;
    const size_t dim = train_data.cols;
    const size_t NQ  = test_data.rows;
    if (num_queries_eval == 0 || num_queries_eval > NQ) num_queries_eval = NQ;
    cout << "N=" << N << " dim=" << dim << " queries=" << num_queries_eval << endl;

    // ---- Normalize (Angular/IP distance) ----
    auto* space = new InnerProductSpace(dim);
    auto normalize = [dim](float* p, size_t n) {
        #pragma omp parallel for
        for (size_t i = 0; i < n; i++) {
            float s = 0;
            for (size_t j = 0; j < dim; j++) s += p[i*dim+j]*p[i*dim+j];
            float inv = (s > 1e-12f) ? 1.f/sqrtf(s) : 1.f;
            for (size_t j = 0; j < dim; j++) p[i*dim+j] *= inv;
        }
    };
    normalize(train_data.data.data(), N);
    normalize(test_data.data.data(),  NQ);

    // ---- KMeans++ train (deferred to after up_tier is built) ----
    KMeans kmeans(P, dim);
    // (training happens after up_tier_indices is determined)

    mt19937 rng(42);
    vector<size_t> all_idx(N);
    iota(all_idx.begin(), all_idx.end(), 0);
    shuffle(all_idx.begin(), all_idx.end(), rng);

    // ---- L1 (up_tier): random subset, size N/M_GLOBAL ----
    const size_t SUBSET = N / M_GLOBAL;
    vector<size_t> up_tier_indices(all_idx.begin(), all_idx.begin() + SUBSET);

    // ---- Build up_tier and train KMeans on full L1 subset ----
    cout << "Building up_tier (" << SUBSET << " nodes)..." << endl;
    auto* up_tier = new HierarchicalNSW<float>(space, SUBSET, M_GLOBAL, EF_CONSTRUCTION, 100, false);
    #pragma omp parallel for
    for (size_t i = 0; i < SUBSET; i++)
        up_tier->addPoint(train_data.data.data() + up_tier_indices[i]*dim, up_tier_indices[i]);
    up_tier->setEf(100);
    cout << "up_tier built." << endl;

    // Train KMeans on full up_tier_indices (better centroids than 10k subsample)
    cout << "Training KMeans on L1 nodes..." << endl;
    kmeans.train(train_data.data.data(), up_tier_indices);

    // ---- L1 KMeans-based shard assignment (balanced, weight-aware) ----
    // Weight of each L1 node = number of L0 nodes whose nearest L1 is this node
    cout << "Computing L0->L1 mapping and L1 weights..." << endl;
    vector<labeltype> point_to_l1(N);
    vector<vector<labeltype>> point_to_l1s(N);
    #pragma omp parallel for
    for (size_t i = 0; i < N; i++) {
        auto res = up_tier->searchKnn(train_data.data.data() + i*dim, K_OVERLAP);
        vector<labeltype> l1s;
        l1s.reserve(res.size());
        while (!res.empty()) { l1s.push_back(res.top().second); res.pop(); }
        reverse(l1s.begin(), l1s.end()); // nearest first
        point_to_l1[i]  = l1s.empty() ? up_tier_indices[0] : l1s[0];
        point_to_l1s[i] = l1s.empty() ? vector<labeltype>{up_tier_indices[0]} : l1s;
    }
    vector<size_t> l1_weight(N, 0);
    // parallel reduction for l1_weight
    {
        int nthreads = omp_get_max_threads();
        vector<vector<size_t>> local_w(nthreads, vector<size_t>(N, 0));
        #pragma omp parallel for
        for (size_t i = 0; i < N; i++)
            local_w[omp_get_thread_num()][point_to_l1[i]]++;
        for (int t = 0; t < nthreads; t++)
            for (size_t i = 0; i < N; i++) l1_weight[i] += local_w[t][i];
    }

    // Balanced KMeans assignment for L1 nodes
    cout << "Balanced KMeans partition of L1 nodes..." << endl;
    vector<size_t> up_weights(SUBSET);
    for (size_t i = 0; i < SUBSET; i++) up_weights[i] = l1_weight[up_tier_indices[i]];
    auto l1_assign = kmeans.predict_balanced(train_data.data.data(), up_tier_indices, up_weights);

    // Map L1 label -> shard
    vector<int> l1_point_to_shard(N, -1);
    for (size_t i = 0; i < SUBSET; i++)
        l1_point_to_shard[up_tier_indices[i]] = l1_assign[i];

    // ---- L0 voting multi-assignment ----
    // For each point: count votes from K_OVERLAP nearest L1s.
    // If max_vote >= 2: assign to all shards tied at max_vote.
    // Else: assign to shard of nearest L1 (fallback).
    cout << "L0 voting assignment..." << endl;
    vector<int>            point_to_shard(N, -1);  // primary shard
    vector<vector<int>>   point_to_shards(N);     // all assigned shards
    vector<bool>           is_l1(N, false);
    for (size_t i = 0; i < SUBSET; i++) is_l1[up_tier_indices[i]] = true;

    #pragma omp parallel for
    for (size_t i = 0; i < N; i++) {
        vector<int> target;
        map<int,int> votes;
        for (labeltype l1 : point_to_l1s[i]) {
            int s = l1_point_to_shard[l1];
            if (s != -1) votes[s]++;
        }
        int max_vote = 0;
        for (auto& [s,v] : votes) if (v > max_vote) max_vote = v;
        if (max_vote >= 2) {
            for (auto& [s,v] : votes) if (v == max_vote) target.push_back(s);
        }
        // fallback: assign to shard of nearest L1
        if (target.empty()) {
            for (labeltype l1 : point_to_l1s[i]) {
                int s = l1_point_to_shard[l1];
                if (s != -1) { target.push_back(s); break; }
            }
            if (target.empty()) target.push_back((int)(i % P));
        }
        // L1 nodes must reside in their own shard
        if (is_l1[i]) {
            int own = l1_point_to_shard[i];
            if (own != -1 && find(target.begin(), target.end(), own) == target.end())
                target.push_back(own);
            point_to_shard[i] = own;
        } else {
            point_to_shard[i] = target[0];
        }
        point_to_shards[i] = target;
    }

    // ---- Inflation stats ----
    vector<size_t> shard_counts(P, 0);
    size_t total_assigned = 0;
    for (size_t i = 0; i < N; i++) {
        for (int s : point_to_shards[i]) shard_counts[s]++;
        total_assigned += point_to_shards[i].size();
    }
    double inflation = (double)total_assigned / N;
    cout << "[Inflation] total=" << total_assigned << " N=" << N
         << " rate=" << inflation << "x ("
         << 100.0*(inflation-1.0) << "% overhead)" << endl;

    // ---- Build L0 shards ----
    cout << "Building L0 shards..." << endl;
    auto l0_start = chrono::high_resolution_clock::now();
    vector<HierarchicalNSW<float>*> shards(P, nullptr);
    for (size_t p = 0; p < P; p++) {
        if (shard_counts[p] > 0)
            shards[p] = new HierarchicalNSW<float>(space, shard_counts[p], M_GLOBAL, EF_CONSTRUCTION);
        cout << "Shard " << p << " size: " << shard_counts[p] << endl;
    }
    // Insert L1 backbone first, then remaining L0
    #pragma omp parallel for
    for (size_t i = 0; i < SUBSET; i++) {
        size_t pid = up_tier_indices[i];
        for (int s : point_to_shards[pid])
            if (shards[s]) shards[s]->addPoint(train_data.data.data() + pid*dim, pid);
    }
    #pragma omp parallel for
    for (size_t i = 0; i < N; i++) {
        if (is_l1[i]) continue;
        for (int s : point_to_shards[i])
            if (shards[s]) shards[s]->addPoint(train_data.data.data() + i*dim, i);
    }
    auto l0_end = chrono::high_resolution_clock::now();
    cout << "L0 build time: "
         << chrono::duration<double>(l0_end - l0_start).count() << "s" << endl;

    // ---- Search ----
    cout << "Starting search..." << endl;
    up_tier->setEf(EF_SEARCH_UP);
    for (size_t p = 0; p < P; p++) if (shards[p]) shards[p]->setEf(EF_SEARCH_DOWN);

    // Reset metrics
    up_tier->metric_hops = 0; up_tier->metric_distance_computations = 0;
    up_tier->metric_hops_l0 = 0; up_tier->metric_distance_computations_l0 = 0;
    for (size_t p = 0; p < P; p++) if (shards[p]) {
        shards[p]->metric_hops = 0; shards[p]->metric_distance_computations = 0;
        shards[p]->metric_hops_l0 = 0; shards[p]->metric_distance_computations_l0 = 0;
    }

    size_t hits = 0, total_visited = 0;
    double sum_l0_hops_per_shard = 0.0;
    auto q_start = chrono::high_resolution_clock::now();

    #pragma omp parallel for reduction(+:hits,total_visited,sum_l0_hops_per_shard)
    for (size_t q = 0; q < num_queries_eval; q++) {
        const float* qvec = test_data.data.data() + q*dim;

        // L1 search
        auto up_res = up_tier->searchKnn(qvec, EF_SEARCH_UP);
        vector<pair<float,labeltype>> cands;
        cands.reserve(up_res.size());
        while (!up_res.empty()) { cands.push_back(up_res.top()); up_res.pop(); }
        reverse(cands.begin(), cands.end());

        // Group entry points by ALL shards the candidate belongs to (not just primary)
        unordered_map<int, vector<labeltype>> shard_eps;
        for (auto& [dist, lbl] : cands)
            for (int s : point_to_shards[lbl])
                shard_eps[s].push_back(lbl);

        total_visited += shard_eps.size();

        // L0 search per shard
        priority_queue<pair<float,labeltype>> final_res;
        unordered_set<labeltype> seen;
        long   local_l0_hops = 0;
        size_t local_visited = 0;

        for (auto& [sid, ep_labels] : shard_eps) {
            if (sid < 0 || sid >= (int)P || !shards[sid]) continue;
            // Resolve internal ids
            vector<tableint> int_eps;
            for (labeltype lbl : ep_labels) {
                auto it = shards[sid]->label_lookup_.find(lbl);
                if (it != shards[sid]->label_lookup_.end())
                    int_eps.push_back(it->second);
            }
            if (int_eps.empty()) continue;

            size_t ef = DYNAMIC_EF_BASE + DYNAMIC_EF_FACTOR * int_eps.size();
            long shard_hops = 0;
            auto sres = shards[sid]->searchBaseLayerST_MultiEP<true,true>(
                int_eps, qvec, ef, nullptr, nullptr, &shard_hops);

            local_visited++;
            local_l0_hops += shard_hops;

            while (!sres.empty()) {
                auto [d, iid] = sres.top(); sres.pop();
                labeltype glbl = shards[sid]->getExternalLabel(iid);
                if (seen.insert(glbl).second) {
                    final_res.push({d, glbl});
                    if (final_res.size() > k_nearest) final_res.pop();
                }
            }
        }

        if (local_visited > 0)
            sum_l0_hops_per_shard += (double)local_l0_hops / local_visited;

        // Evaluate recall
        vector<labeltype> retrieved;
        retrieved.reserve(final_res.size());
        while (!final_res.empty()) { retrieved.push_back(final_res.top().second); final_res.pop(); }
        const int* gt = neighbors_data.data.data() + q * neighbors_data.cols;
        for (size_t i = 0; i < k_nearest; i++)
            if (find(retrieved.begin(), retrieved.end(), (labeltype)gt[i]) != retrieved.end())
                hits++;
    }

    auto q_end = chrono::high_resolution_clock::now();
    double elapsed = chrono::duration<double>(q_end - q_start).count();
    double qps    = num_queries_eval / elapsed;
    double recall = (double)hits / (num_queries_eval * k_nearest);

    cout << "\n=== Results ===" << endl;
    cout << "QPS:          " << qps    << endl;
    cout << "Recall@" << k_nearest << ": " << recall << endl;
    cout << "Avg Visited Shards per Query: "
         << (double)total_visited / num_queries_eval << endl;
    cout << "Avg L0 Hops per Visited Shard: "
         << sum_l0_hops_per_shard / num_queries_eval << endl;

    // Metric totals
    unsigned long up_hops = up_tier->metric_hops;
    unsigned long up_hops_l0 = up_tier->metric_hops_l0;
    unsigned long dn_hops = 0, dn_hops_l0 = 0;
    unsigned long up_dc = up_tier->metric_distance_computations;
    unsigned long dn_dc = 0;
    for (size_t p = 0; p < P; p++) if (shards[p]) {
        dn_hops    += shards[p]->metric_hops;
        dn_hops_l0 += shards[p]->metric_hops_l0;
        dn_dc      += shards[p]->metric_distance_computations;
    }
    double avg_total_hops = (double)(up_hops + dn_hops) / num_queries_eval;
    double avg_l0_hops    = (double)(up_hops_l0 + dn_hops_l0) / num_queries_eval;
    double avg_dc         = (double)(up_dc + dn_dc) / num_queries_eval;
    cout << "Avg Hops/Query: " << avg_total_hops
         << " (L0: " << avg_l0_hops << ")" << endl;
    cout << "Avg DistComps/Query: " << avg_dc << endl;

    return 0;
}
