// L1: Balanced KMeans partitioning
// L0: Voting-based multi-assignment (max-vote >= 2 -> all tied-max shards; else nearest shard)
#include "../../hnswlib/hnswlib.h"
#include "hdf5_dataset_utils.h"
#include <iostream>
#include <vector>
#include <numeric>
#include <random>
#include <algorithm>
#include <chrono>
#include <unordered_set>
#include <unordered_map>
#include <map>
#include <cstdlib>
#include <omp.h>

using namespace std;
using namespace hnswlib;

// ---------- Balanced KMeans ----------
struct KMeans {
    size_t k, dim, max_iter;
    vector<float> centroids;

    KMeans(size_t k, size_t dim, size_t max_iter = 10)
        : k(k), dim(dim), max_iter(max_iter) {}

    float dist_sq(const float* a, const float* b) const {
        float r = 0;
        for (size_t i = 0; i < dim; i++) { float d = a[i]-b[i]; r += d*d; }
        return r;
    }

    // KMeans++ init + standard Lloyd iterations on `indices` subset
    void train(const float* data, const vector<size_t>& indices) {
        size_t n = indices.size();
        centroids.resize(k * dim);
        // KMeans++ seeding
        vector<float> min_dists(n, numeric_limits<float>::max());
        mt19937 rng(42);
        size_t first = indices[uniform_int_distribution<size_t>(0, n-1)(rng)];
        copy(data + first*dim, data + (first+1)*dim, centroids.begin());
        for (size_t ci = 1; ci < k; ci++) {
            float total = 0;
            for (size_t j = 0; j < n; j++) {
                float d = dist_sq(data + indices[j]*dim, centroids.data() + (ci-1)*dim);
                if (d < min_dists[j]) min_dists[j] = d;
                total += min_dists[j];
            }
            float r = uniform_real_distribution<float>(0, total)(rng);
            float acc = 0;
            size_t chosen = indices[0];
            for (size_t j = 0; j < n; j++) {
                acc += min_dists[j];
                if (acc >= r) { chosen = indices[j]; break; }
            }
            copy(data + chosen*dim, data + (chosen+1)*dim, centroids.begin() + ci*dim);
        }
        // Lloyd iterations
        for (size_t iter = 0; iter < max_iter; iter++) {
            vector<float> new_c(k * dim, 0);
            vector<size_t> cnt(k, 0);
            for (size_t j = 0; j < n; j++) {
                size_t c = predict(data + indices[j]*dim);
                cnt[c]++;
                for (size_t d = 0; d < dim; d++) new_c[c*dim+d] += data[indices[j]*dim+d];
            }
            for (size_t c = 0; c < k; c++)
                if (cnt[c]) for (size_t d = 0; d < dim; d++) centroids[c*dim+d] = new_c[c*dim+d] / cnt[c];
        }
    }

    size_t predict(const float* v) const {
        float best_d = numeric_limits<float>::max();
        size_t best_c = 0;
        for (size_t c = 0; c < k; c++) {
            float d = dist_sq(v, centroids.data() + c*dim);
            if (d < best_d) { best_d = d; best_c = c; }
        }
        return best_c;
    }

    // Weight-balanced assignment: sort all (point, cluster) pairs by distance,
    // greedily assign while cluster weight <= 1.5 * target; fallback to least-loaded.
    vector<int> predict_balanced(const float* data,
                                  const vector<size_t>& indices,
                                  const vector<size_t>& weights) const {
        size_t n = indices.size();
        vector<int> asgn(n, -1);
        vector<pair<float, pair<size_t,size_t>>> dists;
        dists.reserve(n * k);
        for (size_t i = 0; i < n; i++)
            for (size_t c = 0; c < k; c++)
                dists.push_back({dist_sq(data + indices[i]*dim, centroids.data() + c*dim), {i, c}});
        sort(dists.begin(), dists.end());

        size_t total_w = 0;
        for (size_t w : weights) total_w += w;
        size_t cap = total_w / k + 1;

        vector<size_t> cw(k, 0);
        for (auto& e : dists) {
            size_t i = e.second.first, c = e.second.second;
            if (asgn[i] == -1 && cw[c] + weights[i] <= cap * 3 / 2) {
                asgn[i] = (int)c;
                cw[c] += weights[i];
            }
        }
        for (size_t i = 0; i < n; i++) {
            if (asgn[i] == -1) {
                size_t best_c = min_element(cw.begin(), cw.end()) - cw.begin();
                asgn[i] = (int)best_c;
                cw[best_c] += weights[i];
            }
        }
        return asgn;
    }
};

int main() {
    // ---- Parameters (unchanged from original) ----
    size_t P              = 31;
    size_t M_GLOBAL       = 32;
    size_t EF_CONSTRUCTION = 100;
    size_t EF_SEARCH_UP   = 100;
    size_t EF_SEARCH_DOWN = 40;
    size_t K_OVERLAP      = 10;   // L1 neighbours used for voting
    size_t k_nearest      = 10;
    bool   DYNAMIC_EF_SEARCH = true;
    size_t DYNAMIC_EF_BASE   = 20;
    size_t DYNAMIC_EF_FACTOR = 4;
    string hdf5_path = "/home/taig/dry/dHNSW/hnswlib/datasets/glove-200-angular.hdf5";

    // ---- Load data ----
    cout << "Loading " << hdf5_path << endl;
    Dataset2DFloat train_data, test_data;
    Dataset2DInt   neighbors_data;
    try {
        train_data     = loadHdf5Float2D(hdf5_path, "train");
        test_data      = loadHdf5Float2D(hdf5_path, "test");
        neighbors_data = loadHdf5Int2D  (hdf5_path, "neighbors");
    } catch (exception& e) { cerr << e.what() << endl; return 1; }

    size_t N   = train_data.rows;
    size_t dim = train_data.cols;
    size_t num_queries_eval = test_data.rows;
    if (const char* e = getenv("NUM_QUERIES_OVERRIDE")) {
        size_t v = strtoull(e, nullptr, 10);
        if (v > 0 && v < num_queries_eval) num_queries_eval = v;
    }

    // ---- Normalize for Angular/Cosine (InnerProduct) ----
    auto* space = (SpaceInterface<float>*) new InnerProductSpace(dim);
    auto normalize = [dim](float* p, size_t n) {
        #pragma omp parallel for
        for (size_t i = 0; i < n; i++) {
            float s = 0;
            for (size_t j = 0; j < dim; j++) s += p[i*dim+j]*p[i*dim+j];
            float inv = (s > 1e-12f) ? 1.f/sqrtf(s) : 1.f;
            for (size_t j = 0; j < dim; j++) p[i*dim+j] *= inv;
        }
    };
    cout << "Normalizing..." << endl;
    normalize(train_data.data.data(), N);
    normalize(test_data.data.data(), test_data.rows);

    // ---- Step 1: Build L1 (up_tier) HNSW ----
    size_t SUBSET_SIZE = N / M_GLOBAL;
    vector<size_t> all_idx(N);
    iota(all_idx.begin(), all_idx.end(), 0);
    mt19937 rng(100);
    shuffle(all_idx.begin(), all_idx.end(), rng);
    vector<size_t> up_tier_indices(all_idx.begin(), all_idx.begin() + SUBSET_SIZE);

    cout << "Building up_tier (L1), size=" << SUBSET_SIZE << endl;
    auto* up_tier = new HierarchicalNSW<float>(space, SUBSET_SIZE, M_GLOBAL, EF_CONSTRUCTION, 100, false);
    #pragma omp parallel for
    for (size_t i = 0; i < SUBSET_SIZE; i++)
        up_tier->addPoint(train_data.data.data() + up_tier_indices[i]*dim, up_tier_indices[i]);
    cout << "up_tier built." << endl;

    // ---- Step 2: Train KMeans on L1 nodes ----
    // Compute L1 node weights (number of L0 points closest to each L1 node)
    up_tier->setEf(100);
    vector<labeltype> point_to_l1(N);
    #pragma omp parallel for
    for (size_t i = 0; i < N; i++) {
        auto res = up_tier->searchKnn(train_data.data.data() + i*dim, 1);
        point_to_l1[i] = res.top().second;
    }
    vector<size_t> l1_weight(N, 0);
    for (size_t i = 0; i < N; i++) l1_weight[point_to_l1[i]]++;

    vector<size_t> up_weights(SUBSET_SIZE);
    for (size_t i = 0; i < SUBSET_SIZE; i++)
        up_weights[i] = l1_weight[up_tier_indices[i]];

    cout << "Training KMeans (P=" << P << ")..." << endl;
    KMeans kmeans(P, dim);
    kmeans.train(train_data.data.data(), up_tier_indices);

    // Balanced assignment of L1 nodes to shards
    cout << "Balanced KMeans assignment of L1 nodes..." << endl;
    auto l1_asgn = kmeans.predict_balanced(train_data.data.data(), up_tier_indices, up_weights);
    // l1_point_to_shard: global label -> shard
    vector<int> l1_point_to_shard(N, -1);
    for (size_t i = 0; i < SUBSET_SIZE; i++)
        l1_point_to_shard[up_tier_indices[i]] = l1_asgn[i];

    // ---- Step 3: L0 voting multi-assignment ----
    // For each point, search K_OVERLAP nearest L1 neighbours, vote by shard.
    // If max_vote >= 2: assign to all shards tied at max_vote.
    // Else: assign to nearest L1's shard (fallback).
    // L1 nodes are additionally guaranteed to include their own shard.
    cout << "Computing L0 voting assignment (K=" << K_OVERLAP << ")..." << endl;
    up_tier->setEf(100);

    // is_l1 lookup
    vector<bool> is_l1(N, false);
    for (size_t idx : up_tier_indices) is_l1[idx] = true;

    vector<vector<int>> point_to_shards(N);
    vector<int> point_to_shard_primary(N, -1);

    #pragma omp parallel for schedule(dynamic, 256)
    for (size_t i = 0; i < N; i++) {
        auto res = up_tier->searchKnn(train_data.data.data() + i*dim, K_OVERLAP);
        // collect nearest L1 labels (closest first)
        vector<labeltype> l1s;
        l1s.reserve(res.size());
        while (!res.empty()) { l1s.push_back(res.top().second); res.pop(); }
        reverse(l1s.begin(), l1s.end());

        // vote
        map<int,int> votes;
        for (labeltype lbl : l1s) {
            int s = l1_point_to_shard[lbl];
            if (s >= 0) votes[s]++;
        }
        int max_vote = 0;
        for (auto& kv : votes) max_vote = max(max_vote, kv.second);

        vector<int> shards;
        if (max_vote >= 2) {
            for (auto& kv : votes)
                if (kv.second == max_vote) shards.push_back(kv.first);
        }
        // fallback: nearest L1's shard
        if (shards.empty()) {
            for (labeltype lbl : l1s) {
                int s = l1_point_to_shard[lbl];
                if (s >= 0) { shards.push_back(s); break; }
            }
        }
        if (shards.empty()) shards.push_back((int)(i % P));

        // L1 nodes must include their own shard
        if (is_l1[i]) {
            int own = l1_point_to_shard[i];
            if (own >= 0 && find(shards.begin(), shards.end(), own) == shards.end())
                shards.push_back(own);
            point_to_shard_primary[i] = own;
        } else {
            point_to_shard_primary[i] = shards[0];
        }
        point_to_shards[i] = move(shards);
    }

    // ---- 