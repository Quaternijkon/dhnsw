
#include "../../hnswlib/hnswlib.h"
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cmath>
#include <limits>
#include <algorithm>
#include <chrono>
#include <unordered_map>
#include <unordered_set>
#include <set>

using namespace std;
using namespace hnswlib;

// Global configuration
size_t SUBSET_SIZE = 10000; // Size of Upper Index (L1 points)
size_t M_GLOBAL = 16;
size_t EF_CONSTRUCTION_L1 = 100;
size_t EF_SEARCH_L1 = 100;
size_t EF_CONSTRUCTION_L0 = 100;
size_t EF_SEARCH_L0 = 100;
size_t NLIST = 10;
size_t MAX_ENTRY = 0; // 0 means unlimited (but limited by search result size)

// Simple vector reading function
void load_fvecs(const string& filename, float*& data, size_t& num, size_t& dim) {
    ifstream in(filename, ios::binary);
    if (!in.is_open()) {
        cerr << "Error opening " << filename << endl;
        exit(1);
    }
    in.read((char*)&dim, 4);
    in.seekg(0, ios::end);
    size_t file_size = in.tellg();
    num = file_size / (4 + dim * 4);
    in.seekg(0, ios::beg);

    data = new float[num * dim];
    for (size_t i = 0; i < num; i++) {
        int d;
        in.read((char*)&d, 4);
        if (d != dim) {
            cerr << "Dimension mismatch!" << endl;
            exit(1);
        }
        in.read((char*)(data + i * dim), dim * 4);
    }
    in.close();
    cout << "Loaded " << filename << ": " << num << " vectors, dim=" << dim << endl;
}

void load_ivecs(const string& filename, int*& data, size_t& num, size_t& dim) {
    ifstream in(filename, ios::binary);
    if (!in.is_open()) {
        cerr << "Error opening " << filename << endl;
        exit(1);
    }
    in.read((char*)&dim, 4);
    in.seekg(0, ios::end);
    size_t file_size = in.tellg();
    num = file_size / (4 + dim * 4);
    in.seekg(0, ios::beg);

    data = new int[num * dim];
    for (size_t i = 0; i < num; i++) {
        int d;
        in.read((char*)&d, 4);
        if (d != dim) {
            cerr << "Dimension mismatch!" << endl;
            exit(1);
        }
        in.read((char*)(data + i * dim), dim * 4);
    }
    in.close();
    cout << "Loaded " << filename << ": " << num << " vectors, dim=" << dim << endl;
}

// Simple KMeans implementation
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
        
        // Initialize centroids strictly from the provided data points
        // Use a deterministic stride to ensure every run is identical for debugging if needed, 
        // or random. Prompt says "randomly extract", so indices should be random. 
        // We assume 'indices' contains the subset IDs.
        if(indices.size() < k) {
            cerr << "Not enough points for KMeans" << endl;
            exit(1);
        }

        for (size_t i = 0; i < k; i++) {
            size_t idx = indices[i];
            const float* p = data + idx * dim;
            for (size_t j = 0; j < dim; j++) centroids[i * dim + j] = p[j];
        }

        // Iterations
        std::vector<int> counts(k);
        std::vector<float> new_centroids(k * dim);

        for (size_t iter = 0; iter < max_iter; iter++) {
            std::fill(counts.begin(), counts.end(), 0);
            std::fill(new_centroids.begin(), new_centroids.end(), 0.0f);

            for (size_t i : indices) {
                const float* p = data + i * dim;
                float min_dist = std::numeric_limits<float>::max();
                size_t best_c = 0;
                for (size_t c = 0; c < k; c++) {
                    float d = dist_sq(p, &centroids[c * dim]);
                    if (d < min_dist) {
                        min_dist = d;
                        best_c = c;
                    }
                }
                counts[best_c]++;
                for (size_t j = 0; j < dim; j++) {
                    new_centroids[best_c * dim + j] += p[j];
                }
            }

            for (size_t c = 0; c < k; c++) {
                if (counts[c] > 0) {
                    for (size_t j = 0; j < dim; j++) {
                        centroids[c * dim + j] = new_centroids[c * dim + j] / counts[c];
                    }
                }
            }
        }
    }

    size_t predict(const float* vec) {
        float min_dist = std::numeric_limits<float>::max();
        size_t best_c = 0;
        for (size_t c = 0; c < k; c++) {
            float d = dist_sq(vec, &centroids[c * dim]);
            if (d < min_dist) {
                min_dist = d;
                best_c = c;
            }
        }
        return best_c;
    }
};

int main(int argc, char** argv) {
    if (argc >= 7) {
        // Basic parsing: M, nlist, L1_ef, L1_ef_search, L0_ef, L0_ef_search
        M_GLOBAL = atoi(argv[1]);
        NLIST = atoi(argv[2]);
        EF_CONSTRUCTION_L1 = atoi(argv[3]);
        EF_SEARCH_L1 = atoi(argv[4]);
        EF_CONSTRUCTION_L0 = atoi(argv[5]);
        EF_SEARCH_L0 = atoi(argv[6]);
        if (argc > 7) MAX_ENTRY = atoi(argv[7]);
    }

    cout << "Settings: M=" << M_GLOBAL << ", Shards=" << NLIST 
         << ", L1_ef_c=" << EF_CONSTRUCTION_L1 << ", L1_ef_s=" << EF_SEARCH_L1 
         << ", L0_ef_c=" << EF_CONSTRUCTION_L0 << ", L0_ef_s=" << EF_SEARCH_L0 
         << ", MaxEntry=" << MAX_ENTRY << endl;

    float* data = nullptr;
    size_t num_points, dim;
    load_fvecs("datasets/glove_train.fvecs", data, num_points, dim);

    float* queries = nullptr;
    size_t num_queries, query_dim;
    load_fvecs("datasets/glove_test.fvecs", queries, num_queries, query_dim);

    int* gt_neighbors = nullptr;
    size_t num_gt, gt_dim;
    load_ivecs("datasets/glove_neighbors.ivecs", gt_neighbors, num_gt, gt_dim);

    // Calc subset size
    // SUBSET_SIZE global var is modified here
    SUBSET_SIZE = num_points / M_GLOBAL;
    cout << "Subset size dynamically set to: " << SUBSET_SIZE << " (" << "1/" << M_GLOBAL << " of " << num_points << ")" << endl;

    L2Space space(dim);

    // 1. Build Upper Index (Top -> L1)
    cout << "Building Upper Index (L1)..." << endl;
    HierarchicalNSW<float>* upper_index = new HierarchicalNSW<float>(&space, SUBSET_SIZE, M_GLOBAL, EF_CONSTRUCTION_L1);
    
    // Select Random Subset
    std::vector<size_t> indices(num_points);
    for(size_t i=0; i<num_points; i++) indices[i] = i;
    std::random_device rd;
    std::mt19937 g(rd());
    std::shuffle(indices.begin(), indices.end(), g);
    std::vector<size_t> l1_indices(indices.begin(), indices.begin() + std::min(SUBSET_SIZE, num_points));
    
    // Add points to Upper Index
    for (size_t idx : l1_indices) {
        upper_index->addPoint(data + idx * dim, idx);
    }
    cout << "Upper Index built." << endl;

    // 2. Clustering
    cout << "Clustering L1 points..." << endl;
    KMeans kmeans(NLIST, dim);
    kmeans.train(data, num_points, l1_indices);

    // 3. Assign Shards
    cout << "Assigning Shards..." << endl;
    std::vector<std::vector<size_t>> shard_points(NLIST);
    std::vector<int> point_to_shard(num_points);
    
    for (size_t i = 0; i < num_points; i++) {
        // "Based on shard_ids of points entering from L1"
        // Interpreted as: Assign point P to the shard of the nearest L1 point? 
        // OR simpler: Assign to nearest Centroid (which represents the L1 cluster).
        // Since the prompt asks to cluster L1 points to get shard_id, then build L0.
        // I will use the KMeans model trained on L1 to predict shard for all points.
        size_t s = kmeans.predict(data + i * dim);
        shard_points[s].push_back(i);
        point_to_shard[i] = s;
    }

    // 4. Build Shards (L0)
    cout << "Building " << NLIST << " Shards (L0)..." << endl;
    std::vector<HierarchicalNSW<float>*> shards(NLIST);
    std::vector<std::unordered_map<unsigned int, unsigned int>> shard_label_map(NLIST); // label -> internal_id

    for (size_t i = 0; i < NLIST; i++) {
         size_t shard_size = shard_points[i].size();
         // Avoid 0 size
         if (shard_size == 0) continue;
         shards[i] = new HierarchicalNSW<float>(&space, shard_size, M_GLOBAL, EF_CONSTRUCTION_L0);
         
         for (size_t idx : shard_points[i]) {
             shard_label_map[i][idx] = shards[i]->getCurrentElementCount();
             shards[i]->addPoint(data + idx * dim, idx);
         }
    }
    cout << "Shards built." << endl;

    // 5. Search
    cout << "Searching..." << endl;
    upper_index->setEf(EF_SEARCH_L1); // Set L1 ef

    auto start_time = std::chrono::high_resolution_clock::now();
    size_t hits_10 = 0;

    for (size_t i = 0; i < num_queries; i++) {
        const float* query = queries + i * dim;

        // A. Search Upper Index to get L1 Candidates
        // This returns a Priority Queue of <dist, label> pairs (if using searchKnn)
        // searchKnn returns pq<dist, label>. 
        // Wait, searchKnn returns <dist, label> priority queue.
        // But getNeighborsByHeuristic2 expects pq<dist, internal_id>.
        // We need to use searchBaseLayerST or similar if we want internal IDs.
        // But Upper Index is treated as black box top layers.
        // Let's use searchKnn logic manually or retrieve internal IDs?
        // Actually, searchKnn logic is: search top layers -> enterpoint -> searchBaseLayer.
        // The result of `searchKnn` is the final Candidate Set at L1.
        // But `searchKnn` returns `labeltype`. We need `internal_id` (or label) to map to shards.
        // Also `getNeighborsByHeuristic2` needs internal IDs.
        // The `HierarchicalNSW` class has `searchBaseLayer`. 
        
        // Let's use `searchKnn` then convert to format for heuristic?
        // But `searchKnn` returns already pruned results? 
        // No, `searchKnn` returns `ef` results sorted. 
        // User says: "in the result set adopt the same pruning way as graph construction".
        // This implies we should get *more* candidates (ef_l1) and then prune using Heuristic (M).
        // `searchKnn` uses `ef_search` (which we set to `ef_l1`).
        // It returns top K? No, `searchKnn` loop pops until `k`.
        // We should just use logic similar to `searchKnn` but keep the full `top_candidates` PQ from the base search.
        
        // To do this strictly without modifying code, we can't easily access the internal PQ inside searchKnn.
        // However, `searchBaseLayerST` returns the PQ!
        // So we can implement the "Global Search" manually:
        // 1. Traverse top layers (we can't easily do this from outside without access to `enterpoint_node_` etc).
        // Wait, `HierarchicalNSW` exposes `searchKnn` but not `searchLayer`.
        // But `searchKnn` does everything.
        // If we want "Top -> L1" search, we just call `upper_index->searchKnn(query, ef_l1)`.
        // This gives us `ef_l1` neighbors (if k=ef_l1).
        // Then we take these neighbors, and apply the Heuristic *ourselves*? 
        // But Heuristic needs `dist_func` and data access.
        // It is `getNeighborsByHeuristic2`. We can call it!
        // But we need to construct a `priority_queue<pair<dist, internal_id>>` to pass to it.
        // `searchKnn` returns `priority_queue<pair<dist, label>>`.
        // If label == internal_id (which it is, because we passed `i` as label in `addPoint` for upper index),
        // we can reconstruct the PQ.
        // Labels in Upper Index are global IDs.
        // But `getNeighborsByHeuristic2` works on **internal IDs** of the current graph.
        // In Upper Index, `label` = `global_id`.
        // Need to convert `label` -> `internal_id` of Upper Index?
        // `HierarchicalNSW` has `label_lookup_` but it is protected. 
        // However, `recall` is needed? 
        // If we can't map label back to internal ID easily, we can't use `getNeighborsByHeuristic2` correctly because it accesses `getDataByInternalId`.
        
        // Alternative: Use `searchBaseLayerST` directly.
        // But we need `ep_id`.
        // `upper_index` has public `enterpoint_node_`?
        // Checked `hnswalg.h`: `tableint enterpoint_node_{0};` is public!
        // `maxlevel_` is public!
        // Excellent. We can replicate the multi-layer search loop in `main`.
        
        // Step A: Traverse Upper Index from Top to L1
        tableint currObj = upper_index->enterpoint_node_;
        float curdist = space.get_dist_func()(query, upper_index->getDataByInternalId(currObj), space.get_dist_func_param());

        int max_level = upper_index->maxlevel_;
        // User says: "Before L1 ... ef=1". 
        // L1 is the *bottom* of `upper_index`. So levels > 0 in `upper_index`.
        for (int level = max_level; level > 0; level--) {
            bool changed = true;
            while (changed) {
                changed = false;
                unsigned int *data = (unsigned int *) upper_index->get_linklist(currObj, level);
                int size = upper_index->getListCount(data);
                tableint *datal = (tableint *) (data + 1);
                for (int j = 0; j < size; j++) {
                    tableint cand = datal[j];
                    float d = space.get_dist_func()(query, upper_index->getDataByInternalId(cand), space.get_dist_func_param());
                    if (d < curdist) {
                        curdist = d;
                        currObj = cand;
                        changed = true;
                    }
                }
            }
        }
        
        // Now at Level 0 of Upper Index (which is our L1).
        // Use `searchBaseLayerST` with `ef_l1`.
        auto top_candidates = upper_index->searchBaseLayerST(currObj, query, EF_SEARCH_L1);

        // Step B: Pruning to get Entry Points
        // Call `getNeighborsByHeuristic2`.
        // It modifies `top_candidates` in place to leave only M best distributed points.
        upper_index->getNeighborsByHeuristic2(top_candidates, M_GLOBAL);
        
        // Filter by MAX_ENTRY if needed
        std::vector<tableint> entry_points;
        while (!top_candidates.empty()) {
            entry_points.push_back(top_candidates.top().second);
            top_candidates.pop();
        }
        // Heuristic returns best ones at the *bottom* of the queue? 
        // The queue is Max-Heap of distance (so top is furthest).
        // Heuristic reduces it to size M. 
        // We pop them. The last ones popped are the closest.
        // But Heuristic selects diverse neighbors.
        // We invoke MAX_ENTRY constraint. 0 means keep all (which is <= M).
        if (MAX_ENTRY > 0 && entry_points.size() > MAX_ENTRY) {
             // Keep closest MAX_ENTRY? Or random?
             // Prompt says "not exceeding MAX_ENTRY".
             // Since entry_points came from PQ (worst first), we reverse to get best first.
             std::reverse(entry_points.begin(), entry_points.end());
             entry_points.resize(MAX_ENTRY);
        }

        // Step C: Identify Shards
        std::set<int> target_shards;
        for (auto ep_internal : entry_points) {
            // Get global ID (label)
            labeltype label = upper_index->getExternalLabel(ep_internal);
            // Find shard
            int shard_id = point_to_shard[label]; // We prepared this map
            target_shards.insert(shard_id);
        }

        // Step D: Search Shards
        std::priority_queue<std::pair<float, labeltype >> merged_results;
        
        for (int shard_id : target_shards) {
            if (shards[shard_id] == nullptr) continue;
            // We need an entry point *inside* this shard.
            // We used "entry point from L1" to pick the shard.
            // Can we use that L1 point as the entry point within the shard?
            // Yes, because "L1 points appear in L0".
            // So the L1 point `label` exists in `shards[shard_id]`.
            // We need its internal ID in that shard.
            // `HierarchicalNSW` does not expose `label_lookup_` publicly?
            // Wait, checking `hnswalg.h` again.
            // `mutable std::mutex label_lookup_lock;` is public.
            // `std::unordered_map<labeltype, tableint> label_lookup_;` is public.
            // Confirmed public in the attachment provided.
            
            // Find ALL entry points that fall into this shard used for routing?
            // Or just any point? Usually, the specific entry point that led us here is the best start.
            // If we have multiple entry points leading to same shard, we can pick best (closest) one.
            // Let's use the one with smallest distance to query from step A?
            // Iterate entry_points again.
            
            tableint best_ep_shard = -1;
            float best_dist_shard = std::numeric_limits<float>::max();
            
            for (auto ep_internal : entry_points) {
                labeltype label = upper_index->getExternalLabel(ep_internal);
                if (point_to_shard[label] == shard_id) {
                     // Check dist
                     float dist = space.get_dist_func()(query, upper_index->getDataByInternalId(ep_internal), space.get_dist_func_param());
                     if (dist < best_dist_shard) {
                         best_dist_shard = dist;
                         // Get internal ID in Shard
                         if (shard_label_map[shard_id].find(label) != shard_label_map[shard_id].end()) {
                             best_ep_shard = shard_label_map[shard_id][label];
                         }
                     }
                }
            }
            
            if ((int)best_ep_shard != -1) {
                // Search this shard using searchBaseLayerST (EF = ef_l0)
                // Note: Shard might have levels. We ignore them or use them?
                // "enter into LO's ... ef=ef_l0 search".
                // If the shard has structure, `searchBaseLayerST` only searches the bottom.
                // But `best_ep_shard` is just a point. We start greedy search from there?
                // `searchBaseLayerST` does BF-like expansion on the graph layer. Correct.
                auto shard_res = shards[shard_id]->searchBaseLayerST(best_ep_shard, query, EF_SEARCH_L0);
                
                // Merge results
                while (!shard_res.empty()) {
                    auto& item = shard_res.top();
                    labeltype lbl = shards[shard_id]->getExternalLabel(item.second);
                    merged_results.push({item.first, lbl}); // Using -dist? No, searchBaseLayerST returns <dist, id> (min-heap or max-heap?)
                    // `searchBaseLayerST` returns `std::priority_queue<std::pair<dist_t, tableint>, ... CompareByFirst>`
                    // `CompareByFirst` is `a.first < b.first`.
                    // It keeps smallest distances?
                    // "top_candidates" in `searchBaseLayerST` stores positive distance?
                    // Code: `top_candidates.emplace(dist, ep_id)`.
                    // The loop breaks if `(-curr.first) > lowerBound`.
                    // `candidateSet` uses `-dist`. `top_candidates` uses `dist`.
                    // `top_candidates` is a Max Heap of `dist`.
                    // So `top()` is the furthest element (largest distance).
                    // We want nearest neighbors.
                    // The result of `searchBaseLayerST` contains the `ef` nearest neighbors found, 
                    // stored in a Max Heap (so we can pop the worst one when size > ef).
                    
                    // So merged_results should also be a Max Heap of size K?
                    // Or we just collect everything and sort later.
                    // Let's just create a list and sort.
                    shard_res.pop();
                }
            }
        }
        
        // Final K=10 selection
        std::vector<std::pair<float, labeltype>> final_all;
        while(!merged_results.empty()) {
            final_all.push_back(merged_results.top());
            merged_results.pop();
        }
        // Deduplicate?
        std::sort(final_all.begin(), final_all.end(), [](const auto& a, const auto& b){
            return a.first < b.first; // Ascending distance
        });

        if (final_all.size() > 10) final_all.resize(10);
        
        // Recall calc
        std::set<int> gt;
        for(size_t g=0; g<10 && g<gt_dim; g++) {
            gt.insert(gt_neighbors[i * gt_dim + g]);
        }
        
        int hits = 0;
        for(auto& res : final_all) {
            if(gt.count(res.second)) hits++;
        }
        hits_10 += hits;
    }
    
    auto end_time = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff = end_time - start_time;
    cout << "Search finished in " << diff.count() << " s" << endl;
    cout << "QPS: " << num_queries / diff.count() << endl;
    cout << "Recall@10: " << (double)hits_10 / (num_queries * 10.0) << endl;

    delete upper_index;
    for(auto s : shards) delete s; 
    delete[] data;
    delete[] queries;
    delete[] gt_neighbors;

    return 0;
}
