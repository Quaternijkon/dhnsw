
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
#include <map>

using namespace std;
using namespace hnswlib;

// Global configuration
size_t SUBSET_SIZE = 37000; // Size of Upper Index (L1 points)
size_t M_GLOBAL = 32;
size_t EF_CONSTRUCTION_L1 = 40;
size_t EF_SEARCH_L1 = 200;
size_t EF_CONSTRUCTION_L0 = 40;
size_t EF_SEARCH_L0 = 150;
size_t NLIST = 31;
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

// Wrapper for Metric Counting
struct WrappedParam {
    const void* original_param;
    DISTFUNC<float> original_func;
    std::atomic<unsigned long long>* counter;
    bool count_enabled;
};

float wrapper_dist_func(const void* a, const void* b, const void* param) {
    WrappedParam* wp = (WrappedParam*)param;
    if (wp->count_enabled) {
        (*(wp->counter))++;
    }
    return wp->original_func(a, b, wp->original_param);
}

class InstrumentedSpace : public L2Space {
public:
    std::atomic<unsigned long long> dist_count{0};
    WrappedParam wp;

    InstrumentedSpace(int dim) : L2Space(dim) {
        wp.original_func = L2Space::get_dist_func();
        wp.original_param = L2Space::get_dist_func_param();
        wp.counter = &dist_count;
        wp.count_enabled = false;
    }

    void set_count_enabled(bool enabled) {
        wp.count_enabled = enabled;
    }

    DISTFUNC<float> get_dist_func() {
        return wrapper_dist_func;
    }

    void* get_dist_func_param() {
        return &wp;
    }
};

tableint get_greedy_ep(HierarchicalNSW<float>* index, const float* query, SpaceInterface<float>& space) {
    tableint currObj = index->enterpoint_node_;
    float curdist = space.get_dist_func()(query, index->getDataByInternalId(currObj), space.get_dist_func_param());

    int max_level = index->maxlevel_;
    // Greedy descent down to layer 0 (which is L1 for us)
    // "Levels > 0" loop acts on levels max..1
    // Does it search level 0?
    // In HNSW addPoint: loop is level from max down to > curlevel.
    // If we want result on level 0, we must loop down to 0?
    // No, standard greedy descent usually stops at the entry of the layer.
    // User: "ef=1 search to reach L1".
    // "Based on which point from L1 layer enters L0".
    // This implies we need the best point in L1 (found greedily).
    // The "linklist" at level 0 of index exists? Yes.
    // So we should run greedy search ON level 0 of Upper Index too.
    
    for (int level = max_level; level > 0; level--) {
        bool changed = true;
        while (changed) {
            changed = false;
            unsigned int *data = (unsigned int *) index->get_linklist_at_level(currObj, level);
            int size = index->getListCount(data);
            tableint *datal = (tableint *) (data + 1);
            for (int j = 0; j < size; j++) {
                tableint cand = datal[j];
                float d = space.get_dist_func()(query, index->getDataByInternalId(cand), space.get_dist_func_param());
                if (d < curdist) {
                    curdist = d;
                    currObj = cand;
                    changed = true;
                }
            }
        }
    }
    
    auto top_candidates = index->searchBaseLayerST<true, false>(currObj, query, 1);
    if (!top_candidates.empty()) {
        return top_candidates.top().second;
    }
    return currObj;
}

// Return the explicit level-1 entry node used to enter layer 0 for a new point,
// computed on the current graph state before insertion.
tableint get_level1_entry_before_insertion(HierarchicalNSW<float>* index, const float* query, SpaceInterface<float>& space) {
    if (index->cur_element_count == 0 || index->enterpoint_node_ == (tableint)-1) {
        return (tableint)-1;
    }

    tableint currObj = index->enterpoint_node_;
    float curdist = space.get_dist_func()(query, index->getDataByInternalId(currObj), space.get_dist_func_param());

    int max_level = index->maxlevel_;
    for (int level = max_level; level > 0; level--) {
        bool changed = true;
        while (changed) {
            changed = false;
            unsigned int *data = (unsigned int *) index->get_linklist_at_level(currObj, level);
            int size = index->getListCount(data);
            tableint *datal = (tableint *) (data + 1);
            for (int j = 0; j < size; j++) {
                tableint cand = datal[j];
                float d = space.get_dist_func()(query, index->getDataByInternalId(cand), space.get_dist_func_param());
                if (d < curdist) {
                    curdist = d;
                    currObj = cand;
                    changed = true;
                }
            }
        }
    }
    return currObj;
}

int main(int argc, char** argv) {
    if (argc >= 7) {
        // Basic parsing (legacy-compatible):
        // M, nlist(legacy/ignored for shard construction), L1_ef, L1_ef_search, L0_ef, L0_ef_search
        M_GLOBAL = atoi(argv[1]);
        NLIST = atoi(argv[2]);
        EF_CONSTRUCTION_L1 = atoi(argv[3]);
        EF_SEARCH_L1 = atoi(argv[4]);
        EF_SEARCH_L1 = 200;
        EF_CONSTRUCTION_L0 = atoi(argv[5]);
        EF_SEARCH_L0 = atoi(argv[6]);
        if (argc > 7) MAX_ENTRY = atoi(argv[7]);
    }

    cout << "Settings: M=" << M_GLOBAL << ", RequestedShards=" << NLIST 
         << ", L1_ef_c=" << EF_CONSTRUCTION_L1 << ", L1_ef_s=" << EF_SEARCH_L1 
         << ", L0_ef_c=" << EF_CONSTRUCTION_L0 << ", L0_ef_s=" << EF_SEARCH_L0 
         << ", MaxEntry=" << MAX_ENTRY << endl;
    cout << "Shard construction mode: derive shard ids from explicit level=1 entry ownership (ignore RequestedShards)" << endl;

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

    // InstrumentedSpace space(dim);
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
    
    // Add points to Upper Index (sequential) and capture explicit level-1 owner used
    // to enter layer 0 at insertion time.
    std::vector<tableint> l1_insert_level1_owner(SUBSET_SIZE, (tableint)-1);
    for (size_t i = 0; i < l1_indices.size(); i++) {
        size_t idx = l1_indices[i];
        tableint level1_owner = get_level1_entry_before_insertion(upper_index, data + idx * dim, space);
        tableint internal_id = (tableint)upper_index->cur_element_count;
        upper_index->addPoint(data + idx * dim, idx);

        // If the graph did not yet have level>0 structure, fallback to self-owner.
        if (level1_owner == (tableint)-1) {
            level1_owner = internal_id;
        }
        if (internal_id < l1_insert_level1_owner.size()) {
            l1_insert_level1_owner[internal_id] = level1_owner;
        }
    }
    cout << "Upper Index built." << endl;

    // 2. Assign Shards by explicit level-1 ownership captured at insertion.
    cout << "Assigning shards by explicit level=1 ownership..." << endl;

    // Map L1 internal ID -> shard ID.
    std::vector<int> l1_to_shard(SUBSET_SIZE, -1);
    std::unordered_map<tableint, int> level1_owner_to_shard;
    int next_shard_id = 0;

    for (size_t i = 0; i < SUBSET_SIZE; i++) {
        tableint level1_owner = l1_insert_level1_owner[i];
        if (level1_owner == (tableint)-1) {
            level1_owner = (tableint)i;
        }

        auto it = level1_owner_to_shard.find(level1_owner);
        if (it == level1_owner_to_shard.end()) {
            level1_owner_to_shard[level1_owner] = next_shard_id;
            l1_to_shard[i] = next_shard_id;
            next_shard_id++;
        } else {
            l1_to_shard[i] = it->second;
        }
    }

    size_t shard_count = (size_t)next_shard_id;
    cout << "Derived shard count from explicit level=1 owners: " << shard_count << endl;

    std::vector<int> point_to_shard(num_points, -1);
    std::vector<size_t> shard_counts(shard_count, 0);
    
    // Assign ALL points (L0) based on L1 Entry Point
    #pragma omp parallel for
    for (size_t i = 0; i < num_points; i++) {
        // Find EP in L1
        tableint ep = get_greedy_ep(upper_index, data + i * dim, space);
        point_to_shard[i] = l1_to_shard[ep];
    }
    
    // Count sizes sequentially
    for (size_t i = 0; i < num_points; i++) {
        shard_counts[point_to_shard[i]]++;
    }

    // 4. Build Shards (L0)
    cout << "Building " << shard_count << " Shards (L0)..." << endl;
    std::vector<HierarchicalNSW<float>*> shards(shard_count, nullptr);
    
    for (size_t i = 0; i < shard_count; i++) {
         size_t shard_size = shard_counts[i];
         cout << "Building shard " << i << " with " << shard_size << " points..." << endl;
         // Avoid 0 size
         if (shard_size == 0) continue;
         shards[i] = new HierarchicalNSW<float>(&space, shard_size, M_GLOBAL, EF_CONSTRUCTION_L0);
         
         // Force maxlevel to 0 for these shards to ensure they are flat (only layer 0)
         shards[i]->mult_ = 0.0; // Force getRandomLevel to return 0
    }
    
    std::vector<tableint> global_internal_ids(num_points);
    
    cout << "Inserting points into shards..." << endl;
    // Flat parallel insert! Massive speedup.
    #pragma omp parallel for
    for (size_t i = 0; i < num_points; i++) {
        int s = point_to_shard[i];
        if (shards[s] != nullptr) {
            global_internal_ids[i] = shards[s]->addPoint(data + i * dim, i, 0);
        }
    }
    
    cout << "Shards built." << endl;

    // 5. Search
    cout << "Searching..." << endl;
    // space.set_count_enabled(true);
    upper_index->setEf(EF_SEARCH_L1); // Set L1 ef

    unsigned long long total_top_dist = 0;
    unsigned long long total_top_hops = 0;
    unsigned long long total_l1_dist = 0;
    unsigned long long total_l1_hops = 0;
    unsigned long long total_l0_dist = 0;
    unsigned long long total_l0_hops = 0;
    unsigned long long total_visited_shards = 0;

    auto start_time = std::chrono::high_resolution_clock::now();
    size_t hits_10 = 0;

    // // num_queries = std::min(num_queries, (size_t)300); // LIMIT FOR PROFILE
    float global_recall = 0;
    std::mutex counter_mutex;

    #pragma omp parallel for
    for (size_t i = 0; i < num_queries; i++) {
        const float* query = queries + i * dim;
        
        size_t q_top_dist = 0;
        size_t q_top_hops = 0;
        unsigned long long start_dist_counter = 0; // space.dist_count;

        // A. Search Upper Index to get L1 Candidates
        // Traverse Upper Index from Top to L1 (Greedy ef=1 for levels > 0)
        tableint currObj = upper_index->enterpoint_node_;
        float curdist = space.get_dist_func()(query, upper_index->getDataByInternalId(currObj), space.get_dist_func_param());
        // q_top_dist++; // Handled by wrapper now

        int max_level = upper_index->maxlevel_;
        // Descent to Layer 0 (L1) entry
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
                    // q_top_dist++;
                    if (d < curdist) {
                        curdist = d;
                        currObj = cand;
                        changed = true;
                        q_top_hops++;
                    }
                }
            }
        }
        unsigned long long after_top_dist = 0; // space.dist_count;
        // total_top_dist += (after_top_dist - start_dist_counter);
        total_top_hops += q_top_hops;
        
        // At Level 0 of Upper Index (L1).
        // Search with EF = EF_SEARCH_L1
        // unsigned long prev_l1_d = upper_index->metric_distance_computations; // unused w/ wrapper
        unsigned long prev_l1_h = upper_index->metric_hops;
        
        // Use <true, true> to enable bare_bone_search=true (fast) and collect_metrics=true
        auto top_candidates = upper_index->searchBaseLayerST<true, true>(currObj, query, EF_SEARCH_L1);
        
        unsigned long long after_l1_dist = 0; // space.dist_count;
        // total_l1_dist += (after_l1_dist - after_top_dist);
        
        
        unsigned long local_l1_hops = upper_index->metric_hops - prev_l1_h;
        #pragma omp atomic
        total_l1_hops += local_l1_hops;

        // Limit Candidates using Heuristic (M) and MAX_ENTRY
        upper_index->getNeighborsByHeuristic2(top_candidates, EF_SEARCH_L1);
        
        // 1. Extract candidates directly with distance
        struct EPCand { float dist; tableint id; };
        std::vector<EPCand> entry_points;
        while (!top_candidates.empty()) {
            entry_points.push_back({top_candidates.top().first, top_candidates.top().second});
            top_candidates.pop();
        }
        std::reverse(entry_points.begin(), entry_points.end()); // Now sorted ascending (closest first)

        // Identify Shards & Entry Points inside Shards
        // Map: shard_id -> {best_ep_internal, min_dist}
        struct ShardCandidate {
            int shard_id;
            tableint best_shard_ep;
            float min_dist;
        };
        std::map<int, ShardCandidate> shard_best_ep;

        for (auto ep : entry_points) {
            float dist = ep.dist;
            tableint ep_internal = ep.id;
            
            if (ep_internal >= l1_to_shard.size()) continue;
            
            int shard_id = l1_to_shard[ep_internal];
            if (shard_id < 0 || shard_id >= (int)shards.size() || !shards[shard_id]) continue;

            labeltype label = upper_index->getExternalLabel(ep_internal);
            // Check if this label exists in the shard map
            int real_shard_id = point_to_shard[label]; 
            if (real_shard_id >= 0 && real_shard_id < (int)shards.size() && shards[real_shard_id]) {
                tableint shard_ep = global_internal_ids[label];
                if (shard_best_ep.find(real_shard_id) == shard_best_ep.end()) {
                    shard_best_ep[real_shard_id] = {real_shard_id, shard_ep, dist};
                }
            }
        }

        std::vector<ShardCandidate> candidate_shards;
        for (auto& kv : shard_best_ep) {
            candidate_shards.push_back(kv.second);
        }
        
        // Sort candidate shards by their minimum entry point distance
        std::sort(candidate_shards.begin(), candidate_shards.end(), [](const ShardCandidate& a, const ShardCandidate& b){
            return a.min_dist < b.min_dist;
        });

        // Determine how many shards to visit
        size_t max_shards_to_visit = candidate_shards.size();
        if (MAX_ENTRY > 0) {
            max_shards_to_visit = std::min(max_shards_to_visit, (size_t)MAX_ENTRY);
        } else {
            // Distance-based dynamic cutoff
            float best_dist = candidate_shards.empty() ? 0 : candidate_shards[0].min_dist;
            size_t k_count = 0;
            for (auto& cs : candidate_shards) {
                // If the shard entry point distance is more than 30% further than the very best, skip it
                // Or if we already visited 5 shards, cutoff.
                if (k_count >= 10) break;
                k_count++;
            }
            max_shards_to_visit = k_count;
        }

        std::priority_queue<std::pair<float, labeltype >> merged_results;

        for (size_t k = 0; k < max_shards_to_visit; ++k) {
            int shard_id = candidate_shards[k].shard_id;
            tableint best_shard_ep = candidate_shards[k].best_shard_ep;
            
            unsigned long long before_l0_dist_cnt = 0; // space.dist_count;
            // unsigned long prev_l0_d = shards[shard_id]->metric_distance_computations; 
            unsigned long prev_l0_h = shards[shard_id]->metric_hops;

            // Search Shard ONCE with a tight ef
            auto shard_res = shards[shard_id]->searchBaseLayerST<true, true>(best_shard_ep, query, EF_SEARCH_L0);
            
            // Track L0 stats
            unsigned long long diff_d = 0;
            unsigned long diff_h = shards[shard_id]->metric_hops - prev_l0_h;
            
            // total_l0_dist += diff_d;
            
            
#pragma omp atomic
            total_l0_hops += diff_h;
            
            
#pragma omp atomic
            total_visited_shards++;

            while (!shard_res.empty()) {
                auto& item = shard_res.top();
                labeltype lbl = shards[shard_id]->getExternalLabel(item.second);
                merged_results.push({item.first, lbl}); // item.first is positive dist? 
                shard_res.pop();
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
        // A local variable to avoid race conditions on total_visited_shards etc isn't perfectly supported right here 
        // without more changes, but we will atomic update
        #pragma omp critical
        {
            
        
#pragma omp atomic
        hits_10 += hits;
            // total_visited_shards += ... (if needed) we're omitting for pure speed test
        }
    }
    
    auto end_time = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff = end_time - start_time;
    cout << "Search finished in " << diff.count() << " s" << endl;
    cout << "QPS: " << num_queries / diff.count() << endl;
    cout << "Recall@10: " << (double)hits_10 / (num_queries * 10.0) << endl;

    double avg_top_dist = (double)total_top_dist / num_queries;
    double avg_top_hops = (double)total_top_hops / num_queries;
    double avg_l1_dist = (double)total_l1_dist / num_queries;
    double avg_l1_hops = (double)total_l1_hops / num_queries;
    double avg_l0_dist = (double)total_l0_dist / num_queries;
    double avg_l0_hops = (double)total_l0_hops / num_queries;
    double avg_total_dist = avg_top_dist + avg_l1_dist + avg_l0_dist;
    double avg_total_hops = avg_top_hops + avg_l1_hops + avg_l0_hops;
    
    // Per L0 shard (average per active shard visit)
    double avg_l0_dist_per_shard = (total_visited_shards > 0) ? (double)total_l0_dist / total_visited_shards : 0;
    double avg_l0_hops_per_shard = (total_visited_shards > 0) ? (double)total_l0_hops / total_visited_shards : 0;

    cout << "--- Avg Stats Per Query ---" << endl;
    cout << "Total Dist Comps: " << avg_total_dist << endl;
    cout << "Total Hops: " << avg_total_hops << endl;
    cout << "Top-L1 Dist: " << avg_top_dist << ", Hops: " << avg_top_hops << endl;
    cout << "L1 Dist: " << avg_l1_dist << ", Hops: " << avg_l1_hops << endl;
    cout << "L0 Dist (Total): " << avg_l0_dist << ", Hops: " << avg_l0_hops << endl;
    cout << "L0 Dist (Per Shard): " << avg_l0_dist_per_shard << ", Hops: " << avg_l0_hops_per_shard << endl;

    delete upper_index;
    for(auto s : shards) delete s; 
    delete[] data;
    delete[] queries;
    delete[] gt_neighbors;

    return 0;
}
