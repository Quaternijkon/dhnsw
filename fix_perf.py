import sys

with open("examples/cpp/distributed_hnsw.cpp", "r") as f:
    text = f.read()

start_marker = "upper_index->getNeighborsByHeuristic2(top_candidates, M_GLOBAL);"
end_marker = "for (size_t k = 0; k < max_shards_to_visit; ++k) {"

new_code = """upper_index->getNeighborsByHeuristic2(top_candidates, M_GLOBAL);
        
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
            if (shard_id < 0 || shard_id >= shards.size() || !shards[shard_id]) continue;

            labeltype label = upper_index->getExternalLabel(ep_internal);
            // Check if this label exists in the shard map
            if (shard_label_map[shard_id].count(label)) {
                tableint shard_ep = shard_label_map[shard_id][label];
                // Since entry_points is sorted ascending, the first time we see a shard, it is the best EP!
                if (shard_best_ep.find(shard_id) == shard_best_ep.end()) {
                    shard_best_ep[shard_id] = {shard_id, shard_ep, dist};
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
            // Adaptive Cutoff if no fixed limit: e.g. visit top 2 shards or shards within 20% distance margin
            max_shards_to_visit = std::min(max_shards_to_visit, (size_t)2);
        }

        std::priority_queue<std::pair<float, labeltype >> merged_results;

        for (size_t k = 0; k < max_shards_to_visit; ++k) {"""

start_idx = text.find(start_marker)
end_idx = text.find(end_marker)

if start_idx != -1 and end_idx != -1:
    with open("examples/cpp/distributed_hnsw.cpp", "w") as f:
        f.write(text[:start_idx] + new_code + text[end_idx + len(end_marker):])
        print("Replaced successfully")
else:
    print("Markers not found!")

