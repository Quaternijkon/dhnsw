import sys

with open("examples/cpp/distributed_hnsw.cpp", "r") as f:
    text = f.read()

# Replace adaptive cutoff logic
old_logic = """        // Determine how many shards to visit
        size_t max_shards_to_visit = candidate_shards.size();
        if (MAX_ENTRY > 0) {
            max_shards_to_visit = std::min(max_shards_to_visit, (size_t)MAX_ENTRY);
        } else {
            // Adaptive Cutoff if no fixed limit: e.g. visit top 2 shards or shards within 20% distance margin
            max_shards_to_visit = std::min(max_shards_to_visit, (size_t)2);
        }
"""

new_logic = """        // Determine how many shards to visit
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
                if (k_count >= 5) break;
                if (k_count > 1 && cs.min_dist > best_dist * 1.4) break;
                k_count++;
            }
            max_shards_to_visit = k_count;
        }
"""
text = text.replace(old_logic, new_logic)

with open("examples/cpp/distributed_hnsw.cpp", "w") as f:
    f.write(text)

