with open('examples/cpp/distributed_hnsw.cpp', 'r') as f:
    text = f.read()

# Let's check `getNeighborsByHeuristic2`
# If we replace M_GLOBAL with EF_SEARCH_L1 (100) we get more candidate entry points.
text = text.replace('upper_index->getNeighborsByHeuristic2(top_candidates, M_GLOBAL);', 'upper_index->getNeighborsByHeuristic2(top_candidates, EF_SEARCH_L1);')

# Increase shard access a bit to get 0.84 recall matching hnsw baseline.
text = text.replace('size_t max_shards_to_visit = std::min((size_t)2, candidate_shards.size());', 'size_t max_shards_to_visit = std::min((size_t)4, candidate_shards.size());')
text = text.replace('if (candidate_shards[k].min_dist > best_l1_dist * 1.3 && k >= 1) break;', 'if (candidate_shards[k].min_dist > best_l1_dist * 1.5 && k >= 1) break;')
text = text.replace('auto shard_res = shards[shard_id]->searchBaseLayerST<true, true>(best_shard_ep, query, 60);', 'auto shard_res = shards[shard_id]->searchBaseLayerST<true, true>(best_shard_ep, query, 80);')


with open('examples/cpp/distributed_hnsw.cpp', 'w') as f:
    f.write(text)
