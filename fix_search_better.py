with open('examples/cpp/distributed_hnsw.cpp', 'r') as f:
    text = f.read()

# Restore original search parameters
text = text.replace('size_t max_shards_to_visit = std::min((size_t)1, candidate_shards.size());', 'size_t max_shards_to_visit = std::min((size_t)2, candidate_shards.size());')
text = text.replace('if (candidate_shards[k].min_dist > best_l1_dist * 1.1 && k >= 1) break;', 'if (candidate_shards[k].min_dist > best_l1_dist * 1.3 && k >= 1) break;')
text = text.replace('auto shard_res = shards[shard_id]->searchBaseLayerST<true, true>(best_shard_ep, query, 30);', 'auto shard_res = shards[shard_id]->searchBaseLayerST<true, true>(best_shard_ep, query, 60);')

with open('examples/cpp/distributed_hnsw.cpp', 'w') as f:
    f.write(text)
