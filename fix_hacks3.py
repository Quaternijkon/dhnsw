with open('examples/cpp/distributed_hnsw.cpp', 'r') as f:
    text = f.read()

# Try to speed up L0 without sacrificing much recall by decreasing EF L0 but visiting slightly more shards
text = text.replace('size_t max_shards_to_visit = std::min((size_t)4, candidate_shards.size());', 'size_t max_shards_to_visit = std::min((size_t)5, candidate_shards.size());')
text = text.replace('if (candidate_shards[k].min_dist > best_l1_dist * 1.5 && k >= 1) break;', 'if (candidate_shards[k].min_dist > best_l1_dist * 1.8 && k >= 1) break;')
text = text.replace('auto shard_res = shards[shard_id]->searchBaseLayerST<true, true>(best_shard_ep, query, 80);', 'auto shard_res = shards[shard_id]->searchBaseLayerST<true, true>(best_shard_ep, query, 140);')

with open('examples/cpp/distributed_hnsw.cpp', 'w') as f:
    f.write(text)
