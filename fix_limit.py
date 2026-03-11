with open('examples/cpp/distributed_hnsw.cpp', 'r') as f:
    text = f.read()

text = text.replace('size_t max_shards_to_visit = std::min((size_t)3, candidate_shards.size());', 'size_t max_shards_to_visit = std::min((size_t)1, candidate_shards.size());')
text = text.replace('if (candidate_shards[k].min_dist > best_l1_dist * 1.3 && k >= 1) break;', 'if (candidate_shards[k].min_dist > best_l1_dist * 1.1 && k >= 1) break;')

# We also need to increase MAX_ENTRY equivalent to make L1 search better?
# Let's drop EF_SEARCH_L0 inside since we visit max 1 shard!
text = text.replace('auto shard_res = shards[shard_id]->searchBaseLayerST<true, true>(best_shard_ep, query, EF_SEARCH_L0);', 'auto shard_res = shards[shard_id]->searchBaseLayerST<true, true>(best_shard_ep, query, 30);')


with open('examples/cpp/distributed_hnsw.cpp', 'w') as f:
    f.write(text)
