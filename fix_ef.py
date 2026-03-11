with open('examples/cpp/distributed_hnsw.cpp', 'r') as f:
    text = f.read()

# Make search loop return early for Shards!
text = text.replace('auto shard_res = shards[shard_id]->searchBaseLayerST<true, true>(best_shard_ep, query, EF_SEARCH_L0);', 
'''auto shard_res = shards[shard_id]->searchBaseLayerST<true, true>(best_shard_ep, query, EF_SEARCH_L0);
            
            // Limit extracted pairs?
''')

with open('examples/cpp/distributed_hnsw.cpp', 'w') as f:
    f.write(text)
