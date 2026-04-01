import sys

def modify():
    with open('examples/cpp/distributed_hnsw_hdf5.cpp', 'r') as f:
        content = f.read()

    # Block 1: Around line 1918
    target_block1 = """                    int shard = point_to_shard[cand.second];
                    if (target_shards.empty() || target_shards.find(shard) != target_shards.end()) {
                        routing_eps[shard].emplace_back(std::make_pair(dist, cand.second));
                    }"""
    
    rep_block1 = """                    for (int shard : point_to_shards[cand.second]) {
                        if (target_shards.empty() || target_shards.find(shard) != target_shards.end()) {
                            routing_eps[shard].emplace_back(std::make_pair(dist, cand.second));
                        }
                    }"""
                    
    # Block 2: Around line 1963
    target_block2 = """                for (const auto& cand : candidates) {
                    float dist = cand.first;
                    int shard = point_to_shard[cand.second];
                    routing_eps[shard].emplace_back(std::make_pair(dist, cand.second));
                }"""
                
    rep_block2 = """                for (const auto& cand : candidates) {
                    float dist = cand.first;
                    for (int shard : point_to_shards[cand.second]) {
                        routing_eps[shard].emplace_back(std::make_pair(dist, cand.second));
                    }
                }"""
                
    if target_block1 in content:
        content = content.replace(target_block1, rep_block1)
        print("Replaced Block 1 (USE_SHARD_PRUNING == true)")
    else:
        print("Failed Block 1")

    if target_block2 in content:
        content = content.replace(target_block2, rep_block2)
        print("Replaced Block 2 (USE_SHARD_PRUNING == false)")
    else:
        print("Failed Block 2")
        
    with open('examples/cpp/distributed_hnsw_hdf5.cpp', 'w') as f:
        f.write(content)

modify()
