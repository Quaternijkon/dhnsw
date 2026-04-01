import sys

with open('examples/cpp/distributed_hnsw_hdf5.cpp', 'r') as f:
    text = f.read()

target1 = """            for (const auto& cand : candidates) {
                int shard = point_to_shard[cand.second];
                if (allowed_shards.count(shard) == 0) continue;
                if (!USE_MULTIPLE_ENTRY_POINTS) {
                    if (shard_to_eps.find(shard) == shard_to_eps.end())
                        shard_to_eps[shard].push_back(cand.second);
                } else {
                    shard_to_eps[shard].push_back(cand.second);
                }
            }"""

rep1 = """            for (const auto& cand : candidates) {
                for (int shard : point_to_shards[cand.second]) {
                    if (allowed_shards.count(shard) == 0) continue;
                    if (!USE_MULTIPLE_ENTRY_POINTS) {
                        if (shard_to_eps.find(shard) == shard_to_eps.end())
                            shard_to_eps[shard].push_back(cand.second);
                    } else {
                        shard_to_eps[shard].push_back(cand.second);
                    }
                }
            }"""

target2 = """            for (int c : allowed_shards) {
                if (shard_to_eps.find(c) == shard_to_eps.end() && shards[c] != nullptr) {
                    // 找这个shard里距离query最近的L1节点（通过up_tier全量候选找）
                    for (const auto& cand : candidates) {
                        if (point_to_shard[cand.second] == c) {
                            shard_to_eps[c].push_back(cand.second);
                            break;
                        }
                    }"""

rep2 = """            for (int c : allowed_shards) {
                if (shard_to_eps.find(c) == shard_to_eps.end() && shards[c] != nullptr) {
                    // 找这个shard里距离query最近的L1节点（通过up_tier全量候选找）
                    bool found = false;
                    for (const auto& cand : candidates) {
                        for (int shard : point_to_shards[cand.second]) {
                            if (shard == c) {
                                shard_to_eps[c].push_back(cand.second);
                                found = true;
                                break;
                            }
                        }
                        if (found) break;
                    }"""
                    
target3 = """        } else {
            for (const auto& cand : candidates) {
                int shard = point_to_shard[cand.second];
                if (!USE_MULTIPLE_ENTRY_POINTS) {
                    if (shard_to_eps.find(shard) == shard_to_eps.end()) {
                        shard_to_eps[shard].push_back(cand.second); // 只保留最近的
                    }
                } else {
                    shard_to_eps[shard].push_back(cand.second); // 保留全部
                }
            }
        }"""
        
rep3 = """        } else {
            for (const auto& cand : candidates) {
                for (int shard : point_to_shards[cand.second]) {
                    if (!USE_MULTIPLE_ENTRY_POINTS) {
                        if (shard_to_eps.find(shard) == shard_to_eps.end()) {
                            shard_to_eps[shard].push_back(cand.second); // 只保留最近的
                        }
                    } else {
                        shard_to_eps[shard].push_back(cand.second); // 保留全部
                    }
                }
            }
        }"""

if target1 in text:
    text = text.replace(target1, rep1)
    print("Replace 1 OK")
else:
    print("Replace 1 FAIL")
    
if target2 in text:
    text = text.replace(target2, rep2)
    print("Replace 2 OK")
else:
    print("Replace 2 FAIL")

if target3 in text:
    text = text.replace(target3, rep3)
    print("Replace 3 OK")
else:
    print("Replace 3 FAIL")
    
with open('examples/cpp/distributed_hnsw_hdf5.cpp', 'w') as f:
    f.write(text)

