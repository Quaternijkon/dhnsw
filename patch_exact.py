import re

with open('examples/cpp/distributed_hnsw_hdf5.cpp', 'r') as f:
    text = f.read()

# 1. Remove the if wrap
text = text.replace(
    "    if (PARTITION_METHOD != 20 && PARTITION_METHOD != 21 && PARTITION_METHOD != 22 && PARTITION_METHOD != 23) {\n    #pragma omp parallel for",
    "    // Unified L0 Allocation\n    #pragma omp parallel for"
)

# 2. Replace the else block and close the for loop manually
target_else = """        point_to_shard[i] = target_shards[0]; // primary
        point_to_shards[i] = target_shards; // all redundancies
    }
    } else {
        // PARTITION_METHOD==20或21或22: L0已直接用KMeans分配，point_to_shard[i]已设置
        // 只需填充point_to_shards[i]（单分配，除非Method22有extra副本）
        #pragma omp parallel for
        for (size_t i = 0; i < N; ++i)
            point_to_shards[i] = {(int)point_to_shard[i]};
        // Method 22: 把extra22_map中的副本L1节点也加入第二shard
        if (PARTITION_METHOD == 22) {
            for (auto& kv : extra22_map) {
                size_t lbl = kv.first;
                int eshard = kv.second;
                point_to_shards[lbl].push_back(eshard);
            }
            cout << "  Method22副本插入: " << extra22_map.size() << " 节点加入第二shard" << endl;
        }
    }"""

rep_else = """        point_to_shard[i] = target_shards[0]; // primary
        point_to_shards[i] = target_shards; // all redundancies
        
        if (PARTITION_METHOD == 22) {
            auto it = extra22_map.find(i);
            if (it != extra22_map.end()) {
                int eshard = it->second;
                if (std::find(point_to_shards[i].begin(), point_to_shards[i].end(), eshard) == point_to_shards[i].end()) {
                    point_to_shards[i].push_back(eshard);
                }
            }
        }
    }"""

# 3. Apply routing EPS patch:
target_eps_1 = """            for (const auto& cand : candidates) {
                int shard = point_to_shard[cand.second];
                if (allowed_shards.count(shard) == 0) continue;
                if (!USE_MULTIPLE_ENTRY_POINTS) {
                    if (shard_to_eps.find(shard) == shard_to_eps.end())
                        shard_to_eps[shard].push_back(cand.second);
                } else {
                    shard_to_eps[shard].push_back(cand.second);
                }
            }"""

rep_eps_1 = """            for (const auto& cand : candidates) {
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

target_eps_2 = """            for (int c : allowed_shards) {
                if (shard_to_eps.find(c) == shard_to_eps.end() && shards[c] != nullptr) {
                    // 找这个shard里距离query最近的L1节点（通过up_tier全量候选找）
                    for (const auto& cand : candidates) {
                        if (point_to_shard[cand.second] == c) {
                            shard_to_eps[c].push_back(cand.second);
                            break;
                        }
                    }"""

rep_eps_2 = """            for (int c : allowed_shards) {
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
                    
target_eps_3 = """        } else {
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
        
rep_eps_3 = """        } else {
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

if target_else in text:
    text = text.replace(target_else, rep_else)
    print("Replaced else block")
else:
    print("Could not find else block")

if target_eps_1 in text: text = text.replace(target_eps_1, rep_eps_1); print("Replaced EPS 1")
else: print("EPS 1 fail")
if target_eps_2 in text: text = text.replace(target_eps_2, rep_eps_2); print("Replaced EPS 2")
else: print("EPS 2 fail")
if target_eps_3 in text: text = text.replace(target_eps_3, rep_eps_3); print("Replaced EPS 3")
else: print("EPS 3 fail")

with open('examples/cpp/distributed_hnsw_hdf5.cpp', 'w') as f:
    f.write(text)
