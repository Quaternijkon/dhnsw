import re

with open("examples/cpp/distributed_hnsw_hdf5.cpp", "r", encoding="utf-8") as f:
    text = f.read()

# Query block 1
old_q1 = """            for (const auto& cand : candidates) {
                int shard = point_to_shard[cand.second];
                if (allowed_shards.count(shard) == 0) continue;
                if (!USE_MULTIPLE_ENTRY_POINTS) {
                    if (shard_to_eps.find(shard) == shard_to_eps.end())
                        shard_to_eps[shard].push_back(cand.second);
                } else {
                    if (shard_to_eps[shard].size() < MULTIPLE_ENTRY_POINTS_COUNT)
                        shard_to_eps[shard].push_back(cand.second);
                }
            }"""
new_q1 = """            for (const auto& cand : candidates) {
                for (int shard : point_to_shards[cand.second]) {
                    if (allowed_shards.count(shard) == 0) continue;
                    if (!USE_MULTIPLE_ENTRY_POINTS) {
                        if (shard_to_eps.find(shard) == shard_to_eps.end())
                            shard_to_eps[shard].push_back(cand.second);
                    } else {
                        if (shard_to_eps[shard].size() < MULTIPLE_ENTRY_POINTS_COUNT)
                            shard_to_eps[shard].push_back(cand.second);
                    }
                }
            }"""
text = text.replace(old_q1, new_q1)

# Query block fallback Step 3
old_q2 = """                    // 找这个shard里距离query最近的L1节点（通过up_tier全量候选找）
                    for (const auto& cand : candidates) {
                        if (point_to_shard[cand.second] == c) {
                            shard_to_eps[c].push_back(cand.second);
                            break;
                        }
                    }"""
new_q2 = """                    // 找这个shard里距离query最近的L1节点（通过up_tier全量候选找）
                    for (const auto& cand : candidates) {
                        bool found = false;
                        for (int cand_shard : point_to_shards[cand.second]) {
                            if (cand_shard == c) {
                                shard_to_eps[c].push_back(cand.second);
                                found = true;
                                break;
                            }
                        }
                        if (found) break;
                    }"""
text = text.replace(old_q2, new_q2)

old_q3 = """                    // 如果up_tier里也没有，用shard内任意一个L1骨干
                    if (shard_to_eps.find(c) == shard_to_eps.end()) {
                        for (size_t u = 0; u < up_tier_index->cur_element_count; u++) {
                            labeltype lbl = up_tier_index->getExternalLabel(u);
                            if (point_to_shard[lbl] == c) {
                                shard_to_eps[c].push_back(lbl);
                                break;
                            }
                        }
                    }"""
new_q3 = """                    // 如果up_tier里也没有，用shard内任意一个L1骨干
                    if (shard_to_eps.find(c) == shard_to_eps.end()) {
                        for (size_t u = 0; u < up_tier_index->cur_element_count; u++) {
                            labeltype lbl = up_tier_index->getExternalLabel(u);
                            bool found = false;
                            for (int lbl_shard : point_to_shards[lbl]) {
                                if (lbl_shard == c) {
                                    shard_to_eps[c].push_back(lbl);
                                    found = true;
                                    break;
                                }
                            }
                            if (found) break;
                        }
                    }"""
text = text.replace(old_q3, new_q3)

old_q4 = """        } else {
            for (const auto& cand : candidates) {
                int shard = point_to_shard[cand.second];
                if (!USE_MULTIPLE_ENTRY_POINTS) {
                    if (shard_to_eps.find(shard) == shard_to_eps.end()) {
                        shard_to_eps[shard].push_back(cand.second); // 只保留最近的
                    }
                } else {
                    if (shard_to_eps[shard].size() < MULTIPLE_ENTRY_POINTS_COUNT) {
                        shard_to_eps[shard].push_back(cand.second);
                    }
                }
            }
        }"""
new_q4 = """        } else {
            for (const auto& cand : candidates) {
                for (int shard : point_to_shards[cand.second]) {
                    if (!USE_MULTIPLE_ENTRY_POINTS) {
                        if (shard_to_eps.find(shard) == shard_to_eps.end()) {
                            shard_to_eps[shard].push_back(cand.second); // 只保留最近的
                        }
                    } else {
                        if (shard_to_eps[shard].size() < MULTIPLE_ENTRY_POINTS_COUNT) {
                            shard_to_eps[shard].push_back(cand.second);
                        }
                    }
                }
            }
        }"""
text = text.replace(old_q4, new_q4)

with open("examples/cpp/distributed_hnsw_hdf5.cpp", "w", encoding="utf-8") as f:
    f.write(text)

print("done!")
