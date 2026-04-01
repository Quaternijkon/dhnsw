import re

with open("examples/cpp/distributed_hnsw_hdf5.cpp", "r") as f:
    text = f.read()

# 1. Fix the ALLOCATION_METHOD == 2 bug where it overrides L1 ground truth.
# Wait, actually, previously we had:
# // point_to_shard[i] = target_shards[0]; // DON'T OVERWRITE L1 GROUND TRUTH
text = text.replace(
    "point_to_shard[i] = target_shards[0];",
    "// point_to_shard[i] = target_shards[0];"
)

# 2. In ENABLE_HNSW_L0_MULTI_ENTRY_INSERTION branches (both USE_L2_KMEANS and the else branch),
# we need to change L0 insertion to iterate `point_to_shards`.
# Let's just use regex to target the exact addPoint calls!

# For SUBSET_SIZE up_tier points:
text = re.sub(
    r"int target_shard = point_to_shard\[point_id\];\s+if \(target_shard >= 0 && target_shard < P && shards\[target_shard\] != nullptr\) \{\s+shards\[target_shard\]->addPoint\(([^,]+, point_id, target_l0_build_level)\);\s+\}",
    r"for (int target_shard : point_to_shards[point_id]) {\n                if (target_shard >= 0 && target_shard < P && shards[target_shard] != nullptr) {\n                    shards[target_shard]->addPoint(\1);\n                }\n            }",
    text
)

# For N remaining points in the L2_KMEANS block and else block:
text = re.sub(
    r"int target_shard = point_to_shard\[i\];\s+if \(target_shard >= 0 && target_shard < P && shards\[target_shard\] != nullptr\) \{\s+shards\[target_shard\]->addPoint\(([^,]+, i, target_l0_build_level)\);\s+\}",
    r"for (int target_shard : point_to_shards[i]) {\n                    if (target_shard >= 0 && target_shard < P && shards[target_shard] != nullptr) {\n                        shards[target_shard]->addPoint(\1);\n                    }\n                }",
    text
)

# For NAIVE_HNSW_BUILD branch:
text = re.sub(
    r"int target_shard = point_to_shard\[i\];\s+if \(target_shard >= 0 && target_shard < P && shards\[target_shard\] != nullptr\) \{\s+shards\[target_shard\]->addPoint\(([^,]+, i)\);\s+\}",
    r"for (int target_shard : point_to_shards[i]) {\n                if (target_shard >= 0 && target_shard < P && shards[target_shard] != nullptr) {\n                    shards[target_shard]->addPoint(\1);\n                }\n            }",
    text
)

# 3. For Query Routing:
# "int shard = point_to_shard[cand.second];"
# There are multiple places.
text = text.replace(
"""            for (const auto& cand : candidates) {
                int shard = point_to_shard[cand.second];
                if (allowed_shards.count(shard) == 0) continue;
                if (!USE_MULTIPLE_ENTRY_POINTS) {
                    if (shard_to_eps.find(shard) == shard_to_eps.end())
                        shard_to_eps[shard].push_back(cand.second);
                } else {
                    if (shard_to_eps[shard].size() < MULTIPLE_ENTRY_POINTS_COUNT)
                        shard_to_eps[shard].push_back(cand.second);
                }
            }""",
"""            for (const auto& cand : candidates) {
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
)

text = text.replace(
"""                    for (const auto& cand : candidates) {
                        if (point_to_shard[cand.second] == c) {
                            shard_to_eps[c].push_back(cand.second);
                            break;
                        }
                    }""",
"""                    for (const auto& cand : candidates) {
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
)

text = text.replace(
"""                        for (size_t u = 0; u < up_tier_index->cur_element_count; u++) {
                            labeltype lbl = up_tier_index->getExternalLabel(u);
                            if (point_to_shard[lbl] == c) {
                                shard_to_eps[c].push_back(lbl);
                                break;
                            }
                        }""",
"""                        for (size_t u = 0; u < up_tier_index->cur_element_count; u++) {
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
                        }"""
)

text = text.replace(
"""        } else {
            for (const auto& cand : candidates) {
                int shard = point_to_shard[cand.second];
                if (!USE_MULTIPLE_ENTRY_POINTS) {
                    if (shard_to_eps.find(shard) == shard_to_eps.end()) {
                        shard_to_eps[shard].push_back(cand.second); // 只保留最近的
                    }
                } else {
                    shard_to_eps[shard].push_back(cand.second); // 保留全部
                }
            }""",
"""        } else {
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
            }"""
)

with open("examples/cpp/distributed_hnsw_hdf5.cpp", "w", encoding="utf-8") as f:
    f.write(text)

