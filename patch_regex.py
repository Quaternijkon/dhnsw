import re

with open('examples/cpp/distributed_hnsw_hdf5.cpp', 'r') as f:
    text = f.read()

# 1. Remove the if wrap
text = re.sub(
    r"\s*if \(PARTITION_METHOD != 20 && PARTITION_METHOD != 21 && PARTITION_METHOD != 22 && PARTITION_METHOD != 23\) \{\s*#pragma omp parallel for",
    r"\n    // Unified L0 Allocation\n    #pragma omp parallel for",
    text
)

# 2. End of the if block and the else block
pattern_else = re.compile(
    r"\s*\}\n\s*\} else \{\n.*?// PARTITION_METHOD==20.*?\s*#pragma omp parallel for\s*for \(size_t i = 0; i < N; \+\+i\)\s*point_to_shards\[i\] = \{\(int\)point_to_shard\[i\]\};\s*// Method 22: .*?\s*if \(PARTITION_METHOD == 22\) \{\s*for \(auto& kv : extra22_map\) \{\s*size_t lbl = kv\.first;\s*int eshard = kv\.second;\s*point_to_shards\[lbl\]\.push_back\(eshard\);\s*\}\s*cout <<.*?\s*\}\s*\}",
    re.DOTALL
)

rep_else = """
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
    
if pattern_else.search(text):
    text = pattern_else.sub(rep_else, text)
    print("Replaced else block")
else:
    print("Could not find else block via regex")

# 3. Apply routing EPS patch:
# EPS1
pattern_eps_1 = re.compile(r"int shard = point_to_shard\[cand\.second\];\s*if \(allowed_shards\.count\(shard\) == 0\) continue;\s*if \(!USE_MULTIPLE_ENTRY_POINTS\) \{\s*if \(shard_to_eps\.find\(shard\) == shard_to_eps\.end\(\)\)\s*shard_to_eps\[shard\]\.push_back\(cand\.second\);\s*\} else \{\s*shard_to_eps\[shard\]\.push_back\(cand\.second\);\s*\}")
rep_eps_1 = """for (int shard : point_to_shards[cand.second]) {
                    if (allowed_shards.count(shard) == 0) continue;
                    if (!USE_MULTIPLE_ENTRY_POINTS) {
                        if (shard_to_eps.find(shard) == shard_to_eps.end())
                            shard_to_eps[shard].push_back(cand.second);
                    } else {
                        shard_to_eps[shard].push_back(cand.second);
                    }
                }"""
if pattern_eps_1.search(text): text = pattern_eps_1.sub(rep_eps_1, text); print("Replaced EPS 1")

# EPS2
pattern_eps_2 = re.compile(r"for \(const auto& cand : candidates\) \{\s*if \(point_to_shard\[cand\.second\] == c\) \{\s*shard_to_eps\[c\]\.push_back\(cand\.second\);\s*break;\s*\}\s*\}")
rep_eps_2 = """bool found = false;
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
if pattern_eps_2.search(text): text = pattern_eps_2.sub(rep_eps_2, text); print("Replaced EPS 2")

# EPS3
pattern_eps_3 = re.compile(r"int shard = point_to_shard\[cand\.second\];\s*if \(!USE_MULTIPLE_ENTRY_POINTS\) \{\s*if \(shard_to_eps\.find\(shard\) == shard_to_eps\.end\(\)\) \{\s*shard_to_eps\[shard\]\.push_back\(cand\.second\); // [^\n]*\s*\}\s*\} else \{\s*shard_to_eps\[shard\]\.push_back\(cand\.second\); // [^\n]*\s*\}")
rep_eps_3 = """for (int shard : point_to_shards[cand.second]) {
                    if (!USE_MULTIPLE_ENTRY_POINTS) {
                        if (shard_to_eps.find(shard) == shard_to_eps.end()) {
                            shard_to_eps[shard].push_back(cand.second);
                        }
                    } else {
                        shard_to_eps[shard].push_back(cand.second);
                    }
                }"""
if pattern_eps_3.search(text): text = pattern_eps_3.sub(rep_eps_3, text); print("Replaced EPS 3")

with open('examples/cpp/distributed_hnsw_hdf5.cpp', 'w') as f:
    f.write(text)
