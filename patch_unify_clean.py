import re

with open("examples/cpp/distributed_hnsw_hdf5.cpp", "r", encoding="utf-8") as f:
    text = f.read()

# I want to remove the strict if/else wrapping the ALLOCATION_METHOD section
text = re.sub(
    r"if \(PARTITION_METHOD != 20 && PARTITION_METHOD != 21 && PARTITION_METHOD != 22 && PARTITION_METHOD != 23\) \{\s*#pragma omp parallel for",
    r"// Unified L0 Allocation\n    #pragma omp parallel for",
    text
)

# And replace the exact `else` block at the end
old_else_block = """        // point_to_shard[i] = target_shards[0]; /* MAPPED MULTI REDUNDANCY */ // primary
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

new_else_block = """        // point_to_shard[i] = target_shards[0]; /* MAPPED MULTI REDUNDANCY */ // primary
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

text = text.replace(old_else_block, new_else_block)

with open("examples/cpp/distributed_hnsw_hdf5.cpp", "w", encoding="utf-8") as f:
    f.write(text)
print("done")
