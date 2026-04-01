import re

with open('examples/cpp/distributed_hnsw_hdf5.cpp', 'r') as f:
    text = f.read()

patch = """
        point_to_shard[i] = target_shards[0]; // primary
        point_to_shards[i] = target_shards; // all redundancies
        
        // 【关键修复】如果是 L1 骨干点，强制保证它必须属于其原本被划分的分片！
        // 因为 L1 节点用于路由，如果不属于自己原定的 shard，会导致该 shard 缺失入口点！
        if (is_up_tier[i]) {
            int original_shard = l1_point_to_shard[i];
            if (std::find(point_to_shards[i].begin(), point_to_shards[i].end(), original_shard) == point_to_shards[i].end()) {
                point_to_shards[i].push_back(original_shard);
            }
            point_to_shard[i] = original_shard; // primary 必须也恢复过来
        }
"""

text = text.replace("""        point_to_shard[i] = target_shards[0]; // primary
        point_to_shards[i] = target_shards; // all redundancies""", patch)

with open('examples/cpp/distributed_hnsw_hdf5.cpp', 'w') as f:
    f.write(text)

