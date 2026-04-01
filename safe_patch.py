import re

with open("examples/cpp/distributed_hnsw_hdf5.cpp", "r", encoding="utf-8") as f:
    text = f.read()

text = text.replace("point_to_shard[i] = target_shards[0];", "// point_to_shard[i] = target_shards[0]; /* MAPPED MULTI REDUNDANCY */")

# Block 1
old_b1 = """            size_t point_id = up_tier_indices[i];
            int target_shard = point_to_shard[point_id];
            if (target_shard >= 0 && target_shard < P && shards[target_shard] != nullptr) {
                shards[target_shard]->addPoint(train_data.data.data() + point_id * dim, point_id, target_l0_build_level);
            }"""
new_b1 = """            size_t point_id = up_tier_indices[i];
            for (int target_shard : point_to_shards[point_id]) {
                if (target_shard >= 0 && target_shard < P && shards[target_shard] != nullptr) {
                    shards[target_shard]->addPoint(train_data.data.data() + point_id * dim, point_id, target_l0_build_level);
                }
            }"""
text = text.replace(old_b1, new_b1)

# Block 2
old_b2 = """            if (!is_up_tier[i]) {
                int target_shard = point_to_shard[i];
                if (target_shard >= 0 && target_shard < P && shards[target_shard] != nullptr) {
                    shards[target_shard]->addPoint(train_data.data.data() + i * dim, i, target_l0_build_level);
                }
            }"""
new_b2 = """            if (!is_up_tier[i]) {
                for (int target_shard : point_to_shards[i]) {
                    if (target_shard >= 0 && target_shard < P && shards[target_shard] != nullptr) {
                        shards[target_shard]->addPoint(train_data.data.data() + i * dim, i, target_l0_build_level);
                    }
                }
            }"""
text = text.replace(old_b2, new_b2)

with open("examples/cpp/distributed_hnsw_hdf5.cpp", "w", encoding="utf-8") as f:
    f.write(text)

print("done!")
