import re

with open("examples/cpp/distributed_hnsw_hdf5.cpp", "r") as f:
    content = f.read()

# Pattern for up_tier (L1) points injection
from_pat_1 = r"""        #pragma omp parallel for
        for \(size_t i = 0; i < SUBSET_SIZE; \+\+i\) \{
            size_t point_id = up_tier_indices\[i\];
            int target_shard = point_to_shard\[point_id\];
            if \(target_shard >= 0 && target_shard < P && shards\[target_shard\] != nullptr\) \{
                shards\[target_shard\]->addPoint\(train_data\.data\.data\(\) \+ point_id \* dim, point_id, target_l0_build_level\);
            \}
        \}"""

to_pat_1 = """        #pragma omp parallel for
        for (size_t i = 0; i < SUBSET_SIZE; ++i) {
            size_t point_id = up_tier_indices[i];
            for (int target_shard : point_to_shards[point_id]) {
                if (target_shard >= 0 && target_shard < P && shards[target_shard] != nullptr) {
                    shards[target_shard]->addPoint(train_data.data.data() + point_id * dim, point_id, target_l0_build_level);
                }
            }
        }"""

# Pattern for remaining L0 points injection
from_pat_2 = r"""        #pragma omp parallel for
        for \(size_t i = 0; i < N; \+\+i\) \{
            if \(\!is_up_tier\[i\]\) \{
                int target_shard = point_to_shard\[i\];
                if \(target_shard >= 0 && target_shard < P && shards\[target_shard\] != nullptr\) \{
                    shards\[target_shard\]->addPoint\(train_data\.data\.data\(\) \+ i \* dim, i, target_l0_build_level\);
                \}
            \}
        \}"""

to_pat_2 = """        #pragma omp parallel for
        for (size_t i = 0; i < N; ++i) {
            if (!is_up_tier[i]) {
                for (int target_shard : point_to_shards[i]) {
                    if (target_shard >= 0 && target_shard < P && shards[target_shard] != nullptr) {
                        shards[target_shard]->addPoint(train_data.data.data() + i * dim, i, target_l0_build_level);
                    }
                }
            }
        }"""

content = re.sub(from_pat_1, to_pat_1, content)
content = re.sub(from_pat_2, to_pat_2, content)

with open("examples/cpp/distributed_hnsw_hdf5.cpp", "w") as f:
    f.write(content)
