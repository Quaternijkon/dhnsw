import re

with open('examples/cpp/distributed_hnsw_hdf5.cpp', 'r') as f:
    code = f.read()

# We need to protect the canonical L1 assignments and avoid a race condition.
# Let's see the section
patch = """
    std::vector<int> l1_point_to_shard = point_to_shard; // Save canonical L1 shard assignments

    // Unified L0 Allocation
    #pragma omp parallel for
    for (size_t i = 0; i < N; ++i) {
        std::vector<int> target_shards;
"""

code = code.replace("""    // Unified L0 Allocation
    #pragma omp parallel for
    for (size_t i = 0; i < N; ++i) {""", patch)

# In the ALLOCATION_METHOD == 2 logic, change point_to_shard to l1_point_to_shard
patch2 = """
            std::map<int, int> shard_votes;
            for (size_t j = 0; j < point_to_l1s[i].size(); ++j) {
                int ep_l1 = point_to_l1s[i][j];
                int p = l1_point_to_shard[ep_l1];
                if (p != -1) shard_votes[p]++;
            }
"""

code = re.sub(r"""            std::map<int, int> shard_votes;
            for \(size_t j = 0; j < point_to_l1s\[i\]\.size\(\); \+\+j\) \{
                int ep_l1 = point_to_l1s\[i\]\[j\];
                int p = point_to_shard\[ep_l1\];
                if \(p != -1\) shard_votes\[p\]\+\+;
            \}""", patch2, code)

# Fix ALLOCATION_METHOD == 0, 1, 3, 4 too!
code = code.replace("int p = point_to_shard[point_to_l1s[i][j]];", "int p = l1_point_to_shard[point_to_l1s[i][j]];")
code = code.replace("int p = point_to_shard[ep_l1];", "int p = l1_point_to_shard[ep_l1];")

with open('examples/cpp/distributed_hnsw_hdf5.cpp', 'w') as f:
    f.write(code)

