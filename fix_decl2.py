import re
with open('examples/cpp/distributed_hnsw_hdf5.cpp', 'r') as f:
    text = f.read()

text = text.replace('    // Unified L0 Allocation\n    #pragma omp parallel for', '    std::vector<bool> is_up_tier_flag(N, false);\n    for(size_t pid : up_tier_indices) is_up_tier_flag[pid] = true;\n\n    // Unified L0 Allocation\n    #pragma omp parallel for')
text = text.replace('if (i < N) { // WAIT ', 'if (is_up_tier_flag[i]) {')

with open('examples/cpp/distributed_hnsw_hdf5.cpp', 'w') as f:
    f.write(text)

