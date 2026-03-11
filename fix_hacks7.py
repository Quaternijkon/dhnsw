import re

with open('examples/cpp/distributed_hnsw.cpp', 'r') as f:
    text = f.read()

# 1. Fix Upper Index building (make it parallel)
text = text.replace("""    // Add points to Upper Index
    for (size_t idx : l1_indices) {
        upper_index->addPoint(data + idx * dim, idx);
    }""", """    // Add points to Upper Index
    #pragma omp parallel for
    for (size_t i = 0; i < l1_indices.size(); i++) {
        size_t idx = l1_indices[i];
        upper_index->addPoint(data + idx * dim, idx);
    }""")

with open('examples/cpp/distributed_hnsw.cpp', 'w') as f:
    f.write(text)
