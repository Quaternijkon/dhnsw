import re

with open('examples/cpp/distributed_hnsw_hdf5.cpp', 'r') as f:
    text = f.read()

rep = """    #pragma omp parallel for
    for (size_t i = 0; i < N; ++i) {
        if (i % 10000 == 0) {
            #pragma omp critical
            std::cout << "Thread " << omp_get_thread_num() << " processing i=" << i << std::endl;
        }"""
        
text = re.sub(
    r"#pragma omp parallel for\s+for \(size_t i = 0; i < N; \+\+i\) \{",
    rep,
    text,
    flags=re.DOTALL
)

with open('examples/cpp/distributed_hnsw_hdf5.cpp', 'w') as f:
    f.write(text)

