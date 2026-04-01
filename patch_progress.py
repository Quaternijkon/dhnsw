import sys

with open('examples/cpp/distributed_hnsw_hdf5.cpp', 'r') as f:
    text = f.read()

target = """    cout << "计算 L0 到 L1 的挂载权重和归属入口点..." << endl;
    up_tier_index->setEf(100); // 更精确地寻找入口点，避免L0->L1误挂载
    
    #pragma omp parallel for
    for (size_t i = 0; i < N; ++i) {"""

rep = """    cout << "计算 L0 到 L1 的挂载权重和归属入口点..." << endl;
    up_tier_index->setEf(100); 
    
    std::atomic<size_t> progress_l0(0);
    size_t tenth_l0 = N / 10;
    
    #pragma omp parallel for
    for (size_t i = 0; i < N; ++i) {
        size_t p = ++progress_l0;
        if (p % tenth_l0 == 0) {
            cout << "Progress L0->L1: " << (p / tenth_l0) * 10 << "%" << endl;
        }"""

if target in text:
    text = text.replace(target, rep)
    print("Patched!")
else:
    print("Not found!")

with open('examples/cpp/distributed_hnsw_hdf5.cpp', 'w') as f:
    f.write(text)
