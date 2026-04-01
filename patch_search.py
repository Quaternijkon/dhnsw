import re

with open('examples/cpp/distributed_hnsw_hdf5.cpp', 'r') as f:
    text = f.read()

# Just put a progress counter
rep = """    cout << "计算 L0 到 L1 的挂载权重和归属入口点..." << endl;
    up_tier_index->setEf(100); 
    
    std::atomic<size_t> p_count(0);
    
    #pragma omp parallel for
    for (size_t i = 0; i < N; ++i) {
        size_t pc = ++p_count;
        if (pc % (N/10) == 0) {
            cout << "L0->L1 prog: " << pc/(N/10)*10 << "%" << endl;
        }"""
        
text = re.sub(
    r'    cout << "计算 L0 到 L1 的挂载权重和归属入口点\.\.\." << endl;\s+up_tier_index->setEf\(100\);.*?#pragma omp parallel for\s+for \(size_t i = 0; i < N; \+\+i\) \{',
    rep,
    text,
    flags=re.DOTALL
)

with open('examples/cpp/distributed_hnsw_hdf5.cpp', 'w') as f:
    f.write(text)
