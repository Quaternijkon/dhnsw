import re

with open("examples/cpp/distributed_hnsw_hdf5.cpp", "r") as f:
    text = f.read()

text = re.sub(
    r"#pragma omp parallel for\s*for \(size_t i = 0; i < N; \+\+i\) \{\s*auto up_q_res = up_tier_index->searchKnn\(train_data\.data\.data\(\) \+ i \* dim, K_OVERLAP\);",
    r"""    int l0_progress = 0;
    #pragma omp parallel for
    for (size_t i = 0; i < N; ++i) {
        #pragma omp atomic
        l0_progress++;
        if (l0_progress % 50000 == 0) std::cout << "已处理挂载节点: " << l0_progress << " / " << N << "\n";
        auto up_q_res = up_tier_index->searchKnn(train_data.data.data() + i * dim, K_OVERLAP);""",
    text
)

with open("examples/cpp/distributed_hnsw_hdf5.cpp", "w") as f:
    f.write(text)

print("done progress patch")
