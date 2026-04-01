with open('examples/cpp/distributed_hnsw_hdf5.cpp', 'r') as f:
    text = f.read()

text = text.replace('''        std::vector<int> target_shards;
        std::vector<int> target_shards;''', '        std::vector<int> target_shards;')

with open('examples/cpp/distributed_hnsw_hdf5.cpp', 'w') as f:
    f.write(text)
