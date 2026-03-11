with open('examples/cpp/distributed_hnsw.cpp', 'r') as f:
    text = f.read()

text = text.replace('size_t max_shards_to_visit = std::min((size_t)5, candidate_shards.size());', 'size_t max_shards_to_visit = std::min((size_t)3, candidate_shards.size());')
text = text.replace('if (candidate_shards[k].min_dist > best_l1_dist * 1.5 && k >= 2) break;', 'if (candidate_shards[k].min_dist > best_l1_dist * 1.3 && k >= 1) break;')

with open('examples/cpp/distributed_hnsw.cpp', 'w') as f:
    f.write(text)
