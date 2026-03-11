with open('examples/cpp/distributed_hnsw.cpp', 'r') as f:
    text = f.read()

text = text.replace('// if (candidate_shards[k].min_dist > best_l1_dist * 1.4 && k >= 1) break;', 'if (candidate_shards[k].min_dist > best_l1_dist * 1.5 && k >= 2) break;')

with open('examples/cpp/distributed_hnsw.cpp', 'w') as f:
    f.write(text)
