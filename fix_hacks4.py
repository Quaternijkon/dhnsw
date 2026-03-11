with open('examples/cpp/distributed_hnsw.cpp', 'r') as f:
    text = f.read()

# Replace heuristic cutoff: allow M_GLOBAL * 2 instead of M_GLOBAL to get slightly more candidates
text = text.replace('upper_index->getNeighborsByHeuristic2(top_candidates, M_GLOBAL);', 'upper_index->getNeighborsByHeuristic2(top_candidates, M_GLOBAL * 2);')

with open('examples/cpp/distributed_hnsw.cpp', 'w') as f:
    f.write(text)
