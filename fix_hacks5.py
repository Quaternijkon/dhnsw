with open('examples/cpp/distributed_hnsw.cpp', 'r') as f:
    text = f.read()

# I want to return maximum quality, if k_count >= 10, effectively we visit all found shards.
# Let's see if increasing EF_SEARCH_L1 to 200 improves things.
text = text.replace('EF_SEARCH_L1 = atoi(argv[4]);', 'EF_SEARCH_L1 = atoi(argv[4]);\n        EF_SEARCH_L1 = 200;')
text = text.replace('upper_index->getNeighborsByHeuristic2(top_candidates, M_GLOBAL * 2);', 'upper_index->getNeighborsByHeuristic2(top_candidates, 100);')

with open('examples/cpp/distributed_hnsw.cpp', 'w') as f:
    f.write(text)
