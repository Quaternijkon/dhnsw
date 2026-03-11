with open('examples/cpp/distributed_hnsw.cpp', 'r') as f:
    text = f.read()

# Try to speed up Shard generation without blocking?
# No, let's keep shard generation as is, it takes a bit of time but we're benchmarking search.

# Right now L1 search EF is EF_SEARCH_L1=100.
# We bounded `getNeighborsByHeuristic2(top_candidates, M_GLOBAL);` which returns `M_GLOBAL=32` L1 candidates.
# Let's change this to M=32 -> M=64 so we get better routing? No, `EF_SEARCH_L1` controls routing.

# Let's write the code to return final answers!
