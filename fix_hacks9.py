import re

with open('examples/cpp/distributed_hnsw.cpp', 'r') as f:
    text = f.read()

# Change defaults
text = re.sub(r'size_t EF_SEARCH_L1 = 40;', 'size_t EF_SEARCH_L1 = 200;', text)
text = re.sub(r'size_t EF_SEARCH_L0 = 100;', 'size_t EF_SEARCH_L0 = 60;', text) # Reduced L0 search

# Change heuristic and shard limitation inside search loop
text = re.sub(r'auto top_candidates = upper_index->getNeighborsByHeuristic2\(100, M_GLOBAL \* 2\);', 
              'auto top_candidates = upper_index->getNeighborsByHeuristic2(100, M_GLOBAL * 2);', text)

# Cutoff logic in distributed_hnsw.cpp:
# if (k_count >= 2) break;
# if (k_count > 0 && cs.min_dist > best_dist * 1.15) break;

text = re.sub(r'if \(k_count >= 2\) break;', 'if (k_count >= 3) break;', text)

with open('examples/cpp/distributed_hnsw.cpp', 'w') as f:
    f.write(text)
