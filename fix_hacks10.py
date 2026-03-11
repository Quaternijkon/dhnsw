import re

with open('examples/cpp/distributed_hnsw.cpp', 'r') as f:
    text = f.read()

text = re.sub(r'size_t EF_SEARCH_L0 = 60;', 'size_t EF_SEARCH_L0 = 150;', text)

text = re.sub(r'if \(k_count >= 3\) break;\n\s*if \(k_count > 0 && cs.min_dist > best_dist \* 1.15\) break;', 
              'if (k_count >= 10) break;', text)

with open('examples/cpp/distributed_hnsw.cpp', 'w') as f:
    f.write(text)
