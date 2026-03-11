import re

with open('examples/cpp/distributed_hnsw.cpp', 'r') as f:
    text = f.read()

# Restore limits and dynamic cutoffs.
# Find: if (k_count >= 10) break; and if (k_count > 1 && cs.min_dist > best_dist * 1.4) break;
text = re.sub(r'if \(k_count >= 10\) break;\s*// if \(k_count > 1 && cs.min_dist > best_dist \* 1.4\) break;',
              'if (k_count >= 2) break;\n                if (k_count > 0 && cs.min_dist > best_dist * 1.15) break;', text)

with open('examples/cpp/distributed_hnsw.cpp', 'w') as f:
    f.write(text)
