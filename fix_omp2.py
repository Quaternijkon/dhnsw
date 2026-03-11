import sys

with open("examples/cpp/distributed_hnsw.cpp", "r") as f:
    text = f.read()

# Fix pragma issue
text = text.replace("#pragma omp atomic", "")
text = text.replace("            total_l0_hops += diff_h;", "#pragma omp atomic\n            total_l0_hops += diff_h;")
text = text.replace("            total_visited_shards++;", "#pragma omp atomic\n            total_visited_shards++;")
text = text.replace("        total_l1_hops += (upper_index->metric_hops - prev_l1_h);", "        unsigned long local_l1_hops = upper_index->metric_hops - prev_l1_h;\n        #pragma omp atomic\n        total_l1_hops += local_l1_hops;")
text = text.replace("        hits_10 += hits;", "#pragma omp atomic\n        hits_10 += hits;")

with open("examples/cpp/distributed_hnsw.cpp", "w") as f:
    f.write(text)
print("OMP Replaced 2")
