import sys

with open("examples/cpp/distributed_hnsw.cpp", "r") as f:
    text = f.read()

old_logic = """            while (!shard_res.empty()) {
                auto& item = shard_res.top();
                labeltype lbl = shards[shard_id]->getExternalLabel(item.second);
                merged_results.push({item.first, lbl});
                shard_res.pop();
            }"""

new_logic = """            while (!shard_res.empty()) {
                auto item = shard_res.top();
                shard_res.pop();
                
                // Keep only top 10 in merged_results (which is a max-heap of distances)
                if (merged_results.size() < 10) {
                    labeltype lbl = shards[shard_id]->getExternalLabel(item.second);
                    merged_results.push({item.first, lbl});
                } else if (item.first < merged_results.top().first) {
                    labeltype lbl = shards[shard_id]->getExternalLabel(item.second);
                    merged_results.pop();
                    merged_results.push({item.first, lbl});
                }
            }"""

text = text.replace(old_logic, new_logic)

with open("examples/cpp/distributed_hnsw.cpp", "w") as f:
    f.write(text)

