import re

with open('examples/cpp/distributed_hnsw.cpp', 'r') as f:
    text = f.read()

text = re.sub(r'std::vector<std::vector<size_t>> shard_points\(NLIST\);.*cout << "Shards built\." << endl;',
    '''std::vector<int> point_to_shard(num_points);
    std::vector<size_t> shard_counts(NLIST, 0);
    
    // Assign ALL points (L0) based on L1 Entry Point
    #pragma omp parallel for
    for (size_t i = 0; i < num_points; i++) {
        tableint ep = get_greedy_ep(upper_index, data + i * dim, space);
        point_to_shard[i] = l1_to_shard[ep];
    }
    
    // Count sizes sequentially
    for (size_t i = 0; i < num_points; i++) {
        shard_counts[point_to_shard[i]]++;
    }

    // 4. Build Shards (L0)
    cout << "Building " << NLIST << " Shards (L0)..." << endl;
    std::vector<HierarchicalNSW<float>*> shards(NLIST);
    
    for (size_t i = 0; i < NLIST; i++) {
         size_t shard_size = shard_counts[i];
         cout << "Building shard " << i << " with " << shard_size << " points..." << endl;
         if (shard_size == 0) continue;
         shards[i] = new HierarchicalNSW<float>(&space, shard_size, M_GLOBAL, EF_CONSTRUCTION_L0);
         shards[i]->mult_ = 0.0;
    }
    
    std::vector<tableint> global_internal_ids(num_points);
    cout << "Inserting points into shards..." << endl;
    // Flat parallel insert! Massive speedup.
    #pragma omp parallel for
    for (size_t i = 0; i < num_points; i++) {
        int s = point_to_shard[i];
        if (shards[s] != nullptr) {
            global_internal_ids[i] = shards[s]->addPoint(data + i * dim, i, 0);
        }
    }
    cout << "Shards built." << endl;''', text, flags=re.DOTALL)


text = re.sub(r'if \(shard_label_map\[shard_id\]\.count\(label\)\).*shard_best_ep\[shard_id\] = \{shard_id, shard_ep, dist\};\s*\}\s*\}',
    '''int real_shard_id = point_to_shard[label]; 
              if (real_shard_id >= 0 && real_shard_id < NLIST && shards[real_shard_id]) {
                  tableint shard_ep = global_internal_ids[label];
                  if (shard_best_ep.find(real_shard_id) == shard_best_ep.end()) {
                      shard_best_ep[real_shard_id] = {real_shard_id, shard_ep, dist};
                  }
              }''', text, flags=re.DOTALL)

with open('examples/cpp/distributed_hnsw.cpp', 'w') as f:
    f.write(text)
print("done")
