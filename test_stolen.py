import re

with open('examples/cpp/distributed_hnsw_hdf5.cpp', 'r') as f:
    text = f.read()

patch = """    } else if (PARTITION_METHOD == 25) {
        cout << "==== 启用 Method 25: 极致平衡分片 (Balanced KMeans) ====" << endl;
        std::vector<int> balanced_assignments = kmeans.predict_balanced_all(train_data.data.data(), N);
        
        int stolen_count = 0;
        #pragma omp parallel for reduction(+:stolen_count)
        for(size_t i=0; i<N; i++) {
            point_to_shard[i] = balanced_assignments[i];
            int best_c = kmeans.predict(train_data.data.data() + i * dim);
            if (best_c != balanced_assignments[i]) {
                #pragma omp critical
                {
                    extra22_map[i] = best_c; // Add true centroid as overlap!
                    stolen_count++;
                }
            }
        }
        cout << "提取了 " << stolen_count << " 个被平衡调度强行搬离的节点进行冗余补偿" << endl;
"""

text = re.sub(r'    \} else if \(PARTITION_METHOD == 25\) \{.*?(?=    \} else if \(PARTITION_METHOD == 23\) \{)', patch + '\n', text, flags=re.DOTALL)

with open('examples/cpp/distributed_hnsw_hdf5.cpp', 'w') as f:
    f.write(text)

