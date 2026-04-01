import re

with open('examples/cpp/distributed_hnsw_hdf5.cpp', 'r') as f:
    text = f.read()

patch = """    } else if (PARTITION_METHOD == 25) {
        cout << "==== 启用 Method 25: 空前绝后的负载均衡 (Balanced KMeans) + 软裕度边界重叠 ====" << endl;
        
        std::vector<int> balanced_assignments = kmeans.predict_balanced_all(train_data.data.data(), N);
        for(size_t i=0; i<N; i++) point_to_shard[i] = balanced_assignments[i];
        
        int overlap_count = 0;
        #pragma omp parallel for reduction(+:overlap_count)
        for (size_t i = 0; i < N; i++) {
            const float* vec = train_data.data.data() + i * dim;
            float min_d = std::numeric_limits<float>::max();
            float second_min_d = std::numeric_limits<float>::max();
            int best_c = -1;
            int second_best_c = -1;
            
            for (int c = 0; c < (int)P; c++) {
                float d = kmeans.dist_sq(vec, kmeans.centroids.data() + c * dim);
                if (d < min_d) {
                    second_min_d = min_d;
                    second_best_c = best_c;
                    min_d = d;
                    best_c = c;
                } else if (d < second_min_d) {
                    second_min_d = d;
                    second_best_c = c;
                }
            }
            
            int primary = point_to_shard[i];
            int candidate = (best_c == primary) ? second_best_c : best_c;
            
            float primary_d = kmeans.dist_sq(vec, kmeans.centroids.data() + primary * dim);
            float cand_d = kmeans.dist_sq(vec, kmeans.centroids.data() + candidate * dim);
            
            // 仅仅对极其模糊的边界进行重叠 (防止膨胀率超过 1.2x)
            if (candidate != -1 && cand_d <= primary_d * 1.05f) {
                #pragma omp critical
                {
                    extra22_map[i] = candidate;
                }
                overlap_count++;
            }
        }
        cout << "平衡分配完毕，提取了 " << overlap_count << " 个结构边界点进行冗余分配增强路由。" << endl;
"""

if "PARTITION_METHOD == 25" not in text:
    text = text.replace('    } else if (PARTITION_METHOD == 23) {', patch + '\n    } else if (PARTITION_METHOD == 23) {')
    text = text.replace('if (PARTITION_METHOD == 22 || PARTITION_METHOD == 24) {', 'if (PARTITION_METHOD == 22 || PARTITION_METHOD == 24 || PARTITION_METHOD == 25) {')

with open('examples/cpp/distributed_hnsw_hdf5.cpp', 'w') as f:
    f.write(text)
