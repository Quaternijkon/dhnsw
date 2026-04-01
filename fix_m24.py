import re

with open('examples/cpp/distributed_hnsw_hdf5.cpp', 'r') as f:
    text = f.read()

patch = """
    } else if (PARTITION_METHOD == 24) {
        // 新型 L1 边界感知分区网络策略
        cout << "==== 启用 Method 24: 基于边界距离裕度重叠的 L1 弹性分区 ====" << endl;
        #pragma omp parallel for
        for (size_t i = 0; i < N; i++) {
            point_to_shard[i] = (int)kmeans.predict(train_data.data.data() + i * dim);
        }
        
        size_t L1_SIZE = up_tier_index->cur_element_count;
        int overlap_count = 0;
        
        #pragma omp parallel for
        for (size_t i = 0; i < L1_SIZE; i++) {
            labeltype label = up_tier_index->getExternalLabel(i);
            const float* vec = train_data.data.data() + label * dim;
            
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
            
            point_to_shard[label] = best_c;
            
            // 更激进的边界扩张：1.4x 距离裕度
            if (second_best_c != -1 && second_min_d <= min_d * 1.40f) {
                #pragma omp critical
                {
                    extra22_map[label] = second_best_c;
                    overlap_count++;
                }
            }
        }
        cout << "提取了 " << overlap_count << " 个结构边界点进行冗余分配增强路由。" << endl;
"""

text = re.sub(r"    \} else if \(PARTITION_METHOD == 24\) \{.*?(?=    \} else if \(PARTITION_METHOD == 23\) \{)", patch, text, flags=re.DOTALL)

with open('examples/cpp/distributed_hnsw_hdf5.cpp', 'w') as f:
    f.write(text)
