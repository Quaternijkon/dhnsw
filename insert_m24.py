import re

with open('examples/cpp/distributed_hnsw_hdf5.cpp', 'r') as f:
    text = f.read()

patch = """    } else if (PARTITION_METHOD == 24) {
        // 新型 L1 边界感知分区网络策略 (全量重叠)
        cout << "==== 启用 Method 24: 基于边界距离裕度重叠的 全量 弹性分区 ====" << endl;
        
        int overlap_count = 0;
        
        #pragma omp parallel for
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
            
            point_to_shard[i] = best_c;
            
            // 更激进的全局融合裕度 (例如 1.25x 或 1.30x) 可以自由调控膨胀率
            // 当这部分点在第二最近簇中足够接近时，加入副本。
            if (second_best_c != -1 && second_min_d <= min_d * 1.30f) {
                #pragma omp critical
                {
                    extra22_map[i] = second_best_c;
                    overlap_count++;
                }
            }
        }
        cout << "提取了 " << overlap_count << " 个结构边界点进行冗余分配增强路由。" << endl;
"""

text = text.replace('    } else if (PARTITION_METHOD == 23) {', patch + '\n    } else if (PARTITION_METHOD == 23) {')

# Also enable extra22_map check for 24 !
text = text.replace('if (PARTITION_METHOD == 22) {', 'if (PARTITION_METHOD == 22 || PARTITION_METHOD == 24) {')

with open('examples/cpp/distributed_hnsw_hdf5.cpp', 'w') as f:
    f.write(text)

