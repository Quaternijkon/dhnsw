import re

with open('hnswlib/hnswalg.h', 'r') as f:
    lines = f.readlines()

start = 313
end = 453
orig = ''.join(lines[start:end+1])

multi = orig.replace('        tableint ep_id,', '        const std::vector<tableint>& ep_ids,')
multi = multi.replace('searchBaseLayerST(', 'searchBaseLayerST_MultiEP(')

init_replace = '''
        dist_t lowerBound = std::numeric_limits<dist_t>::max();
        for (tableint ep_id : ep_ids) {
            visited_array[ep_id] = visited_array_tag;
            if (bare_bone_search || 
                (!isMarkedDeleted(ep_id) && ((!isIdAllowed) || (*isIdAllowed)(getExternalLabel(ep_id))))) {
                char* ep_data = getDataByInternalId(ep_id);
                dist_t dist = fstdistfunc_(data_point, ep_data, dist_func_param_);
                if (collect_metrics) {
                    metric_distance_computations_l0++;
                    metric_distance_computations++;
                }
                if (dist < lowerBound) lowerBound = dist;
                top_candidates.emplace(dist, ep_id);
                if (!bare_bone_search && stop_condition) {
                    stop_condition->add_point_to_result(getExternalLabel(ep_id), ep_data, dist);
                }
                candidate_set.emplace(-dist, ep_id);
            } else {
                candidate_set.emplace(-std::numeric_limits<dist_t>::max(), ep_id);
            }
            
            bool flag_remove_extra = false;
            if (!bare_bone_search && stop_condition) {
                flag_remove_extra = stop_condition->should_remove_extra();
            } else {
                flag_remove_extra = top_candidates.size() > ef;
            }
            while (flag_remove_extra) {
                tableint id = top_candidates.top().second;
                dist_t t_dist = top_candidates.top().first;
                top_candidates.pop();
                if (!bare_bone_search && stop_condition) {
                    stop_condition->remove_point_from_result(getExternalLabel(id), getDataByInternalId(id), t_dist);
                    flag_remove_extra = stop_condition->should_remove_extra();
                } else {
                    flag_remove_extra = top_candidates.size() > ef;
                }
            }
            if (!top_candidates.empty())
                lowerBound = top_candidates.top().first;
        }
'''

pattern = re.compile(r'        dist_t lowerBound;\n.*?(?=        while \(!candidate_set\.empty\(\)\) {)', re.DOTALL)
multi = pattern.sub(init_replace, multi)

lines.insert(end+1, multi + '\n')

with open('hnswlib/hnswalg.h', 'w') as f:
    f.writelines(lines)
