import re

with open('hnswlib/hnswalg.h', 'r') as f:
    lines = f.readlines()

start_idx = -1
for idx, line in enumerate(lines):
    if "searchBaseLayerST(" in line and "template" not in line and "tableint ep_id" in lines[idx+1]:
        start_idx = idx - 1
        break

if start_idx == -1:
    print("Not found")
    exit(1)

for idx in range(start_idx, len(lines)):
    if "return top_candidates;" in lines[idx]:
        end_idx = idx + 2
        break

original_func = lines[start_idx:end_idx]

patched_func = []
for line in original_func:
    if "searchBaseLayerST(" in line:
        patched_func.append(line.replace("searchBaseLayerST(", "searchBaseLayerST_MultiEP("))
    elif "tableint ep_id," in line:
        patched_func.append("        const std::vector<tableint>& ep_ids,\n")
    elif "if (bare_bone_search ||" in line and "(!isMarkedDeleted(ep_id) && ((!isIdAllowed) || (*isIdAllowed)(getExternalLabel(ep_id)))))" in lines[original_func.index(line)+1]:
        break
    else:
        patched_func.append(line)

replacement_body = """        dist_t lowerBound = std::numeric_limits<dist_t>::max();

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
                
                top_candidates.emplace(dist, ep_id);
                if (!bare_bone_search && stop_condition) {
                    stop_condition->add_point_to_result(getExternalLabel(ep_id), ep_data, dist);
                }
                candidate_set.emplace(-dist, ep_id);
            } else {
                candidate_set.emplace(-lowerBound, ep_id);
            }
        }
        
        if (!top_candidates.empty()) {
            lowerBound = top_candidates.top().first;
            while (top_candidates.size() > ef) {
                top_candidates.pop();
            }
            if (!top_candidates.empty()) lowerBound = top_candidates.top().first;
        }

        while (!candidate_set.empty()) {
"""

while_start_idx = 0
for i, line in enumerate(original_func):
    if "while (!candidate_set.empty()) {" in line:
        while_start_idx = i
        break

patched_func.append(replacement_body)
patched_func.extend(original_func[while_start_idx+1:])

new_lines = lines[:start_idx] + original_func + patched_func + lines[end_idx:]

with open('hnswlib/hnswalg.h', 'w') as f:
    f.writelines(new_lines)
