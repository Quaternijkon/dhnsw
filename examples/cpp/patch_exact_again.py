with open("../../hnswlib/hnswalg.h", "r") as f:
    lines = f.readlines()

new_func = """
    template <bool bare_bone_search = true, bool collect_metrics = false>
    std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst>
    searchBaseLayerST_MultiEP(
        const std::vector<tableint>& ep_ids,
        const void *data_point,
        size_t ef,
        BaseFilterFunctor* isIdAllowed = nullptr,
        BaseSearchStopCondition<dist_t>* stop_condition = nullptr, long* local_l0_hops_counter = nullptr) const {
        VisitedList *vl = visited_list_pool_->getFreeVisitedList();
        vl_type *visited_array = vl->mass;
        vl_type visited_array_tag = vl->curV;

        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_candidates;
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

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

        while (!candidate_set.empty()) {
            std::pair<dist_t, tableint> current_node_pair = candidate_set.top();
            dist_t candidate_dist = -current_node_pair.first;

            bool flag_stop_search;
            if (bare_bone_search) {
                flag_stop_search = candidate_dist > lowerBound;
            } else {
                if (stop_condition) {
                    flag_stop_search = stop_condition->should_stop_search(candidate_dist, lowerBound);
                } else {
                    flag_stop_search = candidate_dist > lowerBound && top_candidates.size() == ef;
                }
            }
            if (flag_stop_search) {
                break;
            }
            candidate_set.pop();

            tableint current_node_id = current_node_pair.second;
            int *data = (int *) get_linklist0(current_node_id);
            size_t size = getListCount((linklistsizeint*)data);
            if (collect_metrics) {
                metric_hops++;
                metric_hops_l0++;
                if (local_l0_hops_counter) (*local_l0_hops_counter)++;
            }

#ifdef USE_SSE
            _mm_prefetch((char *) (visited_array + *(data + 1)), _MM_HINT_T0);
            _mm_prefetch((char *) (visited_array + *(data + 1) + 64), _MM_HINT_T0);
            _mm_prefetch(data_level0_memory_ + (*(data + 1)) * size_data_per_element_ + offsetData_, _MM_HINT_T0);
            _mm_prefetch((char *) (data + 2), _MM_HINT_T0);
#endif

            for (size_t j = 1; j <= size; j++) {
                int candidate_id = *(data + j);
#ifdef USE_SSE
                _mm_prefetch((char *) (visited_array + *(data + j + 1)), _MM_HINT_T0);
                _mm_prefetch(data_level0_memory_ + (*(data + j + 1)) * size_data_per_element_ + offsetData_, _MM_HINT_T0);
#endif
                if (!(visited_array[candidate_id] == visited_array_tag)) {
                    visited_array[candidate_id] = visited_array_tag;

                    char *currObj1 = (getDataByInternalId(candidate_id));
                    dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
                    if (collect_metrics) {
                        metric_distance_computations_l0++;
                        metric_distance_computations++;
                    }

                    bool flag_consider_candidate;
                    if (!bare_bone_search && stop_condition) {
                        flag_consider_candidate = stop_condition->should_consider_candidate(dist, lowerBound);
                    } else {
                        flag_consider_candidate = top_candidates.size() < ef || lowerBound > dist;
                    }

                    if (flag_consider_candidate) {
                        candidate_set.emplace(-dist, candidate_id);
#ifdef USE_SSE
                        _mm_prefetch(data_level0_memory_ + candidate_set.top().second * size_data_per_element_ + offsetLevel0_, _MM_HINT_T0);
#endif

                        if (bare_bone_search || 
                            (!isMarkedDeleted(candidate_id) && ((!isIdAllowed) || (*isIdAllowed)(getExternalLabel(candidate_id))))) {
                            top_candidates.emplace(dist, candidate_id);
                            if (!bare_bone_search && stop_condition) {
                                stop_condition->add_point_to_result(getExternalLabel(candidate_id), currObj1, dist);
                            }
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
                }
            }
        }

        visited_list_pool_->releaseVisitedList(vl);
        return top_candidates;
    }
"""

index = -1
for i in range(len(lines)):
    if "visited_list_pool_->releaseVisitedList(vl);" in lines[i] and "return top_candidates;" in lines[i+1] and "}" in lines[i+2]:
        print("Found line:", i)
        index = i + 2
        break

if index != -1:
    lines.insert(index + 1, new_func + "\n")
    with open("../../hnswlib/hnswalg.h", "w") as f:
        f.writelines(lines)
    print("Patched successfully")
else:
    print("Could not find the insertion point.")
