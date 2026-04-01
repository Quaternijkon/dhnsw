with open('examples/cpp/distributed_hnsw_hdf5.cpp', 'r') as f:
    lines = f.readlines()

new_lines = []
skip = 0
for i, line in enumerate(lines):
    if "int shard = point_to_shard[cand.second];" in line:
        indent = line[:line.find("int shard")]
        new_lines.append(indent + "for (int shard : point_to_shards[cand.second]) {\n")
        # We need to close the brace at the end of the block.
        # Let's just do a naive replace and close brace after.
        # Since the blocks are predictable:
        if "USE_MULTIPLE_ENTRY_POINTS" in lines[i+1]:
            # Block 2
            new_lines.append(lines[i+1])
            new_lines.append(lines[i+2])
            new_lines.append(lines[i+3])
            new_lines.append(lines[i+4])
            new_lines.append(lines[i+5])
            new_lines.append(lines[i+6])
            new_lines.append(lines[i+7])
            new_lines.append(indent + "}\n")
            skip = 7
        else:
            print("Unknown block format under point_to_shard[cand.second]")
            new_lines.append(line)
    elif "int shard = point_to_shard[candidates[i].second];" in line:
        indent = line[:line.find("int shard")]
        new_lines.append(indent + "for (int shard : point_to_shards[candidates[i].second]) {\n")
        # Now find the end of the `if (target_shards.empty()...)` block
        # Usually it's 10 lines
        new_lines.append(lines[i+1])
        new_lines.append(lines[i+2])
        new_lines.append(lines[i+3])
        new_lines.append(lines[i+4])
        new_lines.append(lines[i+5])
        new_lines.append(lines[i+6])
        new_lines.append(lines[i+7])
        new_lines.append(lines[i+8])
        new_lines.append(lines[i+9])
        new_lines.append(indent + "}\n")
        skip = 9
    else:
        if skip > 0:
            skip -= 1
        else:
            new_lines.append(line)

with open('examples/cpp/distributed_hnsw_hdf5.cpp', 'w') as f:
    f.writelines(new_lines)
