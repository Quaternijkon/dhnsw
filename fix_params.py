import re
with open("examples/cpp/baseline_optimal.cpp", "r") as f:
    text = f.read()

# Hardcode parameters properly
text = re.sub(
    r"int PARTITION_METHOD = 0;\s*if\s*\(const char\* pm_env = std::getenv\(\"PARTITION_METHOD_OVERRIDE\"\)\)\s*\{[^\}]+\}",
    "int PARTITION_METHOD = 22;",
    text
)
text = re.sub(
    r"int ALLOCATION_METHOD = 0;\s*if\s*\(const char\* pm_env = std::getenv\(\"ALLOCATION_METHOD_OVERRIDE\"\)\)\s*\{[^\}]+\}",
    "int ALLOCATION_METHOD = 2;",
    text
)

# And now EF factors
text = re.sub(r"size_t EF_SEARCH_UP = 100;", "size_t EF_SEARCH_UP = 160;", text)
text = re.sub(r"size_t EF_SEARCH_DOWN = 40;", "size_t EF_SEARCH_DOWN = 60;", text)

with open("examples/cpp/baseline_optimal.cpp", "w") as f:
    f.write(text)
