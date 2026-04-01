import re
with open("examples/cpp/baseline_optimal.cpp", "r") as f:
    text = f.read()

# Fix lambda compilation error that was seen earlier: request for member ‘first’ in ‘a’, which is of non-class type ‘int’
text = re.sub(
    r"std::sort\(cnodes\.begin\(\),cnodes\.end\(\),\[\]\(auto&a,auto&b\)\{return a\.first>b\.first;\}\);",
    r"std::sort(cnodes.begin(),cnodes.end(),[](const std::pair<float, int>& a, const std::pair<float, int>& b){return a.first>b.first;});",
    text
)
with open("examples/cpp/baseline_optimal.cpp", "w") as f:
    f.write(text)
