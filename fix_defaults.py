import re

with open("examples/cpp/baseline_optimal.cpp", "r") as f:
    code = f.read()

# I messed up the overriding. The previous override replaced the code with 
# `[override] PARTITION_METHOD=22` which tells the user it was hardcoded but 
# left the `if (getenv(OVERRIDE))` block intact since my regex logic didn't drop the block correctly. Wait, I did. Let me look at the code properly.
