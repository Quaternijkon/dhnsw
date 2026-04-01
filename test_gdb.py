import subprocess
import time
import os
import signal

p = subprocess.Popen(["gdb", "-q", "./distributed_hnsw_hdf5"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
p.stdin.write("set environment PARTITION_METHOD_OVERRIDE=0\n")
p.stdin.write("set environment ALLOCATION_METHOD_OVERRIDE=2\n")
p.stdin.write("run\n")
p.stdin.flush()
time.sleep(4)
p.send_signal(signal.SIGINT)
time.sleep(1)
p.stdin.write("thread apply all bt\n")
p.stdin.flush()
time.sleep(2)
p.stdin.write("quit\n")
p.stdin.flush()
out, _ = p.communicate()
with open("gdb_out.txt", "w") as f:
    f.write(out)
print("Done")
