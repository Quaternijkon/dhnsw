import subprocess
import time

p = subprocess.Popen(["./distributed_hnsw_hdf5"])
time.sleep(15)
if p.poll() is None:
    print("Process still running after 15 seconds")
    p.terminate()
else:
    print("Process finished")
