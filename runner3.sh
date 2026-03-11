#!/bin/bash
export OMP_NUM_THREADS=8
./distributed_hnsw 32 10 200 100 200 130 0 > log4.txt 2>&1
echo "DONE" >> log4.txt
