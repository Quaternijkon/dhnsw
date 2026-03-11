#!/bin/bash
export OMP_NUM_THREADS=8
./distributed_hnsw 32 10 200 100 200 150 0 > log10.txt 2>&1
echo "DONE" >> log10.txt
