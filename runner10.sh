#!/bin/bash
export OMP_NUM_THREADS=8
make clean
make
./distributed_hnsw
