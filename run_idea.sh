#!/bin/bash
set -e

# Params
M=32
NLIST=10
EF_C_L1=200
EF_S_L1=100
EF_C_L0=200
EF_S_L0=100
MAX_ENTRY=0  # 0 means unlimited

# Prepare Data
if [ ! -f "datasets/glove_train.fvecs" ]; then
    echo "Converting HDF5 to Fvecs..."
    python3 datasets/convert_data.py
fi

# Compile
echo "Compiling..."
g++ -O3 -g -fno-omit-frame-pointer -std=c++14 -pthread -fopenmp -I./ examples/cpp/distributed_hnsw.cpp -o distributed_hnsw

# Run
# echo "Running..."
export CUDA_VISIBLE_DEVICES=2
./distributed_hnsw $M $NLIST $EF_C_L1 $EF_S_L1 $EF_C_L0 $EF_S_L0 $MAX_ENTRY
