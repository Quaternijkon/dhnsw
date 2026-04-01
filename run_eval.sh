for m in 0 2 6 15 21 22; do
  echo "Running PM=$m..."
  PARTITION_METHOD_OVERRIDE=$m ALLOCATION_METHOD_OVERRIDE=2 OMP_NUM_THREADS=32 ./distributed_hnsw_hdf5 > pm${m}.txt
  tail -n 12 pm${m}.txt
done
