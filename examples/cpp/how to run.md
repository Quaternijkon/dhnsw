编译及运行 example_search.cpp：

```
g++ -std=c++14 -O3 -march=native -fopenmp -I. $(pkg-config --cflags hdf5) examples/cpp/example_search.cpp -o /tmp/example_search_hdf5 $(pkg-config --libs hdf5)

/tmp/example_search_hdf5
```

编译及运行 example_search_two_stage_l0.cpp：

```
g++ -std=c++14 -O3 -march=native -fopenmp -I. $(pkg-config --cflags hdf5) examples/cpp/example_search_two_stage_l0.cpp -o /tmp/example_search_two_stage_l0_hdf5 $(pkg-config --libs hdf5)

/tmp/example_search_two_stage_l0_hdf5
```

g++ -std=c++14 -O3 -march=native -fopenmp -I. $(pkg-config --cflags hdf5) examples/cpp/distributed_hnsw_hdf5.cpp -o /tmp/distributed_hnsw_hdf5 $(pkg-config --libs hdf5)

/tmp/distributed_hnsw_hdf5