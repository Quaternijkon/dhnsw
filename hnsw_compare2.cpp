#include "hnswlib/hnswlib.h"
#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>
#include <algorithm>
#include <cmath>

using namespace std;
using namespace hnswlib;

void load_fvecs(const std::string& filename, float*& data, size_t& num, size_t& dim) {
    std::ifstream in(filename, std::ios::binary);
    if (!in.is_open()) {
        std::cerr << "Error opening " << filename << std::endl;
        exit(1);
    }
    int d;
    in.read((char*)&d, 4);
    dim = d;
    in.seekg(0, std::ios::end);
    size_t file_size = in.tellg();
    num = file_size / ((dim + 1) * 4);
    data = new float[num * dim];
    in.seekg(0, std::ios::beg);
    for (size_t i = 0; i < num; i++) {
        in.seekg(4, std::ios::cur);
        in.read((char*)(data + i * dim), dim * 4);
    }
    in.close();
}

void load_ivecs(const std::string& filename, int*& data, size_t& num, size_t& dim) {
    std::ifstream in(filename, std::ios::binary);
    if (!in.is_open()) {
        std::cerr << "Error opening " << filename << std::endl;
        exit(1);
    }
    int d;
    in.read((char*)&d, 4);
    dim = d;
    in.seekg(0, std::ios::end);
    size_t file_size = in.tellg();
    num = file_size / ((dim + 1) * 4);
    data = new int[num * dim];
    in.seekg(0, std::ios::beg);
    for (size_t i = 0; i < num; i++) {
        in.seekg(4, std::ios::cur);
        in.read((char*)(data + i * dim), dim * 4);
    }
    in.close();
}

int main(int argc, char** argv) {
    size_t num_base, dim;
    float* data;
    load_fvecs("datasets/glove_train.fvecs", data, num_base, dim);

    size_t num_queries, q_dim;
    float* queries;
    load_fvecs("datasets/glove_test.fvecs", queries, num_queries, q_dim);

    size_t num_gt, gt_dim;
    int* gt_neighbors;
    load_ivecs("datasets/glove_neighbors.ivecs", gt_neighbors, num_gt, gt_dim);

    int M = 32;
    int ef_construction = 200;
    
    L2Space space(dim);
    HierarchicalNSW<float>* index = new HierarchicalNSW<float>(&space, num_base, M, ef_construction);
    
    auto t1 = std::chrono::high_resolution_clock::now();
    #pragma omp parallel for
    for (size_t i = 0; i < num_base; i++) {
        index->addPoint(data + i * dim, i);
    }
    auto t2 = std::chrono::high_resolution_clock::now();
    std::cout << "Built in " << std::chrono::duration_cast<std::chrono::seconds>(t2 - t1).count() << " s\n";

    index->setEf(150);

    float recall = 0;
    t1 = std::chrono::high_resolution_clock::now();
    #pragma omp parallel for reduction(+:recall)
    for (size_t i = 0; i < num_queries; i++) {
        auto result = index->searchKnn(queries + i * dim, 10);
        std::vector<int> res_labels;
        while (!result.empty()) {
            res_labels.push_back(result.top().second);
            result.pop();
        }
        int matches = 0;
        for (int j = 0; j < 10; j++) {
            if (std::find(res_labels.begin(), res_labels.end(), gt_neighbors[i * gt_dim + j]) != res_labels.end()) {
                matches++;
            }
        }
        recall += matches / 10.0f;
    }
    t2 = std::chrono::high_resolution_clock::now();
    double time = std::chrono::duration_cast<std::chrono::microseconds>(t2 - t1).count() / 1e6;
    std::cout << "Search time: " << time << " s, QPS: " << num_queries / time << "\n";
    std::cout << "Recall@10: " << recall / num_queries << "\n";

    return 0;
}
