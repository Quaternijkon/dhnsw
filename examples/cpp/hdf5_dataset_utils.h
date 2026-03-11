#pragma once

#if __has_include(<hdf5.h>)
#include <hdf5.h>
#elif __has_include(<hdf5/serial/hdf5.h>)
#include <hdf5/serial/hdf5.h>
#else
#error "HDF5 headers not found. Install libhdf5-dev or add HDF5 include path."
#endif

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

struct Dataset2DFloat {
    std::vector<float> data;
    size_t rows = 0;
    size_t cols = 0;
};

struct Dataset2DInt {
    std::vector<int> data;
    size_t rows = 0;
    size_t cols = 0;
};

inline Dataset2DFloat loadHdf5Float2D(const std::string& hdf5_path, const std::string& dataset_name) {
    hid_t file = H5Fopen(hdf5_path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (file < 0) {
        throw std::runtime_error("Failed to open HDF5 file: " + hdf5_path);
    }

    hid_t dataset = H5Dopen2(file, dataset_name.c_str(), H5P_DEFAULT);
    if (dataset < 0) {
        H5Fclose(file);
        throw std::runtime_error("Failed to open dataset: " + dataset_name);
    }

    hid_t space = H5Dget_space(dataset);
    int rank = H5Sget_simple_extent_ndims(space);
    if (rank != 2) {
        H5Sclose(space);
        H5Dclose(dataset);
        H5Fclose(file);
        throw std::runtime_error("Dataset is not 2D: " + dataset_name);
    }

    hsize_t dims[2] = {0, 0};
    H5Sget_simple_extent_dims(space, dims, nullptr);

    Dataset2DFloat out;
    out.rows = static_cast<size_t>(dims[0]);
    out.cols = static_cast<size_t>(dims[1]);
    out.data.resize(out.rows * out.cols);

    herr_t status = H5Dread(dataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, out.data.data());
    H5Sclose(space);
    H5Dclose(dataset);
    H5Fclose(file);

    if (status < 0) {
        throw std::runtime_error("Failed to read float dataset: " + dataset_name);
    }

    return out;
}

inline Dataset2DInt loadHdf5Int2D(const std::string& hdf5_path, const std::string& dataset_name) {
    hid_t file = H5Fopen(hdf5_path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (file < 0) {
        throw std::runtime_error("Failed to open HDF5 file: " + hdf5_path);
    }

    hid_t dataset = H5Dopen2(file, dataset_name.c_str(), H5P_DEFAULT);
    if (dataset < 0) {
        H5Fclose(file);
        throw std::runtime_error("Failed to open dataset: " + dataset_name);
    }

    hid_t space = H5Dget_space(dataset);
    int rank = H5Sget_simple_extent_ndims(space);
    if (rank != 2) {
        H5Sclose(space);
        H5Dclose(dataset);
        H5Fclose(file);
        throw std::runtime_error("Dataset is not 2D: " + dataset_name);
    }

    hsize_t dims[2] = {0, 0};
    H5Sget_simple_extent_dims(space, dims, nullptr);

    Dataset2DInt out;
    out.rows = static_cast<size_t>(dims[0]);
    out.cols = static_cast<size_t>(dims[1]);
    out.data.resize(out.rows * out.cols);

    herr_t status = H5Dread(dataset, H5T_NATIVE_INT, H5S_ALL, H5S_ALL, H5P_DEFAULT, out.data.data());
    H5Sclose(space);
    H5Dclose(dataset);
    H5Fclose(file);

    if (status < 0) {
        throw std::runtime_error("Failed to read int dataset: " + dataset_name);
    }

    return out;
}

inline void normalizeRowsL2(std::vector<float>& data, size_t rows, size_t cols) {
    for (size_t r = 0; r < rows; ++r) {
        float* row = data.data() + r * cols;
        double norm_sq = 0.0;
        for (size_t c = 0; c < cols; ++c) {
            norm_sq += static_cast<double>(row[c]) * static_cast<double>(row[c]);
        }
        double norm = std::sqrt(norm_sq);
        if (norm <= 0.0) {
            continue;
        }
        float inv = static_cast<float>(1.0 / norm);
        for (size_t c = 0; c < cols; ++c) {
            row[c] *= inv;
        }
    }
}
