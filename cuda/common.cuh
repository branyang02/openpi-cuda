#pragma once

#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

namespace openpi {
namespace cuda {

// Common CUDA utilities and helper functions

// Error checking macro
#define CUDA_CHECK(call)                                                                       \
    do {                                                                                       \
        cudaError_t error = call;                                                              \
        if (error != cudaSuccess) {                                                            \
            throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(error) + \
                                     " at " + __FILE__ + ":" + std::to_string(__LINE__));      \
        }                                                                                      \
    } while (0)

// Device function for clamping values
template <typename T>
__device__ __forceinline__ T clamp(T val, T min_val, T max_val) {
    return val < min_val ? min_val : (val > max_val ? max_val : val);
}

}  // namespace cuda
}  // namespace openpi
