#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include "common.cuh"

namespace openpi {
namespace cuda {

// Device function for bilinear interpolation
__device__ float bilinear_interpolate_uint8(const uint8_t* __restrict__ input, float y, float x,
                                            int H, int W, int C, int c, bool channels_first) {
    // Clamp coordinates to valid range
    y = clamp(y, 0.0f, static_cast<float>(H - 1));
    x = clamp(x, 0.0f, static_cast<float>(W - 1));

    int y0 = static_cast<int>(floorf(y));
    int y1 = min(y0 + 1, H - 1);
    int x0 = static_cast<int>(floorf(x));
    int x1 = min(x0 + 1, W - 1);

    float wy1 = y - y0;
    float wy0 = 1.0f - wy1;
    float wx1 = x - x0;
    float wx0 = 1.0f - wx1;

    // Calculate input indices based on channel ordering
    auto get_idx = [&](int h, int w, int ch) -> int {
        if (channels_first) {
            return ch * H * W + h * W + w;
        } else {
            return h * W * C + w * C + ch;
        }
    };

    // Get the four corner values
    float v00 = static_cast<float>(input[get_idx(y0, x0, c)]);
    float v01 = static_cast<float>(input[get_idx(y0, x1, c)]);
    float v10 = static_cast<float>(input[get_idx(y1, x0, c)]);
    float v11 = static_cast<float>(input[get_idx(y1, x1, c)]);

    // Bilinear interpolation
    return wy0 * (wx0 * v00 + wx1 * v01) + wy1 * (wx0 * v10 + wx1 * v11);
}

// Main preprocessing kernel
__global__ void preprocess_image_kernel(const uint8_t* __restrict__ input,
                                        float* __restrict__ output, int H_in, int W_in, int H_out,
                                        int W_out, float resize_ratio, int pad_h0, int pad_w0,
                                        int resized_h, int resized_w, bool input_channels_first,
                                        bool output_channels_first) {
    // Calculate output position
    int out_y = blockIdx.y * blockDim.y + threadIdx.y;
    int out_x = blockIdx.x * blockDim.x + threadIdx.x;
    int out_c = blockIdx.z;

    if (out_y >= H_out || out_x >= W_out || out_c >= 3) return;

    // Map to resized image coordinates (accounting for padding)
    int resized_y = out_y - pad_h0;
    int resized_x = out_x - pad_w0;

    float output_val;

    if (resized_y < 0 || resized_y >= resized_h || resized_x < 0 || resized_x >= resized_w) {
        // Padding region: output -1.0 (black in [-1, 1] range)
        output_val = -1.0f;
    } else {
        // Map to input coordinates
        float in_y = (static_cast<float>(resized_y) + 0.5f) * resize_ratio - 0.5f;
        float in_x = (static_cast<float>(resized_x) + 0.5f) * resize_ratio - 0.5f;

        // Bilinear interpolation
        float interpolated = bilinear_interpolate_uint8(input, in_y, in_x, H_in, W_in, 3, out_c,
                                                        input_channels_first);

        // Normalize: uint8 [0, 255] -> float32 [-1, 1]
        output_val = (interpolated / 255.0f) * 2.0f - 1.0f;
    }

    // Write output (handle channel ordering)
    int out_idx;
    if (output_channels_first) {
        out_idx = out_c * H_out * W_out + out_y * W_out + out_x;
    } else {
        out_idx = out_y * W_out * 3 + out_x * 3 + out_c;
    }
    output[out_idx] = output_val;
}

// Kernel launcher
void launch_preprocess_image_kernel(const torch::Tensor& input, torch::Tensor& output, int H_in,
                                    int W_in, int H_out, int W_out, float resize_ratio, int pad_h0,
                                    int pad_w0, int resized_h, int resized_w,
                                    bool input_channels_first, bool output_channels_first) {
    const uint8_t* input_ptr = input.data_ptr<uint8_t>();
    float* output_ptr = output.data_ptr<float>();

    // Launch configuration
    const int TILE_SIZE = 16;
    dim3 block(TILE_SIZE, TILE_SIZE, 1);
    dim3 grid((W_out + TILE_SIZE - 1) / TILE_SIZE, (H_out + TILE_SIZE - 1) / TILE_SIZE,
              3  // One block per channel
    );

    preprocess_image_kernel<<<grid, block>>>(input_ptr, output_ptr, H_in, W_in, H_out, W_out,
                                             resize_ratio, pad_h0, pad_w0, resized_h, resized_w,
                                             input_channels_first, output_channels_first);

    // Check for errors
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace cuda
}  // namespace openpi
