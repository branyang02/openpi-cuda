#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include "ops.h"

// Helper: Bilinear Interpolation
template <typename scalar_t>
__device__ __forceinline__ scalar_t bilinear_sample(const scalar_t* __restrict__ input, int C,
                                                    int H, int W, int b, int c, float y, float x,
                                                    scalar_t pad_val) {
    if (y < 0 || y > H - 1 || x < 0 || x > W - 1) return pad_val;

    int x0 = floor(x);
    int y0 = floor(y);
    int x1 = x0 + 1;
    int y1 = y0 + 1;

    float dx = x - x0;
    float dy = y - y0;

    int batch_offset = b * (C * H * W);
    int channel_offset = c * (H * W);
    int base = batch_offset + channel_offset;

    auto get_val = [&](int px, int py) {
        if (px < 0 || px >= W || py < 0 || py >= H) return pad_val;
        return input[base + py * W + px];
    };

    scalar_t v00 = get_val(x0, y0);
    scalar_t v10 = get_val(x1, y0);
    scalar_t v01 = get_val(x0, y1);
    scalar_t v11 = get_val(x1, y1);

    return (1 - dx) * (1 - dy) * v00 + dx * (1 - dy) * v10 + (1 - dx) * dy * v01 + dx * dy * v11;
}

// Params layout: [crop_y, crop_x, angle, bright, cont, sat, scale, pad_h, pad_w]
template <typename scalar_t>
__global__ void preprocess_kernel(const scalar_t* __restrict__ input, scalar_t* __restrict__ output,
                                  const float* __restrict__ params,
                                  const bool* __restrict__ is_wrist,
                                  const bool* __restrict__ enable_aug, int N, int C, int H_in,
                                  int W_in, int H_out, int W_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_pixels = N * H_out * W_out;

    if (idx >= total_pixels) return;

    int w_out = idx % W_out;
    int h_out = (idx / W_out) % H_out;
    int b = idx / (W_out * H_out);

    const float* p = &params[b * 9];
    bool geometric = enable_aug[b] && !is_wrist[b];
    bool color_aug = enable_aug[b];

    // --- 1. GEOMETRIC MAPPING ---
    float u = w_out;
    float v = h_out;

    if (geometric) {
        float cx = W_out * 0.5f;
        float cy = H_out * 0.5f;

        float angle = p[2];
        float cos_a = cosf(angle);
        float sin_a = sinf(angle);

        float dx = u - cx;
        float dy = v - cy;

        // Inverse Rotate
        float r_x = dx * cos_a + dy * sin_a + cx;
        float r_y = -dx * sin_a + dy * cos_a + cy;

        // Inverse Crop
        u = r_x + p[1];
        v = r_y + p[0];
    }

    // Inverse Resize
    float scale = p[6];
    float pad_h = p[7];
    float pad_w = p[8];

    float src_x = (u - pad_w) / scale;
    float src_y = (v - pad_h) / scale;

    // --- 2. SAMPLING & COLOR ---

    // Assumption: RGB images (C=3). We unroll channels to handle saturation.
    // Python pad value is -1.0
    scalar_t r = bilinear_sample(input, C, H_in, W_in, b, 0, src_y, src_x, (scalar_t)-1.0f);
    scalar_t g = bilinear_sample(input, C, H_in, W_in, b, 1, src_y, src_x, (scalar_t)-1.0f);
    scalar_t b_val = bilinear_sample(input, C, H_in, W_in, b, 2, src_y, src_x, (scalar_t)-1.0f);

    if (color_aug) {
        // A. Convert [-1, 1] -> [0, 1]
        r = r * 0.5f + 0.5f;
        g = g * 0.5f + 0.5f;
        b_val = b_val * 0.5f + 0.5f;

        // B. Brightness
        float bright = p[3];
        r *= bright;
        g *= bright;
        b_val *= bright;

        // C. Contrast (Anchor at 0.5)
        float cont = p[4];
        r = (r - 0.5f) * cont + 0.5f;
        g = (g - 0.5f) * cont + 0.5f;
        b_val = (b_val - 0.5f) * cont + 0.5f;

        // D. Saturation
        float sat = p[5];
        // Standard Grayscale weights
        float gray = 0.299f * r + 0.587f * g + 0.114f * b_val;

        r = gray + (r - gray) * sat;
        g = gray + (g - gray) * sat;
        b_val = gray + (b_val - gray) * sat;

        // E. Clamp [0, 1]
        r = fminf(fmaxf(r, 0.0f), 1.0f);
        g = fminf(fmaxf(g, 0.0f), 1.0f);
        b_val = fminf(fmaxf(b_val, 0.0f), 1.0f);

        // F. Convert back to [-1, 1]
        r = r * 2.0f - 1.0f;
        g = g * 2.0f - 1.0f;
        b_val = b_val * 2.0f - 1.0f;
    }

    // Write output
    // Stride is [C*H*W, H*W, W, 1]
    int pixel_idx = h_out * W_out + w_out;
    int batch_offset = b * (C * H_out * W_out);

    // Channel 0
    output[batch_offset + pixel_idx] = r;
    // Channel 1
    output[batch_offset + (H_out * W_out) + pixel_idx] = g;
    // Channel 2
    output[batch_offset + (2 * H_out * W_out) + pixel_idx] = b_val;
}

torch::Tensor preprocess_images_batch_cuda(torch::Tensor input, torch::Tensor params,
                                           torch::Tensor is_wrist, torch::Tensor enable_aug,
                                           int target_h, int target_w) {
    TORCH_CHECK(input.is_cuda(), "Input must be on CUDA");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.size(1) == 3, "Input must have 3 channels (RGB) for color augmentation");

    int N = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    auto output = torch::empty({N, C, target_h, target_w}, input.options());

    int total_pixels = N * target_h * target_w;
    int threads = 256;
    int blocks = (total_pixels + threads - 1) / threads;

    AT_DISPATCH_FLOATING_TYPES(input.scalar_type(), "preprocess_kernel", ([&] {
                                   preprocess_kernel<scalar_t><<<blocks, threads>>>(
                                       input.data_ptr<scalar_t>(), output.data_ptr<scalar_t>(),
                                       params.data_ptr<float>(), is_wrist.data_ptr<bool>(),
                                       enable_aug.data_ptr<bool>(), N, C, H_in, W_in, target_h,
                                       target_w);
                                   C10_CUDA_KERNEL_LAUNCH_CHECK();
                               }));

    return output;
}