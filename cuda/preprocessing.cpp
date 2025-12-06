#include <torch/extension.h>

#include <vector>

// Forward declaration of CUDA kernel launcher
namespace openpi {
namespace cuda {
void launch_preprocess_image_kernel(const torch::Tensor& input, torch::Tensor& output, int H_in,
                                    int W_in, int H_out, int W_out, float resize_ratio, int pad_h0,
                                    int pad_w0, int resized_h, int resized_w,
                                    bool input_channels_first, bool output_channels_first);
}
}  // namespace openpi

torch::Tensor preprocess_image_cuda(torch::Tensor input,  // [H, W, 3] or [3, H, W] uint8
                                    int target_h, int target_w, bool input_channels_first,
                                    bool output_channels_first) {
    // Validation
    TORCH_CHECK(input.is_cuda(), "Input must be CUDA tensor");
    TORCH_CHECK(input.dtype() == torch::kUInt8, "Input must be uint8");
    TORCH_CHECK(input.dim() == 3, "Input must be 3D");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");

    // Get dimensions
    int H_in, W_in;
    if (input_channels_first) {
        TORCH_CHECK(input.size(0) == 3, "Expected 3 channels");
        H_in = input.size(1);
        W_in = input.size(2);
    } else {
        H_in = input.size(0);
        W_in = input.size(1);
        TORCH_CHECK(input.size(2) == 3, "Expected 3 channels");
    }

    // Calculate resize parameters (match PyTorch logic)
    float ratio =
        std::max(static_cast<float>(W_in) / target_w, static_cast<float>(H_in) / target_h);
    int resized_h = static_cast<int>(H_in / ratio);
    int resized_w = static_cast<int>(W_in / ratio);

    // Calculate padding
    int pad_h0 = (target_h - resized_h) / 2;
    int pad_w0 = (target_w - resized_w) / 2;

    // Allocate output
    torch::Tensor output;
    if (output_channels_first) {
        output = torch::empty({3, target_h, target_w},
                              torch::TensorOptions().dtype(torch::kFloat32).device(input.device()));
    } else {
        output = torch::empty({target_h, target_w, 3},
                              torch::TensorOptions().dtype(torch::kFloat32).device(input.device()));
    }

    // Launch kernel
    openpi::cuda::launch_preprocess_image_kernel(input, output, H_in, W_in, target_h, target_w,
                                                 ratio, pad_h0, pad_w0, resized_h, resized_w,
                                                 input_channels_first, output_channels_first);

    return output;
}
