#include <torch/extension.h>

#include <vector>

// Forward declarations of CUDA functions
torch::Tensor cuda_add_forward(torch::Tensor input, float value);
torch::Tensor preprocess_image_cuda(torch::Tensor input, int target_h, int target_w,
                                    bool input_channels_first, bool output_channels_first);

// C++ interface
torch::Tensor add_forward(torch::Tensor input, float value) {
    return cuda_add_forward(input, value);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("add_forward", &add_forward, "Add a value to tensor (CUDA)");
    m.def("preprocess_image", &preprocess_image_cuda, "Preprocess image with CUDA",
          py::arg("input"), py::arg("target_h"), py::arg("target_w"),
          py::arg("input_channels_first"), py::arg("output_channels_first"));
}