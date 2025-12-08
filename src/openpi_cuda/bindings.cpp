#include "ops.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("add", &add_cuda, "Add value to tensor (CUDA)");
    m.def("fused_bias_gelu", &fused_bias_gelu_cuda,
          "Fused Bias + GELU activation (CUDA)",
          py::arg("input"),
          py::arg("bias"));
}