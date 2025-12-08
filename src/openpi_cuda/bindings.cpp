#include "ops.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("add", &add_cuda, "Add value to tensor (CUDA)");
    m.def("fused_bias_gelu", &fused_bias_gelu_cuda,
          "Fused Bias + GELU activation (CUDA)",
          py::arg("input"),
          py::arg("bias"));
    m.def("fused_add_layernorm", &fused_add_layernorm_cuda,
          "Fused Residual Add + LayerNorm (CUDA)",
          py::arg("x"),
          py::arg("residual"),
          py::arg("gamma"),
          py::arg("beta"),
          py::arg("eps") = 1e-6);
}