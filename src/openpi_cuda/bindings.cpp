#include "ops.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("add", &add_cuda, "Add value to tensor (CUDA)");
    m.def("preprocess", &preprocess_images_batch_cuda, "Preprocess images (CUDA)");
}