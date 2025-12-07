#pragma once
#include <torch/extension.h>

torch::Tensor add_cuda(torch::Tensor input, float value);