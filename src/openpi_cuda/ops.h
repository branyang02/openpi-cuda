#pragma once
#include <torch/extension.h>

torch::Tensor add_cuda(torch::Tensor input, float value);

torch::Tensor fused_bias_gelu_cuda(torch::Tensor input, torch::Tensor bias);