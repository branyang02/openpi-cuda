#pragma once
#include <torch/extension.h>

torch::Tensor add_cuda(torch::Tensor input, float value);
torch::Tensor preprocess_images_batch_cuda(torch::Tensor input,       // [N, C, H, W]
                                           torch::Tensor params,      // [N, 9]
                                           torch::Tensor is_wrist,    // [N]
                                           torch::Tensor enable_aug,  // [N]
                                           int target_h, int target_w);
