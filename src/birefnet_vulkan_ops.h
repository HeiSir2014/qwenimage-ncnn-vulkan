#pragma once

#include "net.h"

namespace qwenimage {

// Registers custom Vulkan GPU layers for BiRefNet_dynamic:
// - MatMul (batched 2D/3D/4D shared-memory tiled GEMM, eliminates 96 GPU<->CPU round-trips in Swin backbone)
// - ExpandDims (zero-copy VkMat metadata reshape for 3D->4D attn_mask unsqueeze)
// - DeformableConv2D (2-pass GPU deformable im2col + shared-memory tiled GEMM, eliminates 20 GPU<->CPU round-trips in decoder)
void register_birefnet_backbone_vulkan_ops(ncnn::Net& net);
void register_birefnet_decoder_vulkan_ops(ncnn::Net& net);

} // namespace qwenimage
