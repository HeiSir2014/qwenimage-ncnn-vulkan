#pragma once

#include <string>

#include "net.h"

namespace qwenimage {

void register_vae_ops(ncnn::Net& net);

#if NCNN_VULKAN
void clear_vae_ops_pipeline_cache();
#endif

// Rewrites encoder/decoder param in-memory to fuse
// Normalize(channel_shared=1, scale_data_size=1, eps_mode=1, across_channel=1)
// + Scale(no bias) [+ Swish] into a single QwenVaeNormScaleSwish layer without
// altering the .bin weight stream order (1 float + C floats per fused node).
bool rewrite_qwen_vae_fused_param(std::string& param);

} // namespace qwenimage
