// Weight-only quantized Gemm custom layer (Q8_0 / Q4_1, group_size=32) for ncnn Vulkan.

#pragma once

#include <cstdint>

#include "layer.h"
#include "net.h"

namespace qwenimage {

class QuantGemm : public ncnn::Layer
{
public:
    QuantGemm();

    int load_param(const ncnn::ParamDict& pd) override;
    int load_model(const ncnn::ModelBin& mb) override;
    int forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs, const ncnn::Option& opt) const override;

#if NCNN_VULKAN
    int create_pipeline(const ncnn::Option& opt) override;
    int destroy_pipeline(const ncnn::Option& opt) override;
    int upload_model(ncnn::VkTransfer& cmd, const ncnn::Option& opt) override;
    int forward(const std::vector<ncnn::VkMat>& bottom_blobs, std::vector<ncnn::VkMat>& top_blobs, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override;
#endif

private:
    int forward_cpu_single(const ncnn::Mat& bottom_blob, ncnn::Mat& top_blob, const ncnn::Option& opt) const;

    int qtype_;
    int N_;
    int K_;
    int group_size_;
    int fuse_swiglu_;

    ncnn::Mat qdata_;
    ncnn::Mat scales_;
    ncnn::Mat sub_scales_;
    ncnn::Mat smooth_inv_s_;

#if NCNN_VULKAN
    ncnn::VkMat qdata_vk_;
    ncnn::VkMat scales_vk_;
    ncnn::VkMat sub_scales_vk_;
    ncnn::VkMat smooth_inv_s_vk_;
    ncnn::VkMat calib_max_vk_;
    ncnn::Pipeline* pipeline_;
    ncnn::Pipeline* pipeline_pack4_;
    ncnn::Pipeline* pipeline_quant_act_;
    ncnn::Pipeline* pipeline_quant_act_pack4_;
    ncnn::Pipeline* pipeline_calib_;
    ncnn::Pipeline* pipeline_calib_pack4_;
    bool use_coopmat_;
    bool use_w8a8_int8_;
    bool use_w4a8_int8_;
    bool has_smooth_;
    bool smooth_is_identity_;
    uint64_t smooth_hash_;
    bool calib_enabled_;
#endif
};

void register_quant_gemm_layer(ncnn::Net& net);
#if NCNN_VULKAN
void clear_quant_gemm_pipeline_cache();
#endif

} // namespace qwenimage
