// Weight-only quantized Gemm custom layer (Q8_0 / Q4_1, group_size=32) for ncnn Vulkan.

#pragma once

#include "layer.h"
#include "net.h"

namespace qwenimage {

class QuantGemm : public ncnn::Layer
{
public:
    QuantGemm();

    int load_param(const ncnn::ParamDict& pd) override;
    int load_model(const ncnn::ModelBin& mb) override;
    int forward(const ncnn::Mat& bottom_blob, ncnn::Mat& top_blob, const ncnn::Option& opt) const override;

#if NCNN_VULKAN
    int create_pipeline(const ncnn::Option& opt) override;
    int destroy_pipeline(const ncnn::Option& opt) override;
    int upload_model(ncnn::VkTransfer& cmd, const ncnn::Option& opt) override;
    int forward(const ncnn::VkMat& bottom_blob, ncnn::VkMat& top_blob, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override;
#endif

private:
    int qtype_;
    int N_;
    int K_;
    int group_size_;

    ncnn::Mat qdata_;
    ncnn::Mat scales_;

#if NCNN_VULKAN
    ncnn::VkMat qdata_vk_;
    ncnn::VkMat scales_vk_;
    ncnn::Pipeline* pipeline_;
    ncnn::Pipeline* pipeline_pack4_;
    bool use_coopmat_;
#endif
};

void register_quant_gemm_layer(ncnn::Net& net);

} // namespace qwenimage
