// qwen-image implemented with ncnn library

#pragma once
#include <array>
#include <memory>
#include <vector>
#include "allocator.h"
#include "models.h"

#if NCNN_VULKAN
#include "gpu.h"
#endif

namespace qwenimage {
struct TransformerImageShape
{
    int height = 0;
    int width = 0;
};

class QwenTransformer
{
public:
    QwenTransformer(const QwenModelSet& models, const RuntimeConfig& config, int text_tokens, int image_tokens)
        : models_(models), config_(config), text_tokens_(text_tokens), image_tokens_(image_tokens), prefix_tokens_(0), prefix_ready_(false), edit_ready_(false) {}

    static bool make_rope(int text_tokens, int valid_text_tokens, int latent_height, int latent_width, ncnn::Mat& cos, ncnn::Mat& sin);
    static bool make_attention_mask(int text_tokens, int valid_text_tokens, int image_tokens, ncnn::Mat& mask);
    bool prepare_text_to_image(const ncnn::Mat& text, const ncnn::Mat& cos, const ncnn::Mat& sin, const ncnn::Mat& mask, float first_timestep, const ncnn::Mat& control_context = ncnn::Mat());
    bool run(const ncnn::Mat& latents, float timestep, ncnn::Mat& noise);

    // prepare the fixed image layout once before the denoising loop
    bool prepare_edit(const ncnn::Mat& condition_latents, const ncnn::Mat& text, const std::vector<unsigned char>& text_image_slots, const std::vector<TransformerImageShape>& image_shapes, float first_timestep, const ncnn::Mat& control_context = ncnn::Mat());
    bool run_edit(const ncnn::Mat& latents, float timestep, ncnn::Mat& noise);

    void configure_step_cache(int total_steps);
    void reset_step_cache();
    int step_cache_skipped() const { return teacache_skipped_; }
    float step_cache_threshold() const { return teacache_thresh_; }

private:
    struct BlockBlobs
    {
        int residual = -1;
        int normalized = -1;
        int modulation[4] = {-1, -1, -1, -1};
        int cos_q = -1;
        int cos_k = -1;
        int sin_q = -1;
        int sin_k = -1;
        int mask = -1;
        int output = -1;
        int cache_k_in = -1;
        int cache_v_in = -1;
        int cache_k_out = -1;
        int cache_v_out = -1;
    };

    struct ControlBlobs
    {
        int before_input = -1;
        int base_input = -1;
        int add_before_output = -1;
        int after_input[16];
        int add_output[16];
        ControlBlobs() { for (int i = 0; i < 16; i++) after_input[i] = add_output[i] = -1; }
    };

    struct ControlNetBlobs
    {
        int image_input = -1;
        int image_output = -1;
        int before_input = -1;
        int before_output = -1;
        int rope_cos = -1;
        int rope_sin = -1;
        int mask = -1;
        int hidden[16];
        int modulation[16][4];
        int output[16];
        int after_output[16];
        int cache_k_in[16];
        int cache_v_in[16];
        int cache_k_out[16];
        int cache_v_out[16];
        ControlNetBlobs()
        {
            for (int i = 0; i < 16; i++)
            {
                hidden[i] = output[i] = after_output[i] = -1;
                cache_k_in[i] = cache_v_in[i] = cache_k_out[i] = cache_v_out[i] = -1;
                for (int j = 0; j < 4; j++) modulation[i][j] = -1;
            }
        }
    };

#if NCNN_VULKAN
    struct CacheLayout
    {
        int w = 0;
        int h = 0;
        int c = 0;
        size_t cstep = 0;
        bool quantized_int8 = false;
        bool per_channel = false;
    };

    static bool download_cache(const ncnn::VkMat& source, ncnn::Mat& data, CacheLayout& layout, ncnn::VkCompute& cmd, const ncnn::Option& opt);
    static bool upload_cache(const ncnn::Mat& data, const CacheLayout& layout, ncnn::VkMat& cache, ncnn::VkCompute& cmd, const ncnn::Option& opt);
    bool ensure_kv_int8_pipelines(const ncnn::VulkanDevice* vkdev, const ncnn::Option& opt);
    bool quantize_cache_vulkan(const ncnn::VkMat& source, bool per_channel, ncnn::VkMat& q_vk, ncnn::VkMat& scale_vk, CacheLayout& layout, ncnn::VkCompute& cmd, ncnn::VkAllocator* alloc);
    bool dequantize_cache_vulkan(const ncnn::VkMat& q_vk, const ncnn::VkMat& scale_vk, const CacheLayout& layout, ncnn::VkMat& dst_bf16, ncnn::VkCompute& cmd, ncnn::VkAllocator* alloc);
    bool ensure_teacache_pipelines(const ncnn::VulkanDevice* vkdev, const ncnn::Option& opt);
    bool teacache_rel_l1_vulkan(const ncnn::VkMat& cur, const ncnn::VkMat& prev, float& out_rel_l1, const ncnn::VulkanDevice* vkdev, const ncnn::Option& opt);
    bool teacache_sub_vulkan(const ncnn::VkMat& a, const ncnn::VkMat& b, ncnn::VkMat& out, ncnn::VkCompute& cmd, ncnn::VkAllocator* alloc);
    bool teacache_synth_vulkan(const ncnn::VkMat& b0, const ncnn::VkMat& prev_res, const ncnn::VkMat& prev2_res, float taylor_coef, ncnn::VkMat& out, ncnn::VkCompute& cmd, ncnn::VkAllocator* alloc);
#endif

    struct LayerCache
    {
        ncnn::Mat key;
        ncnn::Mat value;
#if NCNN_VULKAN
        ncnn::Mat key_scale;
        ncnn::Mat value_scale;
        ncnn::VkMat key_vk;
        ncnn::VkMat value_vk;
        ncnn::VkMat key_scale_vk;
        ncnn::VkMat value_scale_vk;
        CacheLayout key_layout;
        CacheLayout value_layout;
#endif
    };

    bool initialize_block_blobs();
    bool project_text(const ncnn::Mat& text, ncnn::Mat& projected, int output_type = 1) const;
    bool project_latents(const ncnn::Mat& latents, ncnn::Mat& projected, int output_type = 1) const;
#if NCNN_VULKAN
    bool project_latents_vulkan(const ncnn::Mat& latents, ncnn::VkMat& projected) const;
#endif
    bool run_time_condition(float timestep, ncnn::Mat& modulation, ncnn::Mat& temb) const;
    bool prepare_prefix(const ncnn::Mat& hidden, const ncnn::Mat& modulation, const ncnn::Mat& cos, const ncnn::Mat& sin, const ncnn::Mat& mask);
    bool run_blocks_cpu(ncnn::Mat hidden, const std::array<ncnn::Mat, 4>& modulation, const ncnn::Mat& cos, const ncnn::Mat& sin, const ncnn::Mat& mask, bool prefill, ncnn::Mat& output);
#if NCNN_VULKAN
    bool run_blocks_vulkan(ncnn::VkMat hidden, const std::array<ncnn::Mat, 4>& modulation, const ncnn::Mat& cos, const ncnn::Mat& sin, const ncnn::Mat& mask, bool prefill, ncnn::VkMat& output);
#endif
    bool run_target(const ncnn::Mat& latents, float timestep, ncnn::Mat& noise);
    bool prepare_controlnet(const ncnn::Mat& control_context, const ncnn::Mat& prefix_hidden, const ncnn::Mat& modulation, const ncnn::Mat& prefix_cos, const ncnn::Mat& prefix_sin, const ncnn::Mat& prefix_mask);
    bool run_control_target(const ncnn::Mat& latents, const ncnn::Mat& timestep_modulation, const ncnn::Mat& temb, ncnn::Mat& noise);
    bool run_control_net_block_cpu(int block, const ncnn::Mat& hidden, const std::array<ncnn::Mat, 4>& modulation, const ncnn::Mat& cos, const ncnn::Mat& sin, const ncnn::Mat& mask, bool prefill, ncnn::Mat& output, ncnn::Mat& hint);
    bool run_control_blocks_cpu(const ncnn::Mat& hidden, const ncnn::Mat& control_before, const std::array<ncnn::Mat, 4>& modulation, const ncnn::Mat& cos, const ncnn::Mat& sin, const ncnn::Mat& mask, bool prefill, ncnn::Mat& output);
#if NCNN_VULKAN
    bool run_control_net_block_vulkan(int block, const ncnn::VkMat& hidden, const std::array<ncnn::VkMat, 4>& modulation, const ncnn::VkMat& cos, const ncnn::VkMat& sin, const ncnn::VkMat& mask, bool prefill, const ncnn::Option& cache_opt, ncnn::VkMat& output, ncnn::VkMat& hint);
    bool run_control_blocks_vulkan(const ncnn::VkMat& hidden, const ncnn::VkMat& control_before, const std::array<ncnn::VkMat, 4>& modulation, const ncnn::VkMat& cos, const ncnn::VkMat& sin, const ncnn::VkMat& mask, bool prefill, ncnn::VkMat& output);
    bool upload_control_static();
#endif

    const QwenModelSet& models_;
    const RuntimeConfig& config_;
    int text_tokens_;
    int image_tokens_;
    int prefix_tokens_;
    bool prefix_ready_;
    bool edit_ready_;
    bool control_ready_ = false;
    int joint_tokens_ = 0;
    int target_row_begin_ = 0;
    ncnn::Mat control_before_target_;
    ControlBlobs control_blobs_;
    ControlNetBlobs control_net_blobs_;
    ncnn::Mat target_cos_;
    ncnn::Mat target_sin_;
    ncnn::Mat target_mask_;
    std::array<BlockBlobs, 32> block_blobs_;
    std::unique_ptr<ncnn::PoolAllocator> prefix_kvcache_allocator_;
    std::unique_ptr<ncnn::PoolAllocator> decode_kvcache_allocator_;
#if NCNN_VULKAN
    std::unique_ptr<ncnn::VkBlobAllocator> prefix_kvcache_vkallocator_;
    std::unique_ptr<ncnn::VkBlobAllocator> decode_kvcache_vkallocator_;
    std::unique_ptr<ncnn::VkBlobAllocator> prefetch_blob_vkallocator_;
    std::unique_ptr<ncnn::VkStagingAllocator> prefetch_staging_vkallocator_;
    std::unique_ptr<ncnn::VkBlobAllocator> teacache_vkallocator_;
    std::unique_ptr<ncnn::Pipeline> kv_quant_pipeline_;
    std::unique_ptr<ncnn::Pipeline> kv_dequant_pipeline_;
    std::unique_ptr<ncnn::Pipeline> kv_key_quant_pipeline_;
    std::unique_ptr<ncnn::Pipeline> kv_key_dequant_pipeline_;
    std::unique_ptr<ncnn::Pipeline> tc_l1_p1_pipeline_;
    std::unique_ptr<ncnn::Pipeline> tc_l1_p4_pipeline_;
    std::unique_ptr<ncnn::Pipeline> tc_sub_p1_pipeline_;
    std::unique_ptr<ncnn::Pipeline> tc_sub_p4_pipeline_;
    std::unique_ptr<ncnn::Pipeline> tc_synth_p1_pipeline_;
    std::unique_ptr<ncnn::Pipeline> tc_synth_p4_pipeline_;
    ncnn::VkMat teacache_prev_b0_vk_;
    ncnn::VkMat teacache_prev_res_vk_;
    ncnn::VkMat teacache_prev2_res_vk_;
    ncnn::VkMat control_before_target_vk_;
    ncnn::VkMat target_cos_vk_;
    ncnn::VkMat target_sin_vk_;
    ncnn::VkMat target_mask_vk_;
#endif
    bool teacache_enabled_ = false;
    bool teacache_taylor_ = true;
    float teacache_thresh_ = 0.0f;
    int teacache_total_steps_ = 0;
    int teacache_step_idx_ = 0;
    int teacache_prev_step_idx_ = -1;
    int teacache_prev2_step_idx_ = -1;
    int teacache_skipped_ = 0;
    int teacache_consec_skipped_ = 0;
    float teacache_accum_l1_ = 0.0f;
    bool teacache_has_prev_ = false;
    bool teacache_has_prev2_ = false;
    ncnn::Mat teacache_prev_b0_cpu_;
    ncnn::Mat teacache_prev_res_cpu_;
    ncnn::Mat teacache_prev2_res_cpu_;
    std::vector<LayerCache> prefix_cache_;
    std::vector<LayerCache> control_prefix_cache_;
    std::vector<int> joint_rows_;
};
}
