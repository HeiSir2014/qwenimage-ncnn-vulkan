// qwen-image implemented with ncnn library

#pragma once

#include <atomic>
#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "disk_cache.h"
#include "models.h"
#include "transformer.h"

namespace qwenimage {
struct EditPreparedImage
{
    int width = 0;
    int height = 0;
    ncnn::Mat rgba;
};

struct EditRequest
{
    // file-backed fields are kept for legacy requests
    // native image requests fill the in-memory fields below
    bool native_inputs = false;
    ncnn::Mat input_ids_values;
    ncnn::Mat text_cos_values;
    ncnn::Mat text_sin_values;
    ncnn::Mat text_attention_values;
    ncnn::Mat image_mask_values;
    ncnn::Mat vision_patch_values;
    ncnn::Mat vision_pos_values;
    ncnn::Mat vision_cos_values;
    ncnn::Mat vision_sin_values;
    std::vector<EditPreparedImage> prepared_images;

    std::string output;
    std::string output_format = "png";
    std::vector<std::vector<uint8_t>>* output_encoded = nullptr;
    std::string negative_prompt;
    bool has_negative_prompt = false;
    float guidance_scale = 1.f;
    ncnn::Mat negative_input_ids_values;
    ncnn::Mat negative_text_cos_values;
    ncnn::Mat negative_text_sin_values;
    ncnn::Mat negative_text_attention_values;
    ncnn::Mat negative_image_mask_values;
    std::string input_ids;
    std::string text_cos;
    std::string text_sin;
    std::string text_attention;
    std::string image_mask;
    std::string vision_patch;
    std::string vision_pos;
    std::string vision_cos;
    std::string vision_sin;
    // the singular vae_rgba/condition_* fields are kept for old request files
    // new requests use one vae tensor and size pair per reference image
    std::string vae_rgba;
    std::vector<std::string> vae_rgba_files;
    std::vector<int> condition_widths;
    std::vector<int> condition_heights;
    int vision_patch_tokens = 0;
    int condition_width = 0;
    int condition_height = 0;
    int width = 0;
    int height = 0;
    int drop_system_tokens = 0;
    int steps = 40;
    bool steps_explicit = false;
    std::string lora_path;
    float lora_scale = 1.f;
    std::string control_image_path;
    std::string controlnet_path;
    float control_scale = 1.f;
    int batch = 1;
    uint64_t seed = 0;
    // Optional conditioning cache key for resident multi-image / repeated-prompt reuse.
    std::string cache_key;
    bool use_cached_condition = false;
    // When true, run only Vision + Text + VAE Encoder and emit serialized QIC1 EditCondition blob.
    bool encode_only = false;
    std::vector<uint8_t>* output_condition_blob = nullptr;
    const std::atomic<bool>* cancel_flag = nullptr;
};

struct EditTimings
{
    double vision_ms = 0.0;
    double text_encoder_ms = 0.0;
    double vae_encoder_ms = 0.0;
    double transformer_ms = 0.0;
    double vae_decoder_ms = 0.0;
    double total_ms = 0.0;
};

class QwenImageEditPipeline
{
public:
    ~QwenImageEditPipeline()
    {
        if (models_ptr_)
            models_ptr_->on_before_unload_transformer = nullptr;
        cached_prefill_.reset();
    }
    bool load(const std::string& model_dir, RuntimeConfig config, std::string* error = nullptr);
    bool generate(const EditRequest& request, EditTimings* timings = nullptr);
    void set_shared_models(std::shared_ptr<QwenModelSet> shared)
    {
        if (models_ptr_)
            models_ptr_->on_before_unload_transformer = nullptr;
        clear_condition_cache();
        models_ptr_ = shared ? std::move(shared) : std::make_shared<QwenModelSet>();
        models_ptr_->on_before_unload_transformer = [this]() { cached_prefill_.reset(); };
    }
    bool has_cached_condition(const std::string& key) const
    {
        if (key.empty())
            return false;
        if (condition_cache_.find(key) != condition_cache_.end())
            return true;
        return disk_cache_.exists(DiskCacheKind::EditCondition, make_l2_disk_key(key));
    }
    // Verifies and promotes an L2 disk-cached condition into memory before skipping
    // input preparation. Returns false (and auto-deletes corrupt entries) on failure.
    bool prepare_cached_condition(const std::string& key);
    bool inject_condition(const std::string& key, const uint8_t* blob, size_t blob_size);
    bool has_mem_cached_condition(const std::string& key) const
    {
        return !key.empty() && condition_cache_.find(key) != condition_cache_.end();
    }
    void clear_condition_cache()
    {
        condition_cache_.clear();
        condition_cache_order_.clear();
        last_l2_disk_hit_key_.clear();
        clear_prefill_cache();
    }
    void clear_prefill_cache()
    {
        cached_prefill_.reset();
    }
    void unload()
    {
        clear_prefill_cache();
        models().unload_all();
        clear_condition_cache();
    }
    bool has_loaded_models() const { return models().has_loaded_models(); }
private:
    struct CachedEditCondition
    {
        int prefix_tokens = 0;
        int negative_prefix_tokens = 0;
        int text_tokens = 0;
        int negative_text_tokens = 0;
        ncnn::Mat text;
        std::vector<unsigned char> text_slots;
        ncnn::Mat negative_text;
        std::vector<unsigned char> negative_text_slots;
        ncnn::Mat condition_latents;
        std::vector<TransformerImageShape> image_shapes;
    };
    struct CachedEditPrefill
    {
        std::string key;
        std::unique_ptr<QwenTransformer> positive;
        std::unique_ptr<QwenTransformer> negative;
    };
    QwenModelSet& models() { return *models_ptr_; }
    const QwenModelSet& models() const { return *models_ptr_; }

    std::string make_l2_disk_key(const std::string& cache_key) const
    {
        ContentHasher h;
        h.update_str(text_fp_);
        h.update_str(vision_fp_);
        h.update_str(vae_fp_);
        h.update_str(cache_key);
        return h.hex();
    }

    std::string model_dir_;
    bool turbo_ = false;
    RuntimeConfig config_;
    ModelPaths paths_;
    DiskLruCache disk_cache_;
    std::string vision_fp_;
    std::string vae_fp_;
    std::string text_fp_;
    std::string last_l2_disk_hit_key_;
    std::shared_ptr<QwenModelSet> models_ptr_ = std::make_shared<QwenModelSet>();
    std::unordered_map<std::string, CachedEditCondition> condition_cache_;
    std::deque<std::string> condition_cache_order_;
    std::unique_ptr<CachedEditPrefill> cached_prefill_;
    bool loaded_ = false;
};
}

