// qwen-image implemented with ncnn library

#pragma once
#include <atomic>
#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "models.h"
#include "text_encoder.h"
#include "tokenizer.h"

namespace qwenimage {
struct GenerateRequest
{
    std::string prompt;
    std::string negative_prompt;
    bool has_negative_prompt = false;
    float guidance_scale = 1.f;
    std::string output;
    std::string output_format = "png";
    std::vector<std::vector<uint8_t>>* output_encoded = nullptr;
    std::string rng_mat_path;
    std::string dump_prefix;
    int width = 0;
    int height = 0;
    int steps = 40;
    bool steps_explicit = false;
    std::string lora_path;
    float lora_scale = 1.f;
    std::string control_image_path;
    std::string controlnet_path;
    float control_scale = 1.f;
    int batch = 1;
    uint64_t seed = 0;
    std::string cache_key;
    const std::atomic<bool>* cancel_flag = nullptr;
};
struct GenerateTimings
{
    double text_encoder_ms = 0.0;
    double transformer_ms = 0.0;
    double vae_decoder_ms = 0.0;
    double total_ms = 0.0;
};
class QwenImagePipeline
{
public:
    bool load(const std::string& model_dir, RuntimeConfig config, std::string* error = nullptr);
    bool generate(const GenerateRequest& request, GenerateTimings* timings = nullptr);
    bool encode_condition(const GenerateRequest& request, std::vector<uint8_t>& out_blob, std::string& out_cache_key, GenerateTimings* timings = nullptr);
    bool inject_condition(const std::string& cache_key, const uint8_t* blob, size_t blob_size);
    bool has_cached_text(const std::string& key) const { return !key.empty() && text_cache_.find(key) != text_cache_.end(); }
    void set_shared_models(std::shared_ptr<QwenModelSet> shared)
    {
        clear_text_cache();
        models_ptr_ = shared ? std::move(shared) : std::make_shared<QwenModelSet>();
    }
    void unload()
    {
        models().unload_all();
        clear_text_cache();
    }
    void clear_text_cache()
    {
        text_cache_.clear();
        text_cache_order_.clear();
    }
    bool has_loaded_models() const { return models().has_loaded_models(); }
    const RuntimeConfig& config() const { return config_; }
private:
    struct CachedTextCondition
    {
        ncnn::Mat text_embeds;
        ncnn::Mat negative_text_embeds;
        int valid_output_tokens = 0;
        int negative_valid_output_tokens = 0;
    };
    QwenModelSet& models() { return *models_ptr_; }
    const QwenModelSet& models() const { return *models_ptr_; }

    std::string model_dir_;
    bool turbo_ = false;
    RuntimeConfig config_;
    ModelPaths paths_;
    std::shared_ptr<QwenModelSet> models_ptr_ = std::make_shared<QwenModelSet>();
    std::unique_ptr<QwenBpeTokenizer> tokenizer_;
    std::unordered_map<std::string, CachedTextCondition> text_cache_;
    std::deque<std::string> text_cache_order_;
    TextEncoderConfig text_config_;
    int width_ = 0;
    int height_ = 0;
    int latent_height_ = 0;
    int latent_width_ = 0;
    bool static_shape_ = true;
    int text_tokens_ = 0;
    int drop_system_tokens_ = 0;
    int pad_token_id_ = 151643;
    bool loaded_ = false;
};
}
