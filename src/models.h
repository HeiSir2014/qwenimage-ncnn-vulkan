// qwen-image implemented with ncnn library

#pragma once
#include <functional>
#include <memory>
#include <string>

#include "net.h"
#include "runtime.h"

namespace qwenimage {
struct ModelPaths
{
    ModelFiles text_encoder;
    ModelFiles text_encoder_edit;
    ModelFiles vision_encoder;
    ModelFiles vae_encoder;
    ModelFiles vae_decoder;
    ModelFiles transformer_input;
    ModelFiles transformer_blocks;
    ModelFiles transformer_output;
    ModelFiles controlnet;
    std::string processor_vocab;
    std::string processor_merges;
    std::string vision_pos_embed;
};

ModelPaths make_model_paths(const std::string& model_dir);
bool is_turbo_model_dir(const std::string& model_dir);
std::string resolve_model_file(const std::string& model_dir, const std::string& relative_path);
bool get_transformer_weight_size(const ModelPaths& paths, uint64_t& bytes, const std::string& controlnet_param = std::string(), const std::string& lora_path = std::string());
bool validate_model_paths(const ModelPaths& paths, std::string* error = nullptr);
bool validate_edit_model_paths(const ModelPaths& paths, std::string* error = nullptr);

struct QwenModelSet
{
    ~QwenModelSet();

    // Keep only the currently active pipeline stage resident.  A Qwen
    // generation uses tens of gigabytes of weights, so keeping every graph
    // alive for the whole request defeats ncnn's allocator reclamation.
    std::unique_ptr<ncnn::Net> text_encoder;
    std::unique_ptr<ncnn::Net> vision_encoder;
    std::unique_ptr<ncnn::Net> vae_encoder;
    std::unique_ptr<ncnn::Net> vae_decoder;
    std::unique_ptr<ncnn::Net> transformer_input;
    std::unique_ptr<ncnn::Net> transformer_blocks;
    std::unique_ptr<ncnn::Net> transformer_output;
    std::unique_ptr<ncnn::Net> transformer_controlnet;
    std::unique_ptr<TransformerLoRA> transformer_lora;

    bool load_text_encoder(const ModelPaths& paths, const RuntimeConfig& config, bool edit_mode = false);
    bool load_vision_encoder(const ModelPaths& paths, const RuntimeConfig& config);
    bool load_vae_encoder(const ModelPaths& paths, const RuntimeConfig& config);
    bool load_vae_decoder(const ModelPaths& paths, const RuntimeConfig& config);
    bool load_transformer(const ModelPaths& paths, const RuntimeConfig& config, const std::string& lora_path = std::string(), float lora_scale = 1.f, const std::string& controlnet_path = std::string(), float control_scale = 1.f);
    bool has_resident_transformer_in_vram(const ModelPaths& paths, const std::string& lora_path = std::string(), float lora_scale = 1.f, const std::string& controlnet_path = std::string(), float control_scale = 1.f) const;
    void unload_transformer_if_config_changed(const ModelPaths& paths, const std::string& lora_path = std::string(), float lora_scale = 1.f, const std::string& controlnet_path = std::string(), float control_scale = 1.f);

    void unload_text_encoder();
    void unload_vision_encoder();
    void unload_vae_encoder();
    void unload_vae_decoder();
    void unload_transformer();
    // Invoked immediately before transformer graphs/VkAllocators are released so
    // pipelines holding GPU prefill KV caches (VkMat) can release them safely first.
    std::function<void()> on_before_unload_transformer;
    void clear_transformer_workspace() const;
    void unload_all();
    bool has_loaded_models() const;
    int text_encoder_kvcache_layers() const { return text_encoder_kvcache_layers_; }
    bool text_encoder_pruned_edit() const { return text_encoder_pruned_edit_; }
    const std::string& cached_text_bin() const { return cached_text_bin_; }

private:
    std::string cached_text_bin_;
    bool cached_text_edit_mode_ = false;
    bool cached_text_host_fallback_ = false;
    int text_encoder_kvcache_layers_ = 0;
    bool text_encoder_pruned_edit_ = false;
    std::string cached_transformer_key_;

#if NCNN_VULKAN
    std::unique_ptr<ncnn::VkBlobAllocator> text_encoder_blob_vkallocator;
    std::unique_ptr<ncnn::VkStagingAllocator> text_encoder_staging_vkallocator;
    std::unique_ptr<ncnn::VkBlobAllocator> vision_encoder_blob_vkallocator;
    std::unique_ptr<ncnn::VkStagingAllocator> vision_encoder_staging_vkallocator;
    std::unique_ptr<ncnn::VkBlobAllocator> transformer_blob_vkallocator;
    std::unique_ptr<ncnn::VkStagingAllocator> transformer_staging_vkallocator;
    std::unique_ptr<ncnn::VkBlobAllocator> transformer_workspace_vkallocator;
#endif
};
}
