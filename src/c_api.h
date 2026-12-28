// C ABI for qwenimage-ncnn-vulkan persistent inference engine.
// Designed for zero-Python FFI consumption (e.g., Rust napi-rs addon -> Bun).

#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#if defined(QWENIMAGE_C_API_EXPORTS)
#define QI_API __declspec(dllexport)
#else
#define QI_API __declspec(dllimport)
#endif
#else
#define QI_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct qi_engine qi_engine_t;

typedef struct qi_engine_config
{
    const char* model_dir;     // Path to model dir (e.g. models/qwenimage21-turbo)
    int32_t gpu_id;            // -1 = CPU, >=0 = Vulkan GPU index, 233 = auto
    int32_t low_vram;          // -1 = auto, 0 = force GPU weights, 1 = force host weights
    int32_t num_threads;       // 0 = auto
    int32_t keep_resident;     // 1 = keep loaded nets resident across calls when VRAM permits
} qi_engine_config_t;

typedef struct qi_buffer_view
{
    const uint8_t* data;
    size_t size;
} qi_buffer_view_t;

typedef struct qi_generate_request
{
    const char* prompt;
    const char* negative_prompt;  // NULL or empty if unused
    float guidance_scale;         // default 1.0
    int32_t width;                // multiple of 16 (t2i) or 32 (edit)
    int32_t height;               // multiple of 16 (t2i) or 32 (edit)
    int32_t steps;                // 0 = auto (Turbo=8, Base=40)
    int32_t batch;                // default 1
    uint64_t seed;                // 0 = random
    const char* output_format;    // "png", "jpeg", "webp" (default "png")
    const char* lora_path;        // optional .safetensors path
    float lora_scale;             // default 1.0
    const char* control_image;    // optional ControlNet condition image path
    const char* controlnet_path;  // optional ControlNet model override
    float control_scale;          // default 1.0
    const char* const* ref_images;// optional array of reference image paths (edit mode)
    int32_t ref_image_count;      // 0..10
    const qi_buffer_view_t* ref_image_buffers; // optional in-memory encoded reference images
    int32_t ref_image_buffer_count;            // 0..10
    // Optional precomputed condition blob (QIC1) produced by qi_engine_encode_condition (distributed encode -> denoise)
    const uint8_t* precomputed_condition_data;
    size_t precomputed_condition_size;
    const char* precomputed_condition_key;     // deterministic cache key (preserves KV cache & condition_cache reuse)
    int32_t precomputed_condition_is_edit;     // 0 = T2I TextCondition, 1 = EditCondition
} qi_generate_request_t;

typedef struct qi_timings
{
    double vision_ms;
    double text_encoder_ms;
    double vae_encoder_ms;
    double transformer_ms;
    double vae_decoder_ms;
    double total_ms;
} qi_timings_t;

typedef struct qi_image_item
{
    uint8_t* data;
    size_t size;
    int32_t width;
    int32_t height;
    uint64_t seed;
} qi_image_item_t;

typedef struct qi_generate_result
{
    int32_t status_code;          // 0 = OK, non-zero = error
    char* error_message;          // NULL on success
    qi_image_item_t* images;
    int32_t image_count;
    qi_timings_t timings;
} qi_generate_result_t;

typedef struct qi_encode_result
{
    int32_t status_code;          // 0 = OK, non-zero = error
    char* error_message;          // NULL on success
    uint8_t* condition_data;      // Serialized QIC1 condition blob
    size_t condition_size;
    char* condition_key;          // Deterministic cache key for KV cache & L2 reuse
    int32_t is_edit;              // 0 = T2I TextCondition, 1 = EditCondition
    qi_timings_t timings;
} qi_encode_result_t;

typedef enum qi_log_level
{
    QI_LOG_DEBUG = 0,
    QI_LOG_INFO = 1,
    QI_LOG_WARN = 2,
    QI_LOG_ERROR = 3
} qi_log_level_t;

typedef void (*qi_log_cb)(int32_t level, const char* tag, const char* message, void* user_data);
typedef void (*qi_progress_cb)(int32_t step, int32_t total_steps, void* user_data);

QI_API void qi_set_log_callback(qi_log_cb cb, void* user_data);

QI_API qi_engine_t* qi_engine_create(const qi_engine_config_t* config, char* err_buf, size_t err_buf_size);
QI_API void qi_engine_destroy(qi_engine_t* engine);
QI_API void qi_engine_unload(qi_engine_t* engine);
QI_API int32_t qi_engine_is_loaded(qi_engine_t* engine);
QI_API void qi_engine_cancel(qi_engine_t* engine);

QI_API int32_t qi_engine_generate(
    qi_engine_t* engine,
    const qi_generate_request_t* request,
    qi_progress_cb progress_cb,
    void* user_data,
    qi_generate_result_t* out_result
);

QI_API void qi_result_free(qi_generate_result_t* result);

QI_API int32_t qi_engine_encode_condition(
    qi_engine_t* engine,
    const qi_generate_request_t* request,
    qi_encode_result_t* out_result
);

QI_API void qi_encode_result_free(qi_encode_result_t* result);

QI_API int32_t qi_engine_has_condition(
    qi_engine_t* engine,
    const char* condition_key,
    int32_t is_edit
);

/* ── BiRefNet_dynamic Cutout Engine C ABI ────────────────────────────────── */

typedef struct qi_cutout_engine qi_cutout_engine_t;

typedef struct qi_cutout_config
{
    const char* model_dir;     // Path to BiRefNet model dir (5 ncnn files)
    int32_t gpu_id;            // -1 = CPU, >=0 = Vulkan GPU index, 233 = auto
    int32_t num_threads;       // 0 = auto (8)
    int32_t keep_resident;     // 1 = keep loaded nets resident across calls
} qi_cutout_config_t;

typedef struct qi_cutout_request
{
    const uint8_t* image_data; // Encoded JPEG/PNG/WebP bytes
    size_t image_size;
    const char* bg;            // "white" (default) or "transparent"
    const char* output_format; // NULL/empty = auto, or "jpeg"/"png"/"webp"
    int32_t return_mask;       // 1 = also populate mask_data (grayscale PNG)
} qi_cutout_request_t;

typedef struct qi_cutout_timings
{
    double load_ms;
    double preprocess_ms;
    double bb_full_ms;
    double bb_half_ms;
    double decoder_ms;
    double postprocess_ms;
    double total_ms;
} qi_cutout_timings_t;

typedef struct qi_cutout_result
{
    int32_t status_code;       // 0 = OK, non-zero = error
    char* error_message;       // NULL on success
    uint8_t* image_data;
    size_t image_size;
    char* content_type;        // "image/jpeg", "image/png", or "image/webp"
    uint8_t* mask_data;        // NULL unless return_mask == 1
    size_t mask_size;
    int32_t width;
    int32_t height;
    float foreground_ratio;
    qi_cutout_timings_t timings;
} qi_cutout_result_t;

QI_API qi_cutout_engine_t* qi_cutout_create(const qi_cutout_config_t* config, char* err_buf, size_t err_buf_size);
QI_API void qi_cutout_destroy(qi_cutout_engine_t* engine);
QI_API void qi_cutout_unload(qi_cutout_engine_t* engine);
QI_API int32_t qi_cutout_is_loaded(qi_cutout_engine_t* engine);
QI_API int32_t qi_cutout_run(
    qi_cutout_engine_t* engine,
    const qi_cutout_request_t* request,
    qi_cutout_result_t* out_result
);
QI_API void qi_cutout_result_free(qi_cutout_result_t* result);

/* ── Dual-Core Face Engine C ABI (SCRFD-10G + LVFace-B ViT + glintr100 CNN) ── */

typedef struct qi_face_engine qi_face_engine_t;

typedef struct qi_face_config
{
    const char* model_dir;     // Path to face pack dir (det_10g + lvface_b + glintr100)
    int32_t gpu_id;            // -1 = CPU (recommended), >=0 = Vulkan GPU index, 233 = auto
    int32_t num_threads;       // 0 = auto (8)
    int32_t keep_resident;     // 1 = keep loaded nets resident across calls
} qi_face_config_t;

typedef struct qi_face_request
{
    const uint8_t* image_data; // Encoded JPEG/PNG/WebP bytes
    size_t image_size;
    float score_threshold;     // default 0.5
    float nms_threshold;       // default 0.4
    int32_t max_faces;         // default 16
    int32_t extract_embeddings;// 1 = run ViT + CNN recognizers, 0 = detect + landmarks only
} qi_face_request_t;

typedef struct qi_face_item
{
    float x1;
    float y1;
    float x2;
    float y2;
    float det_score;
    float face_height_ratio;
    float landmarks[10];       // 5 keypoints [x0,y0,...,x4,y4] in original pixels
    float* vit_embedding;      // L2-normalized 512-D (NULL if unavailable or skipped)
    int32_t vit_dim;
    float vit_raw_norm;
    float* cnn_embedding;      // L2-normalized 512-D (NULL if unavailable or skipped)
    int32_t cnn_dim;
    float cnn_raw_norm;
} qi_face_item_t;

typedef struct qi_face_timings
{
    double load_ms;
    double decode_ms;
    double detect_ms;
    double vit_ms;
    double cnn_ms;
    double total_ms;
} qi_face_timings_t;

typedef struct qi_face_result
{
    int32_t status_code;       // 0 = OK, non-zero = error
    char* error_message;       // NULL on success
    char* pack_id;
    int32_t width;
    int32_t height;
    int32_t has_vit;
    int32_t has_cnn;
    qi_face_item_t* faces;
    int32_t face_count;
    qi_face_timings_t timings;
} qi_face_result_t;

QI_API qi_face_engine_t* qi_face_create(const qi_face_config_t* config, char* err_buf, size_t err_buf_size);
QI_API void qi_face_destroy(qi_face_engine_t* engine);
QI_API void qi_face_unload(qi_face_engine_t* engine);
QI_API int32_t qi_face_is_loaded(qi_face_engine_t* engine);
QI_API int32_t qi_face_detect(
    qi_face_engine_t* engine,
    const qi_face_request_t* request,
    qi_face_result_t* out_result
);
QI_API void qi_face_result_free(qi_face_result_t* result);

#ifdef __cplusplus
}
#endif
