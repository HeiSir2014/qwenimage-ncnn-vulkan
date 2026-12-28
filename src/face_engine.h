// Dual-core cross-architecture Face Engine (SCRFD-10G + LVFace-B ViT + glintr100 CNN)
// implemented natively in C++17 with ncnn (zero Python, CPU-default zero VRAM contention).

#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "mat.h"
#include "net.h"

namespace qwenimage {

struct FaceEngineConfig
{
    std::string model_dir;
    int gpu_id = -1;        // -1 = CPU (recommended: zero diffusion VRAM contention), >=0 = Vulkan GPU
    int num_threads = 0;    // 0 = auto (8)
    bool keep_resident = true;
};

struct FaceDetectRequest
{
    const uint8_t* image_data = nullptr;
    size_t image_size = 0;
    float score_threshold = 0.5f;
    float nms_threshold = 0.4f;
    int max_faces = 16;
    bool extract_embeddings = true;
};

struct DetectedFace
{
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    float det_score = 0.0f;
    float face_height_ratio = 0.0f;
    std::array<float, 10> landmarks{}; // [x0,y0, ..., x4,y4] in original image pixel coords
    std::vector<float> vit_embedding;  // L2-normalized 512-D (LVFace-B)
    float vit_raw_norm = 0.0f;
    std::vector<float> cnn_embedding;  // L2-normalized 512-D (glintr100)
    float cnn_raw_norm = 0.0f;
};

struct FaceTimings
{
    double load_ms = 0.0;
    double decode_ms = 0.0;
    double detect_ms = 0.0;
    double vit_ms = 0.0;
    double cnn_ms = 0.0;
    double total_ms = 0.0;
};

struct FaceDetectOutput
{
    int width = 0;
    int height = 0;
    std::string pack_id;
    bool has_vit = false;
    bool has_cnn = false;
    std::vector<DetectedFace> faces;
    FaceTimings timings;
};

class FaceEngine
{
public:
    explicit FaceEngine(const FaceEngineConfig& config);
    ~FaceEngine();

    FaceEngine(const FaceEngine&) = delete;
    FaceEngine& operator=(const FaceEngine&) = delete;

    bool validate_files(std::string& err) const;
    bool ensure_loaded(std::string& err, double* load_ms_out = nullptr);
    void unload();
    bool is_loaded() const { return loaded_; }

    bool detect_and_embed(const FaceDetectRequest& req, FaceDetectOutput& out, std::string& err);

private:
    static void align_face_112(
        const uint8_t* rgb,
        int src_w,
        int src_h,
        const std::array<float, 10>& landmarks,
        std::vector<uint8_t>& out_rgb_112
    );

    bool run_recognizer(
        ncnn::Net& net,
        const ncnn::Mat& aligned_112,
        std::vector<float>& out_emb,
        float& out_raw_norm,
        std::string& err
    ) const;

    FaceEngineConfig config_;
    bool use_vulkan_ = false;
    int vulkan_device_index_ = 0;
    int num_threads_ = 8;
    bool loaded_ = false;

    std::string pack_id_ = "face-dual-lvfaceb-glintr100-ncnn";
    std::string det_param_;
    std::string det_bin_;
    std::string vit_param_;
    std::string vit_bin_;
    std::string cnn_param_;
    std::string cnn_bin_;
    bool has_vit_ = false;
    bool has_cnn_ = false;

    ncnn::Net net_det_;
    ncnn::Net net_vit_;
    ncnn::Net net_cnn_;
};

} // namespace qwenimage
