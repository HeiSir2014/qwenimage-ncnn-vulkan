// BiRefNet_dynamic shared-backbone FP16 cutout engine implemented with ncnn Vulkan.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "mat.h"
#include "net.h"

namespace qwenimage {

struct BiRefNetConfig
{
    std::string model_dir;
    int gpu_id = 233;       // -1 = CPU, >= 0 = specific Vulkan GPU, 233 = auto
    int num_threads = 0;    // 0 = auto (8)
    bool keep_resident = true;
};

struct BiRefNetTimings
{
    double load_ms = 0.0;
    double preprocess_ms = 0.0;
    double bb_full_ms = 0.0;
    double bb_half_ms = 0.0;
    double decoder_ms = 0.0;
    double postprocess_ms = 0.0;
    double total_ms = 0.0;
};

struct BiRefNetRequest
{
    const uint8_t* image_data = nullptr;
    size_t image_size = 0;
    std::string bg = "white";       // "white" or "transparent"
    std::string output_format;      // empty = auto (jpeg for white, png for transparent)
    bool return_mask = false;
};

struct BiRefNetOutput
{
    std::vector<uint8_t> image_bytes;
    std::string content_type;
    std::vector<uint8_t> mask_bytes;
    int width = 0;
    int height = 0;
    float foreground_ratio = 0.0f;
    BiRefNetTimings timings;
};

class BiRefNetEngine
{
public:
    explicit BiRefNetEngine(const BiRefNetConfig& config);
    ~BiRefNetEngine();

    BiRefNetEngine(const BiRefNetEngine&) = delete;
    BiRefNetEngine& operator=(const BiRefNetEngine&) = delete;

    bool validate_files(std::string& err) const;
    bool ensure_loaded(std::string& err, double* load_ms_out = nullptr);
    void unload();
    bool is_loaded() const { return loaded_; }

    bool run(const BiRefNetRequest& req, BiRefNetOutput& out, std::string& err);

private:
    static ncnn::Mat make_swin_mask(int h, int w, int ws = 12);
    static ncnn::Mat resize_bilinear_align_corners(const ncnn::Mat& src, int dst_w, int dst_h);

    BiRefNetConfig config_;
    bool use_vulkan_ = false;
    int vulkan_device_index_ = 0;
    int num_threads_ = 8;
    bool loaded_ = false;

    std::string bb_full_param_;
    std::string bb_half_param_;
    std::string bb_shared_bin_;
    std::string dec_param_;
    std::string dec_bin_;

    // Precomputed Swin stage attention masks (~18 MB total)
    ncnn::Mat mf0_, mf1_, mf2_, mf3_;
    ncnn::Mat mh0_, mh1_, mh2_, mh3_;

    // Shared backbone weight buffer must outlive net_bb_full_ & net_bb_half_
    std::vector<unsigned char> bb_bytes_;
    ncnn::Net net_bb_full_;
    ncnn::Net net_bb_half_;
    ncnn::Net net_dec_;
};

} // namespace qwenimage
