// Dual-core cross-architecture Face Engine (SCRFD-10G + LVFace-B ViT + glintr100 CNN)
// implemented natively in C++17 with ncnn.

#include "face_engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <thread>

#include "gpu.h"
#include "image_io.h"

namespace qwenimage {

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

bool file_exists_nonempty(const std::string& path)
{
    std::error_code ec;
    return !path.empty() && std::filesystem::is_regular_file(path, ec) &&
           std::filesystem::file_size(path, ec) > 0;
}

std::string join_path(const std::string& dir, const std::string& file)
{
    return (std::filesystem::path(dir) / file).string();
}

struct ScrfdCandidate
{
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    float score = 0.0f;
    std::array<float, 10> kps{};
};

float compute_iou(const ScrfdCandidate& a, const ScrfdCandidate& b)
{
    const float xx1 = std::max(a.x1, b.x1);
    const float yy1 = std::max(a.y1, b.y1);
    const float xx2 = std::min(a.x2, b.x2);
    const float yy2 = std::min(a.y2, b.y2);
    const float w = std::max(0.0f, xx2 - xx1);
    const float h = std::max(0.0f, yy2 - yy1);
    const float inter = w * h;
    const float area_a = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
    const float area_b = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);
    const float denom = area_a + area_b - inter;
    return denom > 1e-6f ? (inter / denom) : 0.0f;
}

// Standard InsightFace 5-point canonical target coordinates for 112x112 face alignment.
constexpr float ARCFACE_DST[5][2] = {
    {38.2946f, 51.6963f},
    {73.5318f, 51.5014f},
    {56.0252f, 71.7366f},
    {41.5493f, 92.3655f},
    {70.7299f, 92.2041f},
};

} // namespace

FaceEngine::FaceEngine(const FaceEngineConfig& config)
    : config_(config)
{
    if (config_.num_threads > 0)
    {
        num_threads_ = config_.num_threads;
    }
    else
    {
        const unsigned hw = std::thread::hardware_concurrency();
        num_threads_ = hw > 0 ? static_cast<int>(std::min(hw, 8u)) : 8;
    }

    if (config_.gpu_id >= 0)
    {
        const int gpu_count = ncnn::get_gpu_count();
        if (gpu_count > 0)
        {
            use_vulkan_ = true;
            vulkan_device_index_ = (config_.gpu_id == 233) ? ncnn::get_default_gpu_index()
                                                          : std::min(config_.gpu_id, gpu_count - 1);
        }
    }

    det_param_ = join_path(config_.model_dir, "det_10g.ncnn.param");
    det_bin_ = join_path(config_.model_dir, "det_10g.ncnn.bin");

    vit_param_ = join_path(config_.model_dir, "lvface_b.ncnn.param");
    vit_bin_ = join_path(config_.model_dir, "lvface_b.ncnn.bin");
    has_vit_ = file_exists_nonempty(vit_param_) && file_exists_nonempty(vit_bin_);

    cnn_param_ = join_path(config_.model_dir, "glintr100.ncnn.param");
    cnn_bin_ = join_path(config_.model_dir, "glintr100.ncnn.bin");
    has_cnn_ = file_exists_nonempty(cnn_param_) && file_exists_nonempty(cnn_bin_);
    if (!has_cnn_)
    {
        // Graceful fallback to w600k_r50 if installed in a single-core pack.
        const std::string alt_p = join_path(config_.model_dir, "w600k_r50.ncnn.param");
        const std::string alt_b = join_path(config_.model_dir, "w600k_r50.ncnn.bin");
        if (file_exists_nonempty(alt_p) && file_exists_nonempty(alt_b))
        {
            cnn_param_ = alt_p;
            cnn_bin_ = alt_b;
            has_cnn_ = true;
        }
    }

    const std::string dir_name = std::filesystem::path(config_.model_dir).filename().string();
    if (!dir_name.empty())
    {
        pack_id_ = dir_name;
    }
}

FaceEngine::~FaceEngine()
{
    unload();
}

bool FaceEngine::validate_files(std::string& err) const
{
    if (!file_exists_nonempty(det_param_) || !file_exists_nonempty(det_bin_))
    {
        err = "FaceEngine: missing SCRFD detector files det_10g.ncnn.param/.bin in " + config_.model_dir;
        return false;
    }
    if (!has_vit_ && !has_cnn_)
    {
        err = "FaceEngine: missing recognizer weights (lvface_b.ncnn or glintr100.ncnn) in " + config_.model_dir;
        return false;
    }
    return true;
}

bool FaceEngine::ensure_loaded(std::string& err, double* load_ms_out)
{
    if (loaded_)
    {
        if (load_ms_out) *load_ms_out = 0.0;
        return true;
    }
    if (!validate_files(err))
        return false;

    const auto t0 = Clock::now();
    auto configure_net = [&](ncnn::Net& net) {
        net.clear();
        net.opt.num_threads = num_threads_;
        net.opt.use_vulkan_compute = use_vulkan_;
        net.opt.use_fp16_packed = true;
        net.opt.use_fp16_storage = true;
        net.opt.use_fp16_arithmetic = false; // Keep FP32 accumulation for exact embedding parity.
        if (use_vulkan_)
        {
            net.set_vulkan_device(vulkan_device_index_);
        }
    };

    configure_net(net_det_);
    if (net_det_.load_param(det_param_.c_str()) != 0 || net_det_.load_model(det_bin_.c_str()) != 0)
    {
        err = "FaceEngine: failed to load det_10g ncnn model";
        unload();
        return false;
    }

    if (has_vit_)
    {
        configure_net(net_vit_);
        if (net_vit_.load_param(vit_param_.c_str()) != 0 || net_vit_.load_model(vit_bin_.c_str()) != 0)
        {
            err = "FaceEngine: failed to load lvface_b ncnn model";
            unload();
            return false;
        }
    }

    if (has_cnn_)
    {
        configure_net(net_cnn_);
        if (net_cnn_.load_param(cnn_param_.c_str()) != 0 || net_cnn_.load_model(cnn_bin_.c_str()) != 0)
        {
            err = "FaceEngine: failed to load glintr100 ncnn model";
            unload();
            return false;
        }
    }

    loaded_ = true;
    if (load_ms_out) *load_ms_out = elapsed_ms(t0);
    return true;
}

void FaceEngine::unload()
{
    net_det_.clear();
    net_vit_.clear();
    net_cnn_.clear();
    loaded_ = false;
}

void FaceEngine::align_face_112(
    const uint8_t* rgb,
    int src_w,
    int src_h,
    const std::array<float, 10>& landmarks,
    std::vector<uint8_t>& out_rgb_112
)
{
    // Closed-form 2D Umeyama similarity transform (rotation + uniform scale + translation, no reflection).
    double mean_sx = 0.0, mean_sy = 0.0;
    double mean_dx = 0.0, mean_dy = 0.0;
    for (int i = 0; i < 5; ++i)
    {
        mean_sx += landmarks[i * 2];
        mean_sy += landmarks[i * 2 + 1];
        mean_dx += ARCFACE_DST[i][0];
        mean_dy += ARCFACE_DST[i][1];
    }
    mean_sx /= 5.0;
    mean_sy /= 5.0;
    mean_dx /= 5.0;
    mean_dy /= 5.0;

    double var_s = 0.0;
    double num_a = 0.0;
    double num_b = 0.0;
    for (int i = 0; i < 5; ++i)
    {
        const double sx = landmarks[i * 2] - mean_sx;
        const double sy = landmarks[i * 2 + 1] - mean_sy;
        const double dx = ARCFACE_DST[i][0] - mean_dx;
        const double dy = ARCFACE_DST[i][1] - mean_dy;
        var_s += sx * sx + sy * sy;
        num_a += sx * dx + sy * dy;
        num_b += sx * dy - sy * dx;
    }

    double a = 1.0, b = 0.0;
    if (var_s > 1e-8)
    {
        a = num_a / var_s;
        b = num_b / var_s;
    }
    const double tx = mean_dx - (a * mean_sx - b * mean_sy);
    const double ty = mean_dy - (b * mean_sx + a * mean_sy);

    // Invert [a, -b, tx; b, a, ty] to map dst (112x112) -> src (src_w x src_h).
    const double det = a * a + b * b;
    const double inv_a = det > 1e-12 ? (a / det) : 1.0;
    const double inv_b = det > 1e-12 ? (b / det) : 0.0;

    out_rgb_112.assign(112 * 112 * 3, 0);
    for (int y = 0; y < 112; ++y)
    {
        for (int x = 0; x < 112; ++x)
        {
            const double rx = static_cast<double>(x) - tx;
            const double ry = static_cast<double>(y) - ty;
            const double sx = inv_a * rx + inv_b * ry;
            const double sy = -inv_b * rx + inv_a * ry;

            if (sx < 0.0 || sy < 0.0 || sx > static_cast<double>(src_w - 1) || sy > static_cast<double>(src_h - 1))
                continue;

            const int x0 = static_cast<int>(std::floor(sx));
            const int y0 = static_cast<int>(std::floor(sy));
            const int x1 = std::min(x0 + 1, src_w - 1);
            const int y1 = std::min(y0 + 1, src_h - 1);
            const double fx = sx - x0;
            const double fy = sy - y0;

            const size_t idx00 = (static_cast<size_t>(y0) * src_w + x0) * 3;
            const size_t idx10 = (static_cast<size_t>(y0) * src_w + x1) * 3;
            const size_t idx01 = (static_cast<size_t>(y1) * src_w + x0) * 3;
            const size_t idx11 = (static_cast<size_t>(y1) * src_w + x1) * 3;
            const size_t dst_idx = (static_cast<size_t>(y) * 112 + x) * 3;

            for (int c = 0; c < 3; ++c)
            {
                const double v00 = rgb[idx00 + c];
                const double v10 = rgb[idx10 + c];
                const double v01 = rgb[idx01 + c];
                const double v11 = rgb[idx11 + c];
                const double v0 = v00 + (v10 - v00) * fx;
                const double v1 = v01 + (v11 - v01) * fx;
                const double v = v0 + (v1 - v0) * fy;
                const int iv = static_cast<int>(std::lround(v));
                out_rgb_112[dst_idx + c] = static_cast<uint8_t>(std::clamp(iv, 0, 255));
            }
        }
    }
}

bool FaceEngine::run_recognizer(
    ncnn::Net& net,
    const ncnn::Mat& aligned_112,
    std::vector<float>& out_emb,
    float& out_raw_norm,
    std::string& err
) const
{
    ncnn::Extractor ex = net.create_extractor();
    if (ex.input("in0", aligned_112) != 0)
    {
        err = "FaceEngine: recognizer input failed";
        return false;
    }
    ncnn::Mat feat;
    if (ex.extract("out0", feat) != 0 || feat.empty())
    {
        err = "FaceEngine: recognizer extract out0 failed";
        return false;
    }

    const int n = static_cast<int>(feat.total());
    out_emb.resize(static_cast<size_t>(n));
    double sq_sum = 0.0;
    for (int i = 0; i < n; ++i)
    {
        const float v = feat[i];
        out_emb[static_cast<size_t>(i)] = v;
        sq_sum += static_cast<double>(v) * static_cast<double>(v);
    }
    const double norm = std::sqrt(sq_sum);
    out_raw_norm = static_cast<float>(norm);
    if (norm > 1e-12)
    {
        const float inv = static_cast<float>(1.0 / norm);
        for (float& v : out_emb)
            v *= inv;
    }
    return true;
}

bool FaceEngine::detect_and_embed(const FaceDetectRequest& req, FaceDetectOutput& out, std::string& err)
{
    const auto t_total = Clock::now();
    out = FaceDetectOutput{};
    out.pack_id = pack_id_;
    out.has_vit = has_vit_;
    out.has_cnn = has_cnn_;

    double load_ms = 0.0;
    if (!ensure_loaded(err, &load_ms))
        return false;
    out.timings.load_ms = load_ms;

    if (!req.image_data || req.image_size == 0)
    {
        err = "FaceEngine: empty image buffer";
        return false;
    }

    const auto t_dec = Clock::now();
    QwenRgbImage img;
    if (!decode_rgb_from_memory(req.image_data, req.image_size, img) || img.width <= 0 || img.height <= 0)
    {
        err = "FaceEngine: failed to decode input image (JPEG/PNG/WebP)";
        return false;
    }
    out.width = img.width;
    out.height = img.height;
    out.timings.decode_ms = elapsed_ms(t_dec);

    // 1. SCRFD-10G 640x640 letterbox detection.
    const auto t_det = Clock::now();
    constexpr int DET_SIZE = 640;
    const float im_ratio = static_cast<float>(img.height) / static_cast<float>(img.width);
    int new_w = DET_SIZE;
    int new_h = DET_SIZE;
    if (im_ratio > 1.0f)
    {
        new_h = DET_SIZE;
        new_w = std::max(1, static_cast<int>(static_cast<float>(new_h) / im_ratio));
    }
    else
    {
        new_w = DET_SIZE;
        new_h = std::max(1, static_cast<int>(static_cast<float>(new_w) * im_ratio));
    }
    const float det_scale = static_cast<float>(new_h) / static_cast<float>(img.height);

    ncnn::Mat resized = ncnn::Mat::from_pixels_resize(
        img.rgb.data(), ncnn::Mat::PIXEL_RGB, img.width, img.height, new_w, new_h);
    ncnn::Mat padded;
    ncnn::copy_make_border(
        resized, padded, 0, DET_SIZE - new_h, 0, DET_SIZE - new_w, ncnn::BORDER_CONSTANT, 0.0f);
    const float det_mean[3] = {127.5f, 127.5f, 127.5f};
    const float det_norm[3] = {1.0f / 128.0f, 1.0f / 128.0f, 1.0f / 128.0f};
    padded.substract_mean_normalize(det_mean, det_norm);

    ncnn::Extractor det_ex = net_det_.create_extractor();
    if (det_ex.input("in0", padded) != 0)
    {
        err = "FaceEngine: SCRFD input failed";
        return false;
    }

    struct StrideSpec
    {
        int stride;
        const char* score_blob;
        const char* bbox_blob;
        const char* kps_blob;
    };
    constexpr StrideSpec STRIDES[3] = {
        {8, "out0", "out3", "out6"},
        {16, "out1", "out4", "out7"},
        {32, "out2", "out5", "out8"},
    };

    const float score_thresh = req.score_threshold > 0.0f ? req.score_threshold : 0.5f;
    const float nms_thresh = req.nms_threshold > 0.0f ? req.nms_threshold : 0.4f;
    std::vector<ScrfdCandidate> proposals;
    proposals.reserve(64);

    for (const auto& sp : STRIDES)
    {
        ncnn::Mat scores, bboxes, kps;
        if (det_ex.extract(sp.score_blob, scores) != 0 ||
            det_ex.extract(sp.bbox_blob, bboxes) != 0 ||
            det_ex.extract(sp.kps_blob, kps) != 0)
        {
            err = std::string("FaceEngine: SCRFD extract failed for stride ") + std::to_string(sp.stride);
            return false;
        }
        const int grid_w = DET_SIZE / sp.stride;
        const int grid_h = DET_SIZE / sp.stride;
        const int num_anchors = 2;
        const int expected_rows = grid_h * grid_w * num_anchors;
        if (static_cast<int>(scores.total()) < expected_rows ||
            bboxes.h < expected_rows || bboxes.w < 4 ||
            kps.h < expected_rows || kps.w < 10)
        {
            err = std::string("FaceEngine: SCRFD output tensor shape mismatch for stride ") + std::to_string(sp.stride);
            return false;
        }
        const float* score_ptr = scores;

        for (int y = 0; y < grid_h; ++y)
        {
            const float cy = static_cast<float>(y * sp.stride);
            for (int x = 0; x < grid_w; ++x)
            {
                const float cx = static_cast<float>(x * sp.stride);
                for (int a = 0; a < num_anchors; ++a)
                {
                    const int idx = (y * grid_w + x) * num_anchors + a;
                    const float sc = score_ptr[idx];
                    if (sc < score_thresh)
                        continue;

                    const float* bb = bboxes.row(idx);
                    const float* kp = kps.row(idx);

                    ScrfdCandidate c;
                    c.score = sc;
                    c.x1 = std::clamp((cx - bb[0] * sp.stride) / det_scale, 0.0f, static_cast<float>(img.width));
                    c.y1 = std::clamp((cy - bb[1] * sp.stride) / det_scale, 0.0f, static_cast<float>(img.height));
                    c.x2 = std::clamp((cx + bb[2] * sp.stride) / det_scale, 0.0f, static_cast<float>(img.width));
                    c.y2 = std::clamp((cy + bb[3] * sp.stride) / det_scale, 0.0f, static_cast<float>(img.height));
                    for (int k = 0; k < 5; ++k)
                    {
                        c.kps[k * 2] = (cx + kp[k * 2] * sp.stride) / det_scale;
                        c.kps[k * 2 + 1] = (cy + kp[k * 2 + 1] * sp.stride) / det_scale;
                    }
                    proposals.push_back(c);
                }
            }
        }
    }

    std::sort(proposals.begin(), proposals.end(), [](const ScrfdCandidate& a, const ScrfdCandidate& b) {
        return a.score > b.score;
    });

    std::vector<ScrfdCandidate> kept;
    const int max_faces = req.max_faces > 0 ? req.max_faces : 16;
    for (const auto& cand : proposals)
    {
        bool suppressed = false;
        for (const auto& prev : kept)
        {
            if (compute_iou(cand, prev) > nms_thresh)
            {
                suppressed = true;
                break;
            }
        }
        if (!suppressed)
        {
            kept.push_back(cand);
            if (static_cast<int>(kept.size()) >= max_faces)
                break;
        }
    }
    out.timings.detect_ms = elapsed_ms(t_det);

    // 2. Align each detected face to 112x112 and run dual-core ViT + CNN embeddings.
    const float rec_mean[3] = {127.5f, 127.5f, 127.5f};
    const float rec_norm[3] = {1.0f / 127.5f, 1.0f / 127.5f, 1.0f / 127.5f};
    std::vector<uint8_t> aligned_rgb;

    for (const auto& c : kept)
    {
        DetectedFace f;
        f.x1 = c.x1;
        f.y1 = c.y1;
        f.x2 = c.x2;
        f.y2 = c.y2;
        f.det_score = c.score;
        f.face_height_ratio = img.height > 0 ? ((c.y2 - c.y1) / static_cast<float>(img.height)) : 0.0f;
        f.landmarks = c.kps;

        if (req.extract_embeddings)
        {
            align_face_112(img.rgb.data(), img.width, img.height, c.kps, aligned_rgb);
            ncnn::Mat aligned_mat = ncnn::Mat::from_pixels(aligned_rgb.data(), ncnn::Mat::PIXEL_RGB, 112, 112);
            aligned_mat.substract_mean_normalize(rec_mean, rec_norm);

            if (has_vit_)
            {
                const auto t_v = Clock::now();
                if (!run_recognizer(net_vit_, aligned_mat, f.vit_embedding, f.vit_raw_norm, err))
                    return false;
                out.timings.vit_ms += elapsed_ms(t_v);
            }
            if (has_cnn_)
            {
                const auto t_c = Clock::now();
                if (!run_recognizer(net_cnn_, aligned_mat, f.cnn_embedding, f.cnn_raw_norm, err))
                    return false;
                out.timings.cnn_ms += elapsed_ms(t_c);
            }
        }

        out.faces.push_back(std::move(f));
    }

    if (!config_.keep_resident)
    {
        unload();
    }

    out.timings.total_ms = elapsed_ms(t_total);
    return true;
}

} // namespace qwenimage
