#include "vae_ops.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "layer.h"

#if NCNN_VULKAN
#include "command.h"
#include "gpu.h"
#include "pipeline.h"
#endif

namespace qwenimage {

#if NCNN_VULKAN

static std::mutex g_vae_ops_pipe_mu;
static std::unordered_map<std::string, ncnn::Pipeline*> g_vae_ops_pipe_cache;

static ncnn::Pipeline* get_or_build_vae_pipe(
    const ncnn::VulkanDevice* vkdev,
    const ncnn::Option& opt,
    const char* tag,
    const char* glsl_src,
    int lx, int ly, int lz)
{
    char key_buf[256];
    std::snprintf(key_buf, sizeof(key_buf), "%p|%s|%d|%d|%d|%d|%d|%d|%d|%d|%d|%d",
        (const void*)vkdev, tag,
        int(opt.use_bf16_storage), int(opt.use_bf16_packed),
        int(opt.use_fp16_storage), int(opt.use_fp16_packed), int(opt.use_fp16_arithmetic),
        int(opt.use_int8_storage), int(opt.use_shader_local_memory), lx, ly, lz);
    const std::string key(key_buf);

    {
        std::lock_guard<std::mutex> lock(g_vae_ops_pipe_mu);
        auto it = g_vae_ops_pipe_cache.find(key);
        if (it != g_vae_ops_pipe_cache.end())
            return it->second;
    }

    std::vector<uint32_t> spirv;
    if (ncnn::compile_spirv_module(glsl_src, opt, spirv) != 0)
        return nullptr;

    ncnn::Pipeline* pipe = new ncnn::Pipeline(vkdev);
    pipe->set_local_size_xyz(lx, ly, lz);
    if (pipe->create(spirv.data(), spirv.size() * 4, std::vector<ncnn::vk_specialization_type>()) != 0)
    {
        delete pipe;
        return nullptr;
    }

    std::lock_guard<std::mutex> lock(g_vae_ops_pipe_mu);
    auto [it, inserted] = g_vae_ops_pipe_cache.emplace(key, pipe);
    if (!inserted)
    {
        delete pipe;
        return it->second;
    }
    return pipe;
}

void clear_vae_ops_pipeline_cache()
{
    std::lock_guard<std::mutex> lock(g_vae_ops_pipe_mu);
    for (auto& kv : g_vae_ops_pipe_cache)
        delete kv.second;
    g_vae_ops_pipe_cache.clear();
}

#endif // NCNN_VULKAN

// ============================================================================
// 1. QwenVaeNormScaleSwish
//    Normalize(across_spatial=0, across_channel=1, channel_shared=1, eps_mode=1)
//    + Scale(no bias) [+ Swish]
//    Input/Output: 3D [w, h, c] (flattened h*d supported), pack1/pack4(+ CPU any pack)
// ============================================================================

static const char* k_vae_ns_swish_p1_shader = R"GLSL(
#version 450

layout(binding = 0) buffer bottom_top_blob { sfp bottom_top_blob_data[]; };
layout(binding = 1) readonly buffer scale_blob { float scale_data[]; };

layout(push_constant) uniform parameter
{
    int w;
    int h;
    int c;
    int cstep;
    float eps;
    int has_swish;
    int eps_mode;
} p;

void main()
{
    const int gx = int(gl_GlobalInvocationID.x);
    const int gy = int(gl_GlobalInvocationID.y);
    if (gx >= p.w || gy >= p.h)
        return;

    const int spatial = gy * p.w + gx;

    float ssum = 0.0;
    for (int q = 0; q < p.c; ++q)
    {
        const int gi = q * p.cstep + spatial;
        const float v = float(buffer_ld1(bottom_top_blob_data, gi));
        ssum += v * v;
    }

    float inv_norm;
    if (p.eps_mode == 0)
        inv_norm = 1.0 / sqrt(ssum + p.eps);
    else if (p.eps_mode == 1)
        inv_norm = 1.0 / max(sqrt(ssum), p.eps);
    else
        inv_norm = 1.0 / sqrt(max(ssum, p.eps));

    for (int q = 0; q < p.c; ++q)
    {
        const int gi = q * p.cstep + spatial;
        const float v = float(buffer_ld1(bottom_top_blob_data, gi));
        float y = v * inv_norm * scale_data[q];
        if (p.has_swish != 0)
            y = y / (1.0 + exp(-y));
        buffer_st1(bottom_top_blob_data, gi, afp(y));
    }
}
)GLSL";

static const char* k_vae_ns_swish_p4_shader = R"GLSL(
#version 450

layout(binding = 0) buffer bottom_top_blob { sfpvec4 bottom_top_blob_data[]; };
layout(binding = 1) readonly buffer scale_blob { float scale_data[]; };

layout(push_constant) uniform parameter
{
    int w;
    int h;
    int c;
    int cstep;
    float eps;
    int has_swish;
    int eps_mode;
} p;

void main()
{
    const int gx = int(gl_GlobalInvocationID.x);
    const int gy = int(gl_GlobalInvocationID.y);
    if (gx >= p.w || gy >= p.h)
        return;

    const int spatial = gy * p.w + gx;

    float ssum = 0.0;
    for (int q = 0; q < p.c; ++q)
    {
        const int gi = q * p.cstep + spatial;
        const vec4 v = vec4(buffer_ld4(bottom_top_blob_data, gi));
        ssum += v.r * v.r + v.g * v.g + v.b * v.b + v.a * v.a;
    }

    float inv_norm;
    if (p.eps_mode == 0)
        inv_norm = 1.0 / sqrt(ssum + p.eps);
    else if (p.eps_mode == 1)
        inv_norm = 1.0 / max(sqrt(ssum), p.eps);
    else
        inv_norm = 1.0 / sqrt(max(ssum, p.eps));

    for (int q = 0; q < p.c; ++q)
    {
        const int gi = q * p.cstep + spatial;
        const vec4 v = vec4(buffer_ld4(bottom_top_blob_data, gi));
        const int sb = q * 4;
        const vec4 sc = vec4(scale_data[sb + 0], scale_data[sb + 1], scale_data[sb + 2], scale_data[sb + 3]);
        vec4 y = v * inv_norm * sc;
        if (p.has_swish != 0)
            y = y / (vec4(1.0) + exp(-y));
        buffer_st4(bottom_top_blob_data, gi, afpvec4(y));
    }
}
)GLSL";

class QwenVaeNormScaleSwish : public ncnn::Layer
{
public:
    QwenVaeNormScaleSwish()
    {
        one_blob_only = true;
        support_inplace = true;
        support_packing = true;
        support_bf16_storage = true;
        support_fp16_storage = true;
        support_vulkan = true;
        support_vulkan_packing = true;
    }

    int load_param(const ncnn::ParamDict& pd) override
    {
        channels_ = pd.get(0, 0);
        eps_ = pd.get(1, 0.0001f);
        has_swish_ = pd.get(2, 0);
        eps_mode_ = pd.get(3, 1);

        if (channels_ <= 0 || (has_swish_ != 0 && has_swish_ != 1))
            return -1;

        return 0;
    }

    int load_model(const ncnn::ModelBin& mb) override
    {
        // Consume weights in the exact original Normalize -> Scale order:
        // Normalize: mb.load(1, 1) -> 1 float (channel_shared scale_data[0])
        // Scale:     mb.load(channels_, 1) -> C floats
        ncnn::Mat norm_scale = mb.load(1, 1);
        if (norm_scale.empty())
            return -100;

        ncnn::Mat scale = mb.load(channels_, 1);
        if (scale.empty())
            return -100;

        const float norm_s = static_cast<const float*>(norm_scale.data)[0];
        const float* src = static_cast<const float*>(scale.data);

        scale_data_.create(channels_, (size_t)4u);
        if (scale_data_.empty())
            return -100;

        float* dst = static_cast<float*>(scale_data_.data);
        for (int i = 0; i < channels_; i++)
            dst[i] = norm_s * src[i];

        return 0;
    }

    int forward_inplace(ncnn::Mat& bottom_top_blob, const ncnn::Option& opt) const override
    {
        if (bottom_top_blob.dims != 3 && bottom_top_blob.dims != 4)
            return -1;
        if (scale_data_.empty())
            return -1;

        const int w = bottom_top_blob.w;
        const int h = bottom_top_blob.h;
        const int d = bottom_top_blob.d;
        const int channels = bottom_top_blob.c;
        const int elempack = bottom_top_blob.elempack;
        if (elempack <= 0 || channels * elempack != channels_)
            return -1;

        const size_t elemsize = bottom_top_blob.elemsize;
        const size_t lane_size = elemsize / (size_t)elempack;
        if (lane_size != 2u && lane_size != 4u)
            return -1;

        const bool is_bf16 = (lane_size == 2u) && opt.use_bf16_storage;
        const int size = w * h * d;
        const size_t cstep_bytes = bottom_top_blob.cstep * elemsize;
        const float* scale = static_cast<const float*>(scale_data_.data);
        unsigned char* base = static_cast<unsigned char*>(bottom_top_blob.data);

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int i = 0; i < size; i++)
        {
            const size_t pixel_off = (size_t)i * elemsize;

            float ssum = 0.f;
            for (int q = 0; q < channels; q++)
            {
                const unsigned char* pptr = base + (size_t)q * cstep_bytes + pixel_off;
                for (int k = 0; k < elempack; k++)
                {
                    const float v = vae_load_lane(pptr + (size_t)k * lane_size, lane_size, is_bf16);
                    ssum += v * v;
                }
            }

            float inv_norm;
            if (eps_mode_ == 0)
                inv_norm = 1.f / sqrtf(ssum + eps_);
            else if (eps_mode_ == 1)
                inv_norm = 1.f / std::max(sqrtf(ssum), eps_);
            else
                inv_norm = 1.f / sqrtf(std::max(ssum, eps_));

            for (int q = 0; q < channels; q++)
            {
                unsigned char* pptr = base + (size_t)q * cstep_bytes + pixel_off;
                const int ch_base = q * elempack;
                for (int k = 0; k < elempack; k++)
                {
                    unsigned char* lp = pptr + (size_t)k * lane_size;
                    const float v = vae_load_lane(lp, lane_size, is_bf16);
                    float y = v * inv_norm * scale[ch_base + k];
                    if (has_swish_)
                        y = y / (1.f + expf(-y));
                    vae_store_lane(lp, y, lane_size, is_bf16);
                }
            }
        }

        return 0;
    }

#if NCNN_VULKAN
    int create_pipeline(const ncnn::Option& opt) override
    {
        if (!opt.use_vulkan_compute)
            return 0;

        pipe_p1_ = get_or_build_vae_pipe(vkdev, opt, "vae_ns_p1", k_vae_ns_swish_p1_shader, 8, 8, 1);
        pipe_p4_ = get_or_build_vae_pipe(vkdev, opt, "vae_ns_p4", k_vae_ns_swish_p4_shader, 8, 8, 1);
        return (pipe_p1_ && pipe_p4_) ? 0 : -1;
    }

    int destroy_pipeline(const ncnn::Option&) override
    {
        pipe_p1_ = nullptr;
        pipe_p4_ = nullptr;
        scale_vk_.release();
        return 0;
    }

    int upload_model(ncnn::VkTransfer& cmd, const ncnn::Option& opt) override
    {
        if (scale_data_.empty())
            return -100;

        // Keep merged scale as exact float32 on GPU (pack1/pack4 shaders index it per channel).
        ncnn::Option raw_opt = opt;
        raw_opt.use_bf16_storage = false;
        raw_opt.use_bf16_packed = false;
        raw_opt.use_fp16_storage = false;
        raw_opt.use_fp16_packed = false;
        raw_opt.use_packing_layout = false;

        cmd.record_upload(scale_data_, scale_vk_, raw_opt);
        if (scale_vk_.empty())
            return -100;

        return 0;
    }

    int forward_inplace(ncnn::VkMat& bottom_top_blob, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override
    {
        if (bottom_top_blob.dims != 3 && bottom_top_blob.dims != 4)
            return -1;
        if (scale_vk_.empty())
            return -1;

        const int w = bottom_top_blob.w;
        const int h = bottom_top_blob.h * bottom_top_blob.d;
        const int channels = bottom_top_blob.c;
        const int elempack = bottom_top_blob.elempack;
        if (elempack != 1 && elempack != 4)
            return -1;
        if (channels * elempack != channels_)
            return -1;

        ncnn::Pipeline* pipe = (elempack == 4) ? pipe_p4_ : pipe_p1_;
        if (!pipe)
            return -1;

        std::vector<ncnn::VkMat> bindings(2);
        bindings[0] = bottom_top_blob;
        bindings[1] = scale_vk_;

        std::vector<ncnn::vk_constant_type> constants(7);
        constants[0].i = w;
        constants[1].i = h;
        constants[2].i = channels;
        constants[3].i = (int)bottom_top_blob.cstep;
        constants[4].f = eps_;
        constants[5].i = has_swish_;
        constants[6].i = eps_mode_;

        ncnn::VkMat dispatcher;
        dispatcher.w = w;
        dispatcher.h = h;
        dispatcher.d = 1;
        dispatcher.c = 1;
        cmd.record_pipeline(pipe, bindings, constants, dispatcher);
        return 0;
    }

private:
    ncnn::VkMat scale_vk_;
    ncnn::Pipeline* pipe_p1_ = nullptr;
    ncnn::Pipeline* pipe_p4_ = nullptr;
#endif

private:
    static inline float vae_load_lane(const unsigned char* p, size_t lane_size, bool is_bf16)
    {
        if (lane_size == 4u)
        {
            float v;
            std::memcpy(&v, p, 4);
            return v;
        }
        unsigned short u;
        std::memcpy(&u, p, 2);
        return is_bf16 ? ncnn::bfloat16_to_float32(u) : ncnn::float16_to_float32(u);
    }

    static inline void vae_store_lane(unsigned char* p, float v, size_t lane_size, bool is_bf16)
    {
        if (lane_size == 4u)
        {
            std::memcpy(p, &v, 4);
            return;
        }
        const unsigned short u = is_bf16 ? ncnn::float32_to_bfloat16(v) : ncnn::float32_to_float16(v);
        std::memcpy(p, &u, 2);
    }

    int channels_ = 0;
    float eps_ = 0.0001f;
    int has_swish_ = 0;
    int eps_mode_ = 1;
    ncnn::Mat scale_data_;
};

static ncnn::Layer* qwen_vae_norm_scale_swish_creator(void*)
{
    return new QwenVaeNormScaleSwish();
}

void register_vae_ops(ncnn::Net& net)
{
    net.register_custom_layer("QwenVaeNormScaleSwish", qwen_vae_norm_scale_swish_creator);
}

// ============================================================================
// 2. Runtime VAE param rewriter (zero .bin weight order changes)
// ============================================================================

namespace {

struct VaeParamNode
{
    std::string type;
    std::string name;
    int bottom_count = 0;
    int top_count = 0;
    std::vector<std::string> bottoms;
    std::vector<std::string> tops;
    std::vector<std::string> attrs;
    bool removed = false;

    std::string serialize() const
    {
        std::ostringstream os;
        os << type << ' ' << name << ' ' << bottom_count << ' ' << top_count;
        for (const auto& b : bottoms) os << ' ' << b;
        for (const auto& t : tops) os << ' ' << t;
        for (const auto& a : attrs) os << ' ' << a;
        return os.str();
    }
};

bool parse_vae_param_node(const std::string& line, VaeParamNode& node)
{
    std::istringstream ss(line);
    std::vector<std::string> tok;
    std::string t;
    while (ss >> t) tok.push_back(t);
    if (tok.size() < 4)
        return false;
    node.type = tok[0];
    node.name = tok[1];
    node.bottom_count = std::atoi(tok[2].c_str());
    node.top_count = std::atoi(tok[3].c_str());
    const size_t min_tok = 4 + (size_t)node.bottom_count + (size_t)node.top_count;
    if (node.bottom_count < 0 || node.top_count < 0 || tok.size() < min_tok)
        return false;
    node.bottoms.assign(tok.begin() + 4, tok.begin() + 4 + node.bottom_count);
    node.tops.assign(tok.begin() + 4 + node.bottom_count, tok.begin() + min_tok);
    node.attrs.assign(tok.begin() + min_tok, tok.end());
    return true;
}

const std::string* find_vae_attr(const VaeParamNode& n, const char* key)
{
    const size_t klen = std::strlen(key);
    for (const auto& a : n.attrs)
    {
        if (a.size() > klen && a[klen] == '=' && a.compare(0, klen, key) == 0)
            return &a;
    }
    return nullptr;
}

bool vae_attrs_within(const VaeParamNode& n, const char* const* allowed, size_t count)
{
    for (const auto& a : n.attrs)
    {
        const size_t eq = a.find('=');
        if (eq == std::string::npos)
            return false;
        const std::string key = a.substr(0, eq);
        bool ok = false;
        for (size_t i = 0; i < count; i++)
        {
            if (key == allowed[i])
            {
                ok = true;
                break;
            }
        }
        if (!ok)
            return false;
    }
    return true;
}

bool parse_attr_int(const std::string& token, int& out)
{
    const size_t eq = token.find('=');
    if (eq == std::string::npos)
        return false;
    const char* s = token.c_str() + eq + 1;
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (!end || *end != '\0')
        return false;
    out = (int)v;
    return true;
}

bool parse_attr_float(const std::string& token, float& out)
{
    const size_t eq = token.find('=');
    if (eq == std::string::npos)
        return false;
    const char* s = token.c_str() + eq + 1;
    char* end = nullptr;
    const float v = std::strtof(s, &end);
    if (!end || *end != '\0')
        return false;
    out = v;
    return true;
}

bool parse_vae_normalize(const VaeParamNode& n, float& eps_out)
{
    if (n.type != "Normalize" || n.bottom_count != 1 || n.top_count != 1)
        return false;
    static const char* const allowed[] = {"0", "1", "2", "3", "4", "9"};
    if (!vae_attrs_within(n, allowed, 6))
        return false;

    int across_spatial = 0;
    int across_channel = 1;
    int channel_shared = 0;
    int scale_data_size = 0;
    int eps_mode = 0;
    float eps = 0.0001f;

    const std::string* a;
    if ((a = find_vae_attr(n, "0")) && !parse_attr_int(*a, across_spatial)) return false;
    if ((a = find_vae_attr(n, "4")) && !parse_attr_int(*a, across_channel)) return false;
    if ((a = find_vae_attr(n, "1")) && !parse_attr_int(*a, channel_shared)) return false;
    if ((a = find_vae_attr(n, "2")) && !parse_attr_float(*a, eps)) return false;
    if ((a = find_vae_attr(n, "3")) && !parse_attr_int(*a, scale_data_size)) return false;
    if ((a = find_vae_attr(n, "9")) && !parse_attr_int(*a, eps_mode)) return false;

    if (across_spatial != 0 || across_channel != 1 || channel_shared != 1
        || scale_data_size != 1 || eps_mode != 1)
        return false;

    eps_out = eps;
    return true;
}

bool parse_vae_scale(const VaeParamNode& n, int& channels_out)
{
    if (n.type != "Scale" || n.bottom_count != 1 || n.top_count != 1)
        return false;
    static const char* const allowed[] = {"0", "1"};
    if (!vae_attrs_within(n, allowed, 2))
        return false;

    const std::string* a0 = find_vae_attr(n, "0");
    if (!a0)
        return false;
    int scale_data_size = 0;
    if (!parse_attr_int(*a0, scale_data_size) || scale_data_size <= 0)
        return false;

    int bias_term = 0;
    const std::string* a1 = find_vae_attr(n, "1");
    if (a1 && !parse_attr_int(*a1, bias_term))
        return false;
    if (bias_term != 0)
        return false;

    channels_out = scale_data_size;
    return true;
}

} // namespace

bool rewrite_qwen_vae_fused_param(std::string& param)
{
    const char* no_fuse = std::getenv("QWEN_NO_VAE_FUSE");
    if (no_fuse && no_fuse[0] != '\0' && std::strcmp(no_fuse, "0") != 0)
    {
        fprintf(stderr, "[QwenVaeFused] NormScaleSwish=0 (disabled by QWEN_NO_VAE_FUSE)\n");
        return true;
    }

    std::istringstream in(param);
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(in, line))
    {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        if (!line.empty())
            lines.push_back(line);
    }
    if (lines.size() < 3)
        return false;

    std::vector<VaeParamNode> nodes;
    nodes.reserve(lines.size() - 2);
    for (size_t i = 2; i < lines.size(); ++i)
    {
        VaeParamNode n;
        if (!parse_vae_param_node(lines[i], n))
            return false;
        nodes.push_back(std::move(n));
    }

    std::unordered_map<std::string, int> bottom_use;
    for (const auto& n : nodes)
    {
        for (const auto& b : n.bottoms)
            bottom_use[b]++;
    }

    int fused_total = 0;
    int fused_swish = 0;

    for (size_t i = 0; i + 1 < nodes.size(); ++i)
    {
        if (nodes[i].removed || nodes[i + 1].removed)
            continue;
        if (nodes[i].type != "Normalize" || nodes[i + 1].type != "Scale")
            continue;

        float eps = 0.0001f;
        if (!parse_vae_normalize(nodes[i], eps))
            continue;
        if (nodes[i + 1].bottoms[0] != nodes[i].tops[0])
            continue;
        if (bottom_use[nodes[i].tops[0]] != 1)
            continue;

        int channels = 0;
        if (!parse_vae_scale(nodes[i + 1], channels))
            continue;

        bool has_swish = false;
        size_t swish_idx = 0;
        if (i + 2 < nodes.size() && !nodes[i + 2].removed
            && nodes[i + 2].type == "Swish"
            && nodes[i + 2].bottom_count == 1 && nodes[i + 2].top_count == 1
            && nodes[i + 2].attrs.empty()
            && nodes[i + 2].bottoms[0] == nodes[i + 1].tops[0]
            && bottom_use[nodes[i + 1].tops[0]] == 1)
        {
            has_swish = true;
            swish_idx = i + 2;
        }

        char eps_buf[64];
        std::snprintf(eps_buf, sizeof(eps_buf), "1=%.9g", eps);

        VaeParamNode fused;
        fused.type = "QwenVaeNormScaleSwish";
        fused.name = nodes[i].name + "_fused";
        fused.bottom_count = 1;
        fused.top_count = 1;
        fused.bottoms = {nodes[i].bottoms[0]};
        fused.tops = {has_swish ? nodes[swish_idx].tops[0] : nodes[i + 1].tops[0]};
        fused.attrs = {
            "0=" + std::to_string(channels),
            eps_buf,
            std::string("2=") + (has_swish ? "1" : "0"),
            "3=1"
        };

        nodes[i] = std::move(fused);
        nodes[i + 1].removed = true;
        if (has_swish)
        {
            nodes[swish_idx].removed = true;
            fused_swish++;
        }
        fused_total++;
    }

    if (fused_total == 0)
    {
        fprintf(stderr, "[QwenVaeFused] NormScaleSwish=0 (layers %zu unchanged)\n", nodes.size());
        return true;
    }

    int final_layers = 0;
    std::unordered_map<std::string, int> blob_ids;
    std::ostringstream body;
    for (const auto& n : nodes)
    {
        if (n.removed)
            continue;
        final_layers++;
        for (const auto& b : n.bottoms) blob_ids.emplace(b, (int)blob_ids.size());
        for (const auto& t : n.tops) blob_ids.emplace(t, (int)blob_ids.size());
        body << n.serialize() << '\n';
    }

    std::ostringstream out;
    out << lines[0] << '\n' << final_layers << ' ' << blob_ids.size() << '\n' << body.str();
    param = out.str();

    fprintf(stderr, "[QwenVaeFused] NormScaleSwish=%d (swish=%d, layers %zu -> %d)\n",
        fused_total, fused_swish, nodes.size(), final_layers);
    return true;
}

} // namespace qwenimage
