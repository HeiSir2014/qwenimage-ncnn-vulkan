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

static const char* k_vae_add_ns_swish_p1_shader = R"GLSL(
#version 450

layout(binding = 0) readonly buffer a_blob { sfp a_data[]; };
layout(binding = 1) readonly buffer b_blob { sfp b_data[]; };
layout(binding = 2) buffer sum_blob { sfp sum_data[]; };
layout(binding = 3) buffer act_blob { sfp act_data[]; };
layout(binding = 4) readonly buffer scale_blob { float scale_data[]; };

layout(push_constant) uniform parameter
{
    int w;
    int h;
    int c;
    int a_cstep;
    int b_cstep;
    int sum_cstep;
    int act_cstep;
    float eps;
    int has_swish;
    int eps_mode;
    int has_sum_out;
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
        const float va = float(buffer_ld1(a_data, q * p.a_cstep + spatial));
        const float vb = float(buffer_ld1(b_data, q * p.b_cstep + spatial));
        const float s = va + vb;
        if (p.has_sum_out != 0)
            buffer_st1(sum_data, q * p.sum_cstep + spatial, afp(s));
        ssum += s * s;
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
        float s;
        if (p.has_sum_out != 0)
            s = float(buffer_ld1(sum_data, q * p.sum_cstep + spatial));
        else
            s = float(buffer_ld1(a_data, q * p.a_cstep + spatial))
              + float(buffer_ld1(b_data, q * p.b_cstep + spatial));
        float y = s * inv_norm * scale_data[q];
        if (p.has_swish != 0)
            y = y / (1.0 + exp(-y));
        buffer_st1(act_data, q * p.act_cstep + spatial, afp(y));
    }
}
)GLSL";

static const char* k_vae_add_ns_swish_p4_shader = R"GLSL(
#version 450

layout(binding = 0) readonly buffer a_blob { sfpvec4 a_data[]; };
layout(binding = 1) readonly buffer b_blob { sfpvec4 b_data[]; };
layout(binding = 2) buffer sum_blob { sfpvec4 sum_data[]; };
layout(binding = 3) writeonly buffer act_blob { sfpvec4 act_data[]; };
layout(binding = 4) readonly buffer scale_blob { float scale_data[]; };

layout(push_constant) uniform parameter
{
    int w;
    int h;
    int c;
    int a_cstep;
    int b_cstep;
    int sum_cstep;
    int act_cstep;
    float eps;
    int has_swish;
    int eps_mode;
    int has_sum_out;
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
        const vec4 va = vec4(buffer_ld4(a_data, q * p.a_cstep + spatial));
        const vec4 vb = vec4(buffer_ld4(b_data, q * p.b_cstep + spatial));
        const vec4 s = va + vb;
        if (p.has_sum_out != 0)
            buffer_st4(sum_data, q * p.sum_cstep + spatial, afpvec4(s));
        ssum += dot(s, s);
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
        vec4 s;
        if (p.has_sum_out != 0)
            s = vec4(buffer_ld4(sum_data, q * p.sum_cstep + spatial));
        else
            s = vec4(buffer_ld4(a_data, q * p.a_cstep + spatial))
              + vec4(buffer_ld4(b_data, q * p.b_cstep + spatial));
        const int sb = q * 4;
        const vec4 sc = vec4(scale_data[sb + 0], scale_data[sb + 1], scale_data[sb + 2], scale_data[sb + 3]);
        vec4 y = s * inv_norm * sc;
        if (p.has_swish != 0)
            y = y / (vec4(1.0) + exp(-y));
        buffer_st4(act_data, q * p.act_cstep + spatial, afpvec4(y));
    }
}
)GLSL";

// ============================================================================
// 2. QwenVaeFlashAttention
//    Fuses Reshape + Permute + Slice(Q,K,V) + SDPA + Squeeze + Permute + Reshape
//    for single-head wide VAE bottleneck attention (C=1152 decoder / C=768 encoder).
//    Input:  3D [w, h, 3*C] (pack4 or pack1)
//    Output: 3D [w, h, C]   (matching elempack)
//    O(N) memory (zero N*N attention matrix), exact FP32 online-softmax accum.
// ============================================================================

static const char* k_vae_flash_attn_p4_shader = R"GLSL(
#version 450

layout(binding = 0) readonly buffer in_blob { sfpvec4 in_data[]; };
layout(binding = 1) writeonly buffer out_blob { sfpvec4 out_data[]; };

layout(push_constant) uniform parameter
{
    int N;
    int c4;
    int in_cstep;
    int out_cstep;
    float scale;
} p;

// 256 threads = (32 channel lanes) x (8 queries per workgroup).
// Total shared memory: 32*9*16 (4608B) + 8*8*32*4 (8192B) + 352B = 13,152B (< 16KB).
shared vec4 smem_kv[32][9];
shared float red_smem[8][8][32];
shared float p_smem[8][8];
shared float m_smem[8];
shared float l_smem[8];
shared float alpha_smem[8];

void main()
{
    const int tx = int(gl_LocalInvocationID.x); // 0..31 (channel stripe)
    const int ty = int(gl_LocalInvocationID.y); // 0..7  (query within block)
    const int tid = ty * 32 + tx;               // 0..255
    const int qi = int(gl_WorkGroupID.y) * 8 + ty;

    const int k_loc = tid & 7;   // 0..7  (coalesced spatial stride)
    const int c_loc = tid >> 3;  // 0..31 (channel stripe)

    // Supports C4 <= 288 (C <= 1152) in registers with zero spill.
    const int n_reg = (p.c4 + 31) >> 5;
    vec4 q_reg[9];
    vec4 o_reg[9];

    for (int r = 0; r < 9; ++r)
    {
        q_reg[r] = vec4(0.0);
        o_reg[r] = vec4(0.0);
    }

    if (qi < p.N)
    {
        for (int r = 0; r < n_reg; ++r)
        {
            const int c_q = r * 32 + tx;
            if (c_q < p.c4)
                q_reg[r] = vec4(buffer_ld4(in_data, c_q * p.in_cstep + qi));
        }
    }

    if (tx == 0)
    {
        m_smem[ty] = -1.0e30;
        l_smem[ty] = 0.0;
    }
    barrier();

    for (int kv_base = 0; kv_base < p.N; kv_base += 8)
    {
        const int k_valid = min(8, p.N - kv_base);

        float partial[8];
        for (int k = 0; k < 8; ++k)
            partial[k] = 0.0;

        // 1. Tile K across channels and accumulate partial Q.K dot products
        for (int r = 0; r < n_reg; ++r)
        {
            const int c_q = r * 32 + c_loc;
            const int k_pos = kv_base + k_loc;
            vec4 kv = vec4(0.0);
            if (c_q < p.c4 && k_pos < p.N)
                kv = vec4(buffer_ld4(in_data, (p.c4 + c_q) * p.in_cstep + k_pos));
            smem_kv[c_loc][k_loc] = kv;
            barrier();

            if (qi < p.N && (r * 32 + tx) < p.c4)
            {
                const vec4 qv = q_reg[r];
                for (int k = 0; k < 8; ++k)
                    partial[k] += dot(qv, smem_kv[tx][k]);
            }
            barrier();
        }

        // 2. Reduce partial dots across 32 channel lanes for all 8 keys
        for (int k = 0; k < 8; ++k)
            red_smem[ty][k][tx] = partial[k];
        barrier();

        if (tx < 16)
        {
            for (int k = 0; k < 8; ++k)
                red_smem[ty][k][tx] += red_smem[ty][k][tx + 16];
        }
        barrier();
        if (tx < 8)
        {
            for (int k = 0; k < 8; ++k)
                red_smem[ty][k][tx] += red_smem[ty][k][tx + 8];
        }
        barrier();
        if (tx < 4)
        {
            for (int k = 0; k < 8; ++k)
                red_smem[ty][k][tx] += red_smem[ty][k][tx + 4];
        }
        barrier();
        if (tx < 2)
        {
            for (int k = 0; k < 8; ++k)
                red_smem[ty][k][tx] += red_smem[ty][k][tx + 2];
        }
        barrier();

        // 3. Online-softmax update in FP32
        if (tx == 0)
        {
            float sc[8];
            for (int k = 0; k < k_valid; ++k)
                sc[k] = (red_smem[ty][k][0] + red_smem[ty][k][1]) * p.scale;
            float m_blk = sc[0];
            for (int k = 1; k < k_valid; ++k)
                m_blk = max(m_blk, sc[k]);
            const float m_old = m_smem[ty];
            const float m_new = (kv_base == 0) ? m_blk : max(m_old, m_blk);
            const float alpha = (kv_base == 0) ? 0.0 : exp(m_old - m_new);
            float l_blk = 0.0;
            for (int k = 0; k < k_valid; ++k)
            {
                const float pk = exp(sc[k] - m_new);
                p_smem[ty][k] = pk;
                l_blk += pk;
            }
            for (int k = k_valid; k < 8; ++k)
                p_smem[ty][k] = 0.0;
            alpha_smem[ty] = alpha;
            m_smem[ty] = m_new;
            l_smem[ty] = l_smem[ty] * alpha + l_blk;
        }
        barrier();

        const float alpha = alpha_smem[ty];
        float pk_reg[8];
        for (int k = 0; k < 8; ++k)
            pk_reg[k] = p_smem[ty][k];

        // 4. Tile V across channels and accumulate O = alpha * O + sum_k p_k * V_k
        for (int r = 0; r < n_reg; ++r)
        {
            const int c_q = r * 32 + c_loc;
            const int k_pos = kv_base + k_loc;
            vec4 vv = vec4(0.0);
            if (c_q < p.c4 && k_pos < p.N)
                vv = vec4(buffer_ld4(in_data, (2 * p.c4 + c_q) * p.in_cstep + k_pos));
            smem_kv[c_loc][k_loc] = vv;
            barrier();

            if (qi < p.N && (r * 32 + tx) < p.c4)
            {
                vec4 acc = o_reg[r] * alpha;
                for (int k = 0; k < 8; ++k)
                    acc += pk_reg[k] * smem_kv[tx][k];
                o_reg[r] = acc;
            }
            barrier();
        }
    }

    if (qi < p.N)
    {
        const float inv_l = 1.0 / max(l_smem[ty], 1.0e-30);
        for (int r = 0; r < n_reg; ++r)
        {
            const int c_q = r * 32 + tx;
            if (c_q < p.c4)
                buffer_st4(out_data, c_q * p.out_cstep + qi, afpvec4(o_reg[r] * inv_l));
        }
    }
}
)GLSL";

// Tiled shared-memory online-softmax FlashAttention for pack1 (C <= 1152).
// Mirrors k_vae_flash_attn_p4_shader with (32, 8, 1) workgroups so Q*K^T is computed
// once per KV tile in shared memory instead of recomputing per output channel chunk.
static const char* k_vae_flash_attn_p1_shader = R"GLSL(
#version 450

layout(binding = 0) readonly buffer in_blob { sfp in_data[]; };
layout(binding = 1) buffer out_blob { sfp out_data[]; };

layout(push_constant) uniform parameter
{
    int N;
    int C;
    int in_cstep;
    int out_cstep;
    float scale;
} p;

shared float smem_kv[32][8];
shared float red_smem[8][8][32];
shared float m_smem[8];
shared float l_smem[8];
shared float alpha_smem[8];
shared float p_smem[8][8];

void main()
{
    const int tx = int(gl_LocalInvocationID.x); // 0..31 (channel lane)
    const int ty = int(gl_LocalInvocationID.y); // 0..7  (query within tile)
    const int qi = int(gl_WorkGroupID.y) * 8 + ty;
    const int n_reg = (p.C + 31) >> 5;

    float q_reg[36];
    float o_reg[36];
    for (int r = 0; r < n_reg; ++r)
    {
        const int c_q = r * 32 + tx;
        o_reg[r] = 0.0;
        if (qi < p.N && c_q < p.C)
            q_reg[r] = float(buffer_ld1(in_data, c_q * p.in_cstep + qi));
        else
            q_reg[r] = 0.0;
    }

    if (tx == 0)
    {
        m_smem[ty] = 0.0;
        l_smem[ty] = 0.0;
    }
    barrier();

    const int flat_tid = ty * 32 + tx;
    const int c_loc = flat_tid >> 3;  // 0..31
    const int k_loc = flat_tid & 7;   // 0..7

    for (int kv_base = 0; kv_base < p.N; kv_base += 8)
    {
        const int k_valid = min(8, p.N - kv_base);

        float partial[8];
        for (int k = 0; k < 8; ++k)
            partial[k] = 0.0;

        for (int r = 0; r < n_reg; ++r)
        {
            const int c_q = r * 32 + c_loc;
            const int k_pos = kv_base + k_loc;
            float kv = 0.0;
            if (c_q < p.C && k_pos < p.N)
                kv = float(buffer_ld1(in_data, (p.C + c_q) * p.in_cstep + k_pos));
            smem_kv[c_loc][k_loc] = kv;
            barrier();

            const float qv = q_reg[r];
            for (int k = 0; k < 8; ++k)
                partial[k] += qv * smem_kv[tx][k];
            barrier();
        }

        for (int k = 0; k < 8; ++k)
            red_smem[ty][k][tx] = partial[k];
        barrier();

        if (tx < 16)
        {
            for (int k = 0; k < 8; ++k)
                red_smem[ty][k][tx] += red_smem[ty][k][tx + 16];
        }
        barrier();
        if (tx < 8)
        {
            for (int k = 0; k < 8; ++k)
                red_smem[ty][k][tx] += red_smem[ty][k][tx + 8];
        }
        barrier();
        if (tx < 4)
        {
            for (int k = 0; k < 8; ++k)
                red_smem[ty][k][tx] += red_smem[ty][k][tx + 4];
        }
        barrier();
        if (tx < 2)
        {
            for (int k = 0; k < 8; ++k)
                red_smem[ty][k][tx] += red_smem[ty][k][tx + 2];
        }
        barrier();

        if (tx == 0)
        {
            float sc[8];
            for (int k = 0; k < k_valid; ++k)
                sc[k] = (red_smem[ty][k][0] + red_smem[ty][k][1]) * p.scale;
            float m_blk = sc[0];
            for (int k = 1; k < k_valid; ++k)
                m_blk = max(m_blk, sc[k]);
            const float m_old = m_smem[ty];
            const float m_new = (kv_base == 0) ? m_blk : max(m_old, m_blk);
            const float alpha = (kv_base == 0) ? 0.0 : exp(m_old - m_new);
            float l_blk = 0.0;
            for (int k = 0; k < k_valid; ++k)
            {
                const float pk = exp(sc[k] - m_new);
                p_smem[ty][k] = pk;
                l_blk += pk;
            }
            for (int k = k_valid; k < 8; ++k)
                p_smem[ty][k] = 0.0;
            alpha_smem[ty] = alpha;
            m_smem[ty] = m_new;
            l_smem[ty] = l_smem[ty] * alpha + l_blk;
        }
        barrier();

        const float alpha = alpha_smem[ty];
        float pk_reg[8];
        for (int k = 0; k < 8; ++k)
            pk_reg[k] = p_smem[ty][k];

        for (int r = 0; r < n_reg; ++r)
        {
            const int c_q = r * 32 + c_loc;
            const int k_pos = kv_base + k_loc;
            float vv = 0.0;
            if (c_q < p.C && k_pos < p.N)
                vv = float(buffer_ld1(in_data, (2 * p.C + c_q) * p.in_cstep + k_pos));
            smem_kv[c_loc][k_loc] = vv;
            barrier();

            if (qi < p.N && (r * 32 + tx) < p.C)
            {
                float acc = o_reg[r] * alpha;
                for (int k = 0; k < 8; ++k)
                    acc += pk_reg[k] * smem_kv[tx][k];
                o_reg[r] = acc;
            }
            barrier();
        }
    }

    if (qi < p.N)
    {
        const float inv_l = 1.0 / max(l_smem[ty], 1.0e-30);
        for (int r = 0; r < n_reg; ++r)
        {
            const int c_q = r * 32 + tx;
            if (c_q < p.C)
                buffer_st1(out_data, c_q * p.out_cstep + qi, afp(o_reg[r] * inv_l));
        }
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

class QwenVaeAddNormScaleSwish : public ncnn::Layer
{
public:
    QwenVaeAddNormScaleSwish()
    {
        one_blob_only = false;
        support_inplace = false;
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

    int forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs, const ncnn::Option& opt) const override
    {
        if (bottom_blobs.size() != 2 || (top_blobs.size() != 1 && top_blobs.size() != 2))
            return -1;
        const ncnn::Mat& a = bottom_blobs[0];
        const ncnn::Mat& b = bottom_blobs[1];
        if ((a.dims != 3 && a.dims != 4) || a.dims != b.dims || a.w != b.w || a.h != b.h || a.d != b.d
            || a.c != b.c || a.elempack != b.elempack || a.elemsize != b.elemsize)
            return -1;
        if (scale_data_.empty() || a.elempack <= 0 || a.c * a.elempack != channels_)
            return -1;

        const size_t elemsize = a.elemsize;
        const int elempack = a.elempack;
        const size_t lane_size = elemsize / (size_t)elempack;
        if (lane_size != 2u && lane_size != 4u)
            return -1;

        const bool has_sum_out = (top_blobs.size() == 2);
        ncnn::Mat& act_out = has_sum_out ? top_blobs[1] : top_blobs[0];
        if (a.dims == 3)
            act_out.create(a.w, a.h, a.c, elemsize, elempack, opt.blob_allocator);
        else
            act_out.create(a.w, a.h, a.d, a.c, elemsize, elempack, opt.blob_allocator);
        if (act_out.empty())
            return -100;

        ncnn::Mat* sum_out_ptr = nullptr;
        if (has_sum_out)
        {
            ncnn::Mat& sum_out = top_blobs[0];
            if (a.dims == 3)
                sum_out.create(a.w, a.h, a.c, elemsize, elempack, opt.blob_allocator);
            else
                sum_out.create(a.w, a.h, a.d, a.c, elemsize, elempack, opt.blob_allocator);
            if (sum_out.empty())
                return -100;
            sum_out_ptr = &sum_out;
        }

        const bool is_bf16 = (lane_size == 2u) && opt.use_bf16_storage;
        const int size = a.w * a.h * a.d;
        const int channels = a.c;
        const size_t a_cstep_bytes = a.cstep * elemsize;
        const size_t b_cstep_bytes = b.cstep * elemsize;
        const size_t act_cstep_bytes = act_out.cstep * elemsize;
        const size_t sum_cstep_bytes = sum_out_ptr ? sum_out_ptr->cstep * elemsize : 0;
        const float* scale = static_cast<const float*>(scale_data_.data);
        const unsigned char* a_base = static_cast<const unsigned char*>(a.data);
        const unsigned char* b_base = static_cast<const unsigned char*>(b.data);
        unsigned char* act_base = static_cast<unsigned char*>(act_out.data);
        unsigned char* sum_base = sum_out_ptr ? static_cast<unsigned char*>(sum_out_ptr->data) : nullptr;

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int i = 0; i < size; i++)
        {
            const size_t pixel_off = (size_t)i * elemsize;
            float ssum = 0.f;
            for (int q = 0; q < channels; q++)
            {
                const unsigned char* ap = a_base + (size_t)q * a_cstep_bytes + pixel_off;
                const unsigned char* bp = b_base + (size_t)q * b_cstep_bytes + pixel_off;
                unsigned char* sp = sum_base ? (sum_base + (size_t)q * sum_cstep_bytes + pixel_off) : nullptr;
                for (int k = 0; k < elempack; k++)
                {
                    const float s = load_lane(ap + (size_t)k * lane_size, lane_size, is_bf16)
                                  + load_lane(bp + (size_t)k * lane_size, lane_size, is_bf16);
                    if (sp)
                        store_lane(sp + (size_t)k * lane_size, s, lane_size, is_bf16);
                    ssum += s * s;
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
                const unsigned char* ap = a_base + (size_t)q * a_cstep_bytes + pixel_off;
                const unsigned char* bp = b_base + (size_t)q * b_cstep_bytes + pixel_off;
                const unsigned char* sp = sum_base ? (sum_base + (size_t)q * sum_cstep_bytes + pixel_off) : nullptr;
                unsigned char* outp = act_base + (size_t)q * act_cstep_bytes + pixel_off;
                const int ch_base = q * elempack;
                for (int k = 0; k < elempack; k++)
                {
                    const float s = sp
                        ? load_lane(sp + (size_t)k * lane_size, lane_size, is_bf16)
                        : (load_lane(ap + (size_t)k * lane_size, lane_size, is_bf16)
                           + load_lane(bp + (size_t)k * lane_size, lane_size, is_bf16));
                    float y = s * inv_norm * scale[ch_base + k];
                    if (has_swish_)
                        y = y / (1.f + expf(-y));
                    store_lane(outp + (size_t)k * lane_size, y, lane_size, is_bf16);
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
        pipe_p1_ = get_or_build_vae_pipe(vkdev, opt, "vae_add_ns_p1", k_vae_add_ns_swish_p1_shader, 8, 8, 1);
        pipe_p4_ = get_or_build_vae_pipe(vkdev, opt, "vae_add_ns_p4", k_vae_add_ns_swish_p4_shader, 8, 8, 1);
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
        ncnn::Option raw_opt = opt;
        raw_opt.use_bf16_storage = false;
        raw_opt.use_bf16_packed = false;
        raw_opt.use_fp16_storage = false;
        raw_opt.use_fp16_packed = false;
        raw_opt.use_packing_layout = false;
        cmd.record_upload(scale_data_, scale_vk_, raw_opt);
        return scale_vk_.empty() ? -100 : 0;
    }

    int forward(const std::vector<ncnn::VkMat>& bottom_blobs, std::vector<ncnn::VkMat>& top_blobs, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override
    {
        if (bottom_blobs.size() != 2 || (top_blobs.size() != 1 && top_blobs.size() != 2))
            return -1;
        if (scale_vk_.empty())
            return -1;
        const ncnn::VkMat& a = bottom_blobs[0];
        const ncnn::VkMat& b = bottom_blobs[1];
        if ((a.dims != 3 && a.dims != 4) || a.dims != b.dims || a.w != b.w || a.h != b.h || a.d != b.d
            || a.c != b.c || a.elempack != b.elempack || a.elemsize != b.elemsize)
            return -1;
        const int elempack = a.elempack;
        if ((elempack != 1 && elempack != 4) || a.c * elempack != channels_)
            return -1;

        ncnn::Pipeline* pipe = (elempack == 4) ? pipe_p4_ : pipe_p1_;
        if (!pipe)
            return -1;

        const bool has_sum_out = (top_blobs.size() == 2);
        ncnn::VkMat& act_out = has_sum_out ? top_blobs[1] : top_blobs[0];
        if (a.dims == 3)
            act_out.create(a.w, a.h, a.c, a.elemsize, elempack, opt.blob_vkallocator);
        else
            act_out.create(a.w, a.h, a.d, a.c, a.elemsize, elempack, opt.blob_vkallocator);
        if (act_out.empty())
            return -100;

        if (has_sum_out)
        {
            ncnn::VkMat& sum_out = top_blobs[0];
            if (a.dims == 3)
                sum_out.create(a.w, a.h, a.c, a.elemsize, elempack, opt.blob_vkallocator);
            else
                sum_out.create(a.w, a.h, a.d, a.c, a.elemsize, elempack, opt.blob_vkallocator);
            if (sum_out.empty())
                return -100;
        }

        const ncnn::VkMat& sum_bind = has_sum_out ? top_blobs[0] : act_out;
        std::vector<ncnn::VkMat> bindings = {a, b, sum_bind, act_out, scale_vk_};
        std::vector<ncnn::vk_constant_type> constants(11);
        constants[0].i = a.w;
        constants[1].i = a.h * a.d;
        constants[2].i = a.c;
        constants[3].i = (int)a.cstep;
        constants[4].i = (int)b.cstep;
        constants[5].i = (int)sum_bind.cstep;
        constants[6].i = (int)act_out.cstep;
        constants[7].f = eps_;
        constants[8].i = has_swish_;
        constants[9].i = eps_mode_;
        constants[10].i = has_sum_out ? 1 : 0;

        ncnn::VkMat dispatcher;
        dispatcher.w = a.w;
        dispatcher.h = a.h * a.d;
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
    static inline float load_lane(const unsigned char* p, size_t lane_size, bool is_bf16)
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

    static inline void store_lane(unsigned char* p, float v, size_t lane_size, bool is_bf16)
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

class QwenVaeFlashAttention : public ncnn::Layer
{
public:
    QwenVaeFlashAttention()
    {
        one_blob_only = true;
        support_inplace = false;
        support_packing = true;
        support_bf16_storage = true;
        support_fp16_storage = true;
        support_vulkan = true;
        support_vulkan_packing = true;
    }

    int load_param(const ncnn::ParamDict& pd) override
    {
        channels_ = pd.get(0, 0);
        if (channels_ <= 0)
            return -1;
        return 0;
    }

    int forward(const ncnn::Mat& bottom_blob, ncnn::Mat& top_blob, const ncnn::Option& opt) const override
    {
        if (bottom_blob.dims != 3)
            return -1;
        const int elempack = bottom_blob.elempack;
        if (elempack <= 0 || bottom_blob.c * elempack != 3 * channels_ || channels_ % elempack != 0)
            return -1;

        const size_t elemsize = bottom_blob.elemsize;
        const size_t lane_size = elemsize / (size_t)elempack;
        if (lane_size != 2u && lane_size != 4u)
            return -1;

        const int w = bottom_blob.w;
        const int h = bottom_blob.h;
        const int N = w * h;
        const int out_c = channels_ / elempack;
        top_blob.create(w, h, out_c, elemsize, elempack, opt.blob_allocator);
        if (top_blob.empty())
            return -100;

        const bool is_bf16 = (lane_size == 2u) && opt.use_bf16_storage;
        const float scale = 1.f / sqrtf((float)channels_);
        const size_t in_cstep_bytes = bottom_blob.cstep * elemsize;
        const size_t out_cstep_bytes = top_blob.cstep * elemsize;
        const unsigned char* src = static_cast<const unsigned char*>(bottom_blob.data);
        unsigned char* dst = static_cast<unsigned char*>(top_blob.data);

        auto load_ch = [&](int c_flat, int spatial) -> float {
            const int q = c_flat / elempack;
            const int k = c_flat % elempack;
            const unsigned char* p = src + (size_t)q * in_cstep_bytes + (size_t)spatial * elemsize + (size_t)k * lane_size;
            if (lane_size == 4u)
            {
                float v;
                std::memcpy(&v, p, 4);
                return v;
            }
            unsigned short u;
            std::memcpy(&u, p, 2);
            return is_bf16 ? ncnn::bfloat16_to_float32(u) : ncnn::float16_to_float32(u);
        };
        auto store_ch = [&](int c_flat, int spatial, float v) {
            const int q = c_flat / elempack;
            const int k = c_flat % elempack;
            unsigned char* p = dst + (size_t)q * out_cstep_bytes + (size_t)spatial * elemsize + (size_t)k * lane_size;
            if (lane_size == 4u)
            {
                std::memcpy(p, &v, 4);
                return;
            }
            const unsigned short u = is_bf16 ? ncnn::float32_to_bfloat16(v) : ncnn::float32_to_float16(v);
            std::memcpy(p, &u, 2);
        };

        // Pack Q, K, V into contiguous [N, C] float arrays (N*C*4B = 18MB at 1024^2, 72MB at 2048^2)
        // for cache-friendly CPU dot products while avoiding the O(N^2) attention matrix.
        std::vector<float> q_buf((size_t)N * channels_);
        std::vector<float> k_buf((size_t)N * channels_);
        std::vector<float> v_buf((size_t)N * channels_);
        for (int i = 0; i < N; i++)
        {
            float* qp = q_buf.data() + (size_t)i * channels_;
            float* kp = k_buf.data() + (size_t)i * channels_;
            float* vp = v_buf.data() + (size_t)i * channels_;
            for (int c = 0; c < channels_; c++)
            {
                qp[c] = load_ch(c, i);
                kp[c] = load_ch(channels_ + c, i);
                vp[c] = load_ch(2 * channels_ + c, i);
            }
        }

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int i = 0; i < N; i++)
        {
            const float* qp = q_buf.data() + (size_t)i * channels_;
            std::vector<float> o_acc(channels_, 0.f);
            float m_i = -1.0e30f;
            float l_i = 0.f;
            for (int j = 0; j < N; j++)
            {
                const float* kp = k_buf.data() + (size_t)j * channels_;
                const float* vp = v_buf.data() + (size_t)j * channels_;
                float dot_val = 0.f;
                for (int c = 0; c < channels_; c++)
                    dot_val += qp[c] * kp[c];
                const float sc = dot_val * scale;
                const float m_new = (j == 0) ? sc : std::max(m_i, sc);
                const float alpha = (j == 0) ? 0.f : expf(m_i - m_new);
                const float pk = expf(sc - m_new);
                l_i = l_i * alpha + pk;
                m_i = m_new;
                for (int c = 0; c < channels_; c++)
                    o_acc[c] = o_acc[c] * alpha + pk * vp[c];
            }
            const float inv_l = 1.f / std::max(l_i, 1.0e-30f);
            for (int c = 0; c < channels_; c++)
                store_ch(c, i, o_acc[c] * inv_l);
        }
        return 0;
    }

#if NCNN_VULKAN
    int create_pipeline(const ncnn::Option& opt) override
    {
        if (!opt.use_vulkan_compute)
            return 0;
        pipe_p4_ = get_or_build_vae_pipe(vkdev, opt, "vae_flash_attn_p4_v2", k_vae_flash_attn_p4_shader, 32, 8, 1);
        pipe_p1_ = get_or_build_vae_pipe(vkdev, opt, "vae_flash_attn_p1_v2", k_vae_flash_attn_p1_shader, 32, 8, 1);
        return (pipe_p4_ && pipe_p1_) ? 0 : -1;
    }

    int destroy_pipeline(const ncnn::Option&) override
    {
        pipe_p4_ = nullptr;
        pipe_p1_ = nullptr;
        return 0;
    }

    int forward(const ncnn::VkMat& bottom_blob, ncnn::VkMat& top_blob, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override
    {
        if (bottom_blob.dims != 3)
            return -1;
        const int elempack = bottom_blob.elempack;
        if ((elempack != 1 && elempack != 4) || bottom_blob.c * elempack != 3 * channels_ || channels_ % elempack != 0)
            return -1;

        const int w = bottom_blob.w;
        const int h = bottom_blob.h;
        const int N = w * h;
        const int out_c = channels_ / elempack;
        top_blob.create(w, h, out_c, bottom_blob.elemsize, elempack, opt.blob_vkallocator);
        if (top_blob.empty())
            return -100;

        const float scale = 1.f / sqrtf((float)channels_);

        if (elempack == 4 && out_c <= 288 && pipe_p4_)
        {
            std::vector<ncnn::VkMat> bindings = {bottom_blob, top_blob};
            std::vector<ncnn::vk_constant_type> constants(5);
            constants[0].i = N;
            constants[1].i = out_c;
            constants[2].i = (int)bottom_blob.cstep;
            constants[3].i = (int)top_blob.cstep;
            constants[4].f = scale;

            ncnn::VkMat dispatcher;
            dispatcher.w = 32;
            dispatcher.h = N;
            dispatcher.d = 1;
            dispatcher.c = 1;
            cmd.record_pipeline(pipe_p4_, bindings, constants, dispatcher);
            return 0;
        }

        if (elempack == 1 && channels_ <= 1152 && pipe_p1_)
        {
            std::vector<ncnn::VkMat> bindings = {bottom_blob, top_blob};
            std::vector<ncnn::vk_constant_type> constants(5);
            constants[0].i = N;
            constants[1].i = channels_;
            constants[2].i = (int)bottom_blob.cstep;
            constants[3].i = (int)top_blob.cstep;
            constants[4].f = scale;

            ncnn::VkMat dispatcher;
            dispatcher.w = 32;
            dispatcher.h = N;
            dispatcher.d = 1;
            dispatcher.c = 1;
            cmd.record_pipeline(pipe_p1_, bindings, constants, dispatcher);
            return 0;
        }

        return -1;
    }

private:
    ncnn::Pipeline* pipe_p4_ = nullptr;
    ncnn::Pipeline* pipe_p1_ = nullptr;
#endif

private:
    int channels_ = 0;
};

static ncnn::Layer* qwen_vae_add_norm_scale_swish_creator(void*)
{
    return new QwenVaeAddNormScaleSwish();
}

static ncnn::Layer* qwen_vae_flash_attn_creator(void*)
{
    return new QwenVaeFlashAttention();
}

void register_vae_ops(ncnn::Net& net)
{
    net.register_custom_layer("QwenVaeNormScaleSwish", qwen_vae_norm_scale_swish_creator);
    net.register_custom_layer("QwenVaeAddNormScaleSwish", qwen_vae_add_norm_scale_swish_creator);
    net.register_custom_layer("QwenVaeFlashAttention", qwen_vae_flash_attn_creator);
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
    int fused_flash_attn = 0;
    int fused_add_ns = 0;

    auto rebuild_bottom_use = [&]() {
        bottom_use.clear();
        for (const auto& n : nodes)
        {
            if (n.removed)
                continue;
            for (const auto& b : n.bottoms)
                bottom_use[b]++;
        }
    };

    // Pass 1: Normalize + Scale [+ Swish] -> QwenVaeNormScaleSwish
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

    // Pass 2: Bottleneck Reshape+Permute+Slice(3)+SDPA+Squeeze+Permute+Reshape -> QwenVaeFlashAttention
    bool enable_flash_attn = true;
    {
        const char* env = std::getenv("QWEN_NO_VAE_FLASH_ATTN");
        if (env && env[0] != '\0' && std::strcmp(env, "0") != 0)
            enable_flash_attn = false;
    }
    if (enable_flash_attn)
    {
        rebuild_bottom_use();
        for (size_t i = 0; i + 6 < nodes.size(); ++i)
        {
            if (nodes[i].removed || nodes[i + 1].removed || nodes[i + 2].removed
                || nodes[i + 3].removed || nodes[i + 4].removed || nodes[i + 5].removed || nodes[i + 6].removed)
                continue;
            const VaeParamNode& n0 = nodes[i + 0]; // Reshape 0=-1 1=3*C 2=1
            const VaeParamNode& n1 = nodes[i + 1]; // Permute 0=1
            const VaeParamNode& n2 = nodes[i + 2]; // Slice -23300=3,-233,-233,-233 1=2
            const VaeParamNode& n3 = nodes[i + 3]; // SDPA (no attrs)
            const VaeParamNode& n4 = nodes[i + 4]; // Squeeze -23303=1,0
            const VaeParamNode& n5 = nodes[i + 5]; // Permute 0=1
            const VaeParamNode& n6 = nodes[i + 6]; // Reshape 2->1 6="1w,1h,C"

            if (n0.type != "Reshape" || n0.bottom_count != 1 || n0.top_count != 1) continue;
            if (n1.type != "Permute" || n1.bottom_count != 1 || n1.top_count != 1) continue;
            if (n2.type != "Slice" || n2.bottom_count != 1 || n2.top_count != 3) continue;
            if (n3.type != "SDPA" || n3.bottom_count != 3 || n3.top_count != 1 || !n3.attrs.empty()) continue;
            if (n4.type != "Squeeze" || n4.bottom_count != 1 || n4.top_count != 1) continue;
            if (n5.type != "Permute" || n5.bottom_count != 1 || n5.top_count != 1) continue;
            if (n6.type != "Reshape" || n6.bottom_count != 2 || n6.top_count != 1) continue;

            int r0_w = 0, r0_h = 0, r0_c = 0;
            const std::string* a0 = find_vae_attr(n0, "0");
            const std::string* a1 = find_vae_attr(n0, "1");
            const std::string* a2 = find_vae_attr(n0, "2");
            if (!a0 || !a1 || !a2 || !parse_attr_int(*a0, r0_w) || !parse_attr_int(*a1, r0_h) || !parse_attr_int(*a2, r0_c))
                continue;
            if (r0_w != -1 || r0_c != 1 || r0_h <= 0 || (r0_h % 3) != 0)
                continue;
            const int channels = r0_h / 3;
            if (channels > 1152)
                continue;

            int p1_ord = -1, p2_ord = -1, sl_axis = -1;
            const std::string* p1a = find_vae_attr(n1, "0");
            const std::string* p2a = find_vae_attr(n5, "0");
            const std::string* sla = find_vae_attr(n2, "1");
            const std::string* sls = find_vae_attr(n2, "-23300");
            const std::string* sqa = find_vae_attr(n4, "-23303");
            const std::string* r6a = find_vae_attr(n6, "6");
            if (!p1a || !p2a || !sla || !sls || !sqa || !r6a)
                continue;
            if (!parse_attr_int(*p1a, p1_ord) || p1_ord != 1) continue;
            if (!parse_attr_int(*p2a, p2_ord) || p2_ord != 1) continue;
            if (!parse_attr_int(*sla, sl_axis) || sl_axis != 2) continue;
            if (*sls != "-23300=3,-233,-233,-233" || *sqa != "-23303=1,0") continue;
            const std::string expect_r6 = "6=\"1w,1h," + std::to_string(channels) + "\"";
            if (*r6a != expect_r6) continue;

            if (n1.bottoms[0] != n0.tops[0] || bottom_use[n0.tops[0]] != 1) continue;
            if (n2.bottoms[0] != n1.tops[0] || bottom_use[n1.tops[0]] != 1) continue;
            if (n3.bottoms[0] != n2.tops[0] || n3.bottoms[1] != n2.tops[1] || n3.bottoms[2] != n2.tops[2]) continue;
            if (bottom_use[n2.tops[0]] != 1 || bottom_use[n2.tops[1]] != 1 || bottom_use[n2.tops[2]] != 1) continue;
            if (n4.bottoms[0] != n3.tops[0] || bottom_use[n3.tops[0]] != 1) continue;
            if (n5.bottoms[0] != n4.tops[0] || bottom_use[n4.tops[0]] != 1) continue;
            if (n6.bottoms[0] != n5.tops[0] || bottom_use[n5.tops[0]] != 1) continue;

            std::string in_blob = n0.bottoms[0];
            const std::string out_blob = n6.tops[0];
            const std::string shape_blob = n6.bottoms[1];
            const std::string sdpa_name = n3.name;

            // Prune now-unused shape reference output from its producer Split if single-use.
            if (bottom_use[shape_blob] == 1)
            {
                for (size_t s = 0; s < nodes.size(); ++s)
                {
                    if (nodes[s].removed || nodes[s].type != "Split" || nodes[s].bottom_count != 1 || nodes[s].top_count < 2)
                        continue;
                    auto it = std::find(nodes[s].tops.begin(), nodes[s].tops.end(), shape_blob);
                    if (it == nodes[s].tops.end())
                        continue;
                    nodes[s].tops.erase(it);
                    nodes[s].top_count = (int)nodes[s].tops.size();
                    if (nodes[s].top_count == 1)
                    {
                        const std::string sp_in = nodes[s].bottoms[0];
                        const std::string sp_only = nodes[s].tops[0];
                        nodes[s].removed = true;
                        if (in_blob == sp_only)
                            in_blob = sp_in;
                        for (auto& consumer : nodes)
                        {
                            if (consumer.removed)
                                continue;
                            for (auto& b : consumer.bottoms)
                            {
                                if (b == sp_only)
                                    b = sp_in;
                            }
                        }
                    }
                    break;
                }
            }

            VaeParamNode fused;
            fused.type = "QwenVaeFlashAttention";
            fused.name = sdpa_name + "_flash";
            fused.bottom_count = 1;
            fused.top_count = 1;
            fused.bottoms = {in_blob};
            fused.tops = {out_blob};
            fused.attrs = {"0=" + std::to_string(channels)};

            nodes[i] = std::move(fused);
            for (size_t k = 1; k <= 6; ++k)
                nodes[i + k].removed = true;
            fused_flash_attn++;
        }
    }

    // Pass 3: BinaryOp(Add) [+ Split] + QwenVaeNormScaleSwish -> QwenVaeAddNormScaleSwish
    // Preserve external extraction/injection boundaries ("45" decoder bottleneck, "211" encoder split, "out0")
    // and never cross any other layer so .bin weight streaming order remains bit-exact.
    bool enable_add_ns = true;
    {
        const char* env = std::getenv("QWEN_NO_VAE_ADD_FUSE");
        if (env && env[0] != '\0' && std::strcmp(env, "0") != 0)
            enable_add_ns = false;
    }
    if (enable_add_ns)
    {
        rebuild_bottom_use();
        auto next_alive = [&](size_t from) -> int {
            for (size_t k = from + 1; k < nodes.size(); ++k)
            {
                if (!nodes[k].removed)
                    return (int)k;
            }
            return -1;
        };
        auto is_plain_add = [](const VaeParamNode& n) -> bool {
            if (n.type != "BinaryOp" || n.bottom_count != 2 || n.top_count != 1)
                return false;
            if (n.attrs.empty())
                return true;
            if (n.attrs.size() == 1 && n.attrs[0] == "0=0")
                return true;
            return false;
        };
        auto is_protected_blob = [](const std::string& b) -> bool {
            return b == "45" || b == "211" || b == "out0";
        };

        for (size_t i = 0; i < nodes.size(); ++i)
        {
            if (nodes[i].removed || !is_plain_add(nodes[i]))
                continue;
            const std::string sum_blob = nodes[i].tops[0];
            if (is_protected_blob(sum_blob) || bottom_use[sum_blob] != 1)
                continue;

            const int j1 = next_alive(i);
            if (j1 < 0)
                continue;

            // Case A: Add -> QwenVaeNormScaleSwish (1-output)
            if (nodes[j1].type == "QwenVaeNormScaleSwish"
                && nodes[j1].bottom_count == 1 && nodes[j1].top_count == 1
                && nodes[j1].bottoms[0] == sum_blob)
            {
                VaeParamNode fused = nodes[j1];
                fused.type = "QwenVaeAddNormScaleSwish";
                fused.bottom_count = 2;
                fused.top_count = 1;
                fused.bottoms = {nodes[i].bottoms[0], nodes[i].bottoms[1]};
                nodes[j1] = std::move(fused);
                nodes[i].removed = true;
                fused_add_ns++;
                continue;
            }

            // Case B: Add -> Split -> QwenVaeNormScaleSwish (2-output)
            if (nodes[j1].type == "Split" && nodes[j1].bottom_count == 1
                && nodes[j1].bottoms[0] == sum_blob && nodes[j1].top_count >= 2)
            {
                const int j2 = next_alive((size_t)j1);
                if (j2 < 0)
                    continue;
                if (nodes[j2].type != "QwenVaeNormScaleSwish"
                    || nodes[j2].bottom_count != 1 || nodes[j2].top_count != 1)
                    continue;
                const std::string norm_in = nodes[j2].bottoms[0];
                if (bottom_use[norm_in] != 1)
                    continue;
                auto it = std::find(nodes[j1].tops.begin(), nodes[j1].tops.end(), norm_in);
                if (it == nodes[j1].tops.end())
                    continue;

                if (nodes[j1].top_count == 2)
                {
                    // Eliminate Split completely: top0 = remaining skip branch, top1 = norm+swish output
                    const std::string skip_out = (nodes[j1].tops[0] == norm_in)
                        ? nodes[j1].tops[1] : nodes[j1].tops[0];
                    VaeParamNode fused = nodes[j2];
                    fused.type = "QwenVaeAddNormScaleSwish";
                    fused.bottom_count = 2;
                    fused.top_count = 2;
                    fused.bottoms = {nodes[i].bottoms[0], nodes[i].bottoms[1]};
                    fused.tops = {skip_out, nodes[j2].tops[0]};
                    nodes[j2] = std::move(fused);
                    nodes[i].removed = true;
                    nodes[j1].removed = true;
                    fused_add_ns++;
                }
                else
                {
                    // Split has >= 3 outputs: emit sum_blob & act at j2, shrink Split and place after j2.
                    // Split carries zero weights so moving it past j2 preserves exact .bin order.
                    VaeParamNode shrunk_split = nodes[j1];
                    shrunk_split.tops.erase(std::find(shrunk_split.tops.begin(), shrunk_split.tops.end(), norm_in));
                    shrunk_split.top_count = (int)shrunk_split.tops.size();

                    VaeParamNode fused = nodes[j2];
                    fused.type = "QwenVaeAddNormScaleSwish";
                    fused.bottom_count = 2;
                    fused.top_count = 2;
                    fused.bottoms = {nodes[i].bottoms[0], nodes[i].bottoms[1]};
                    fused.tops = {sum_blob, nodes[j2].tops[0]};

                    nodes[i].removed = true;
                    nodes[j1] = std::move(fused);
                    nodes[j2] = std::move(shrunk_split);
                    fused_add_ns++;
                }
            }
        }
    }

    if (fused_total == 0 && fused_flash_attn == 0 && fused_add_ns == 0)
    {
        fprintf(stderr, "[QwenVaeFused] NormScaleSwish=0 FlashAttn=0 AddNormScaleSwish=0 (layers %zu unchanged)\n", nodes.size());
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

    fprintf(stderr, "[QwenVaeFused] NormScaleSwish=%d (swish=%d) AddNormScaleSwish=%d FlashAttn=%d (layers %zu -> %d)\n",
        fused_total - fused_add_ns, fused_swish, fused_add_ns, fused_flash_attn, nodes.size(), final_layers);
    return true;
}

} // namespace qwenimage
