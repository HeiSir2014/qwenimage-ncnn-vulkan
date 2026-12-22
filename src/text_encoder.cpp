// qwen-image implemented with ncnn library

#include "text_encoder.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

namespace qwenimage {
namespace {
constexpr int kHidden = 4096;
constexpr int kHeadDim = 128;
constexpr int kRopeCacheDim = kHeadDim / 2;

struct TePrefixCacheEntry
{
    std::string model_bin;
    bool use_vulkan = false;
    int kv_layers = 0;
    std::vector<int> prefix_ids;
    std::vector<ncnn::Mat> keys;
    std::vector<ncnn::Mat> values;
};

static std::mutex g_te_prefix_cache_mu;
static std::vector<TePrefixCacheEntry> g_te_prefix_cache;

bool valid_mat(const ncnn::Mat& value, int width, int height, int dims = 2)
{
    return !value.empty() && value.refcount && value.dims == dims && value.w == width && value.h == height && value.c == 1 && value.elempack == 1 && value.elemsize == 4u;
}

bool make_text_rope(int length, int pos_offset, ncnn::Mat& cos, ncnn::Mat& sin)
{
    cos.create(kRopeCacheDim, length, 1);
    sin.create(kRopeCacheDim, length, 1);
    if (cos.empty() || sin.empty())
        return false;
    for (int i = 0; i < length; i++)
    {
        const int pos = pos_offset + i;
        float* cos_row = cos.row(i);
        float* sin_row = sin.row(i);
        for (int d = 0; d < kRopeCacheDim; d++)
        {
            const float inv = 1.f / std::pow(5000000.f, (float)(2 * d) / kHeadDim);
            const float angle = pos * inv;
            cos_row[d] = std::cos(angle);
            sin_row[d] = std::sin(angle);
        }
    }
    return true;
}

ncnn::Mat attention_mask_mat(int query_len, int past_len, int valid_total)
{
    const int total_len = past_len + query_len;
    ncnn::Mat mask(total_len, query_len);
    if (mask.empty())
        return mask;
    mask.fill(-1.0e30f);
    for (int q = 0; q < query_len; q++)
    {
        float* row = mask.row(q);
        const int allow = std::min(past_len + q + 1, valid_total);
        if (allow > 0)
            std::fill(row, row + allow, 0.f);
    }
    return mask;
}

bool bind_optional_edit_zeros(ncnn::Extractor& extractor, int tokens, bool multimodal_graph, bool pruned_edit)
{
    if (!multimodal_graph || pruned_edit)
        return true;
    ncnn::Mat zero_features(kHidden, tokens);
    ncnn::Mat image_mask(1, tokens);
    if (zero_features.empty() || image_mask.empty())
        return false;
    zero_features.fill(0.f);
    image_mask.fill(0.f);
    return extractor.input("edit_image_embeds", zero_features) == 0
        && extractor.input("edit_image_mask", image_mask) == 0
        && extractor.input("edit_deep0", zero_features) == 0
        && extractor.input("edit_deep1", zero_features) == 0
        && extractor.input("edit_deep2", zero_features) == 0;
}

bool bind_te_kv_inputs(ncnn::Extractor& extractor, int kv_layers, const std::vector<ncnn::Mat>* keys, const std::vector<ncnn::Mat>* values)
{
    if (kv_layers <= 0)
        return true;
    ncnn::Mat empty_mat;
    char kname[32];
    char vname[32];
    for (int l = 0; l < kv_layers; l++)
    {
        std::snprintf(kname, sizeof(kname), "te_cache_k_in_%02d", l);
        std::snprintf(vname, sizeof(vname), "te_cache_v_in_%02d", l);
        const ncnn::Mat& km = (keys && l < (int)keys->size()) ? (*keys)[l] : empty_mat;
        const ncnn::Mat& vm = (values && l < (int)values->size()) ? (*values)[l] : empty_mat;
        if (extractor.input(kname, km) != 0 || extractor.input(vname, vm) != 0)
            return false;
    }
    return true;
}

bool te_prefix_cache_enabled()
{
    const char* env = std::getenv("QWEN_NO_TE_PREFIX_CACHE");
    return !(env && env[0] != '\0' && std::strcmp(env, "0") != 0);
}

uint64_t fnv1a_hash_bytes(const void* data, size_t len, uint64_t h = 14695981039346656037ULL)
{
    const unsigned char* p = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < len; ++i)
    {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

std::string make_te_prefix_disk_path(
    const std::string& model_bin,
    bool use_vulkan,
    int kv_layers,
    const std::vector<int>& prefix_ids,
    uint64_t& model_size_out,
    int64_t& model_mtime_out)
{
    model_size_out = 0;
    model_mtime_out = 0;
    std::error_code ec;
    const auto sz = std::filesystem::file_size(model_bin, ec);
    if (ec || sz == 0)
        return {};
    const auto mt = std::filesystem::last_write_time(model_bin, ec);
    if (ec)
        return {};
    model_size_out = static_cast<uint64_t>(sz);
    model_mtime_out = static_cast<int64_t>(mt.time_since_epoch().count());

    // Canonicalize symlinks so sibling model packages sharing the same text_encoder.ncnn.bin
    // hit the same ~2 MB prefix KV cache file immediately without redundant prefill.
    std::error_code can_ec;
    const auto canon_path = std::filesystem::weakly_canonical(model_bin, can_ec);
    const std::string key_path = can_ec ? model_bin : canon_path.string();

    uint64_t h = fnv1a_hash_bytes(key_path.data(), key_path.size());
    h = fnv1a_hash_bytes(&model_size_out, sizeof(model_size_out), h);
    h = fnv1a_hash_bytes(&model_mtime_out, sizeof(model_mtime_out), h);
    const int vk_flag = use_vulkan ? 1 : 0;
    h = fnv1a_hash_bytes(&vk_flag, sizeof(vk_flag), h);
    h = fnv1a_hash_bytes(&kv_layers, sizeof(kv_layers), h);
    h = fnv1a_hash_bytes(prefix_ids.data(), prefix_ids.size() * sizeof(int), h);

    std::filesystem::path dir = std::filesystem::temp_directory_path(ec);
    if (ec)
        return {};
    dir /= "qwenimage-te-prefix-cache";
    std::filesystem::create_directories(dir, ec);
    if (ec)
        return {};
    char fname[64];
    std::snprintf(fname, sizeof(fname), "te_prefix_%016llx.qtp1", static_cast<unsigned long long>(h));
    return (dir / fname).string();
}

bool load_te_prefix_disk_cache(
    const std::string& path,
    uint64_t expect_size,
    int64_t expect_mtime,
    int expect_layers,
    const std::vector<int>& expect_ids,
    std::vector<ncnn::Mat>& keys,
    std::vector<ncnn::Mat>& values)
{
    if (path.empty())
        return false;
    std::ifstream in(path, std::ios::binary);
    if (!in)
        return false;
    char magic[4] = {};
    uint64_t file_model_size = 0;
    int64_t file_model_mtime = 0;
    int32_t file_layers = 0;
    int32_t file_prefix_len = 0;
    in.read(magic, 4);
    in.read(reinterpret_cast<char*>(&file_model_size), sizeof(file_model_size));
    in.read(reinterpret_cast<char*>(&file_model_mtime), sizeof(file_model_mtime));
    in.read(reinterpret_cast<char*>(&file_layers), sizeof(file_layers));
    in.read(reinterpret_cast<char*>(&file_prefix_len), sizeof(file_prefix_len));
    if (!in || std::memcmp(magic, "QTP1", 4) != 0
        || file_model_size != expect_size || file_model_mtime != expect_mtime
        || file_layers != expect_layers || file_prefix_len != (int32_t)expect_ids.size())
        return false;

    std::vector<int> file_ids((size_t)file_prefix_len);
    in.read(reinterpret_cast<char*>(file_ids.data()), file_ids.size() * sizeof(int));
    if (!in || file_ids != expect_ids)
        return false;

    auto read_mat = [&](ncnn::Mat& m) -> bool {
        int32_t hdr[6] = {}; // dims, w, h, c, elemsize, elempack
        in.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        if (!in || hdr[0] != 3 || hdr[1] <= 0 || hdr[2] <= 0 || hdr[3] <= 0
            || hdr[4] <= 0 || hdr[5] <= 0)
            return false;
        m.create(hdr[1], hdr[2], hdr[3], (size_t)hdr[4], hdr[5]);
        if (m.empty())
            return false;
        const size_t plane_bytes = (size_t)m.w * (size_t)m.h * m.elemsize;
        for (int q = 0; q < m.c; ++q)
        {
            in.read(static_cast<char*>(m.channel(q).data), (std::streamsize)plane_bytes);
            if (!in)
                return false;
        }
        return true;
    };

    std::vector<ncnn::Mat> loaded_k(expect_layers);
    std::vector<ncnn::Mat> loaded_v(expect_layers);
    for (int l = 0; l < expect_layers; ++l)
    {
        if (!read_mat(loaded_k[l]) || !read_mat(loaded_v[l]))
            return false;
    }
    keys = std::move(loaded_k);
    values = std::move(loaded_v);
    return true;
}

void save_te_prefix_disk_cache(
    const std::string& path,
    uint64_t model_size,
    int64_t model_mtime,
    int kv_layers,
    const std::vector<int>& prefix_ids,
    const std::vector<ncnn::Mat>& keys,
    const std::vector<ncnn::Mat>& values)
{
    if (path.empty() || (int)keys.size() != kv_layers || (int)values.size() != kv_layers)
        return;
    const std::string tmp_path = path + ".tmp";
    std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
    if (!out)
        return;
    const char magic[4] = {'Q', 'T', 'P', '1'};
    const int32_t flayers = kv_layers;
    const int32_t fplen = (int32_t)prefix_ids.size();
    out.write(magic, 4);
    out.write(reinterpret_cast<const char*>(&model_size), sizeof(model_size));
    out.write(reinterpret_cast<const char*>(&model_mtime), sizeof(model_mtime));
    out.write(reinterpret_cast<const char*>(&flayers), sizeof(flayers));
    out.write(reinterpret_cast<const char*>(&fplen), sizeof(fplen));
    out.write(reinterpret_cast<const char*>(prefix_ids.data()), (std::streamsize)(prefix_ids.size() * sizeof(int)));

    auto write_mat = [&](const ncnn::Mat& m) -> bool {
        if (m.empty() || m.dims != 3)
            return false;
        const int32_t hdr[6] = {m.dims, m.w, m.h, m.c, (int32_t)m.elemsize, m.elempack};
        out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        const size_t plane_bytes = (size_t)m.w * (size_t)m.h * m.elemsize;
        for (int q = 0; q < m.c; ++q)
            out.write(static_cast<const char*>(m.channel(q).data), (std::streamsize)plane_bytes);
        return static_cast<bool>(out);
    };

    for (int l = 0; l < kv_layers; ++l)
    {
        if (!write_mat(keys[l]) || !write_mat(values[l]))
        {
            out.close();
            std::error_code ec;
            std::filesystem::remove(tmp_path, ec);
            return;
        }
    }
    out.flush();
    out.close();
    std::error_code ec;
    std::filesystem::rename(tmp_path, path, ec);
    if (ec)
        std::filesystem::remove(tmp_path, ec);
}
}

bool QwenTextEncoder::encode(const ncnn::Mat& input_ids, int valid_input_tokens, const TextEncoderConfig& text_config, ncnn::Mat& output, int& valid_output_tokens) const
{
    if (!models_.text_encoder)
    {
        fprintf(stderr, "text encoder graph is not loaded\n");
        return false;
    }
    const int input_tokens = input_ids.w;
    if (input_tokens <= 0 || !valid_mat(input_ids, input_tokens, 1)
        || text_config.drop_system_tokens < 0
        || valid_input_tokens < text_config.drop_system_tokens
        || valid_input_tokens > input_tokens)
        return false;
    if (!text_config.dynamic_sequence && (text_config.max_input_tokens <= 0 || input_tokens != text_config.max_input_tokens))
        return false;

    const int kv_layers = models_.text_encoder_kvcache_layers();
    const bool pruned_edit = models_.text_encoder_pruned_edit();
    const int prefix_len = text_config.drop_system_tokens;
    const int user_len = valid_input_tokens - prefix_len;

    // Fast path: 36-layer GQA System Prompt Prefix KV Cache for dynamic T2I.
    // The leading `drop_system_tokens` tokens are causal and prompt-invariant, so we prefill
    // them once (~2 MB for 14 tokens x 8 GQA heads x 36 layers) and only run the user suffix.
    if (kv_layers > 0 && te_prefix_cache_enabled() && text_config.dynamic_sequence
        && prefix_len > 0 && user_len > 0 && valid_input_tokens == input_tokens)
    {
        const int* raw_ids = static_cast<const int*>(input_ids.data);
        std::vector<int> prefix_vec(raw_ids, raw_ids + prefix_len);
        const std::string& model_bin = models_.cached_text_bin();
        const bool use_vk = models_.text_encoder->opt.use_vulkan_compute;

        std::vector<ncnn::Mat> cached_k;
        std::vector<ncnn::Mat> cached_v;
        const char* cache_source = "prefill";
        {
            std::lock_guard<std::mutex> lock(g_te_prefix_cache_mu);
            for (const auto& entry : g_te_prefix_cache)
            {
                if (entry.model_bin == model_bin && entry.use_vulkan == use_vk
                    && entry.kv_layers == kv_layers && entry.prefix_ids == prefix_vec)
                {
                    cached_k = entry.keys;
                    cached_v = entry.values;
                    cache_source = "mem_hit";
                    break;
                }
            }
        }

        uint64_t disk_model_size = 0;
        int64_t disk_model_mtime = 0;
        std::string disk_path;
        if (std::strcmp(cache_source, "prefill") == 0)
        {
            disk_path = make_te_prefix_disk_path(model_bin, use_vk, kv_layers, prefix_vec, disk_model_size, disk_model_mtime);
            if (load_te_prefix_disk_cache(disk_path, disk_model_size, disk_model_mtime, kv_layers, prefix_vec, cached_k, cached_v))
            {
                cache_source = "disk_hit";
                std::lock_guard<std::mutex> lock(g_te_prefix_cache_mu);
                if (g_te_prefix_cache.size() >= 4)
                    g_te_prefix_cache.erase(g_te_prefix_cache.begin());
                g_te_prefix_cache.push_back(TePrefixCacheEntry{
                    model_bin, use_vk, kv_layers, prefix_vec, cached_k, cached_v
                });
            }
        }

        if (std::strcmp(cache_source, "prefill") == 0)
        {
            ncnn::Mat prefill_ids(prefix_len, 1);
            if (prefill_ids.empty())
                return false;
            std::memcpy(prefill_ids.data, raw_ids, (size_t)prefix_len * sizeof(int));

            ncnn::Mat p_cos, p_sin;
            if (!make_text_rope(prefix_len, 0, p_cos, p_sin))
                return false;
            ncnn::Mat p_mask = attention_mask_mat(prefix_len, 0, prefix_len);
            if (p_mask.empty())
                return false;

            ncnn::Extractor p_ex = models_.text_encoder->create_extractor();
            if (p_ex.input("in0", prefill_ids) != 0
                || p_ex.input("in1", p_cos) != 0
                || p_ex.input("in2", p_sin) != 0
                || p_ex.input("in3", p_mask) != 0
                || !bind_optional_edit_zeros(p_ex, prefix_len, text_config.multimodal_graph, pruned_edit)
                || !bind_te_kv_inputs(p_ex, kv_layers, nullptr, nullptr))
            {
                fprintf(stderr, "text encoder prefix prefill input failed\n");
                return false;
            }

            cached_k.resize(kv_layers);
            cached_v.resize(kv_layers);
            char kout[32];
            char vout[32];
            for (int l = 0; l < kv_layers; l++)
            {
                std::snprintf(kout, sizeof(kout), "te_cache_k_out_%02d", l);
                std::snprintf(vout, sizeof(vout), "te_cache_v_out_%02d", l);
                if (p_ex.extract(kout, cached_k[l]) != 0 || p_ex.extract(vout, cached_v[l]) != 0)
                {
                    fprintf(stderr, "text encoder prefix prefill KV extract failed at layer %d\n", l);
                    return false;
                }
            }

            save_te_prefix_disk_cache(disk_path, disk_model_size, disk_model_mtime, kv_layers, prefix_vec, cached_k, cached_v);
            std::lock_guard<std::mutex> lock(g_te_prefix_cache_mu);
            if (g_te_prefix_cache.size() >= 4)
                g_te_prefix_cache.erase(g_te_prefix_cache.begin());
            g_te_prefix_cache.push_back(TePrefixCacheEntry{
                model_bin, use_vk, kv_layers, prefix_vec, cached_k, cached_v
            });
        }

        // Decode user suffix [prefix_len .. prefix_len + user_len - 1] against cached prefix KV.
        ncnn::Mat user_ids(user_len, 1);
        if (user_ids.empty())
            return false;
        std::memcpy(user_ids.data, raw_ids + prefix_len, (size_t)user_len * sizeof(int));

        ncnn::Mat u_cos, u_sin;
        if (!make_text_rope(user_len, prefix_len, u_cos, u_sin))
            return false;
        ncnn::Mat u_mask = attention_mask_mat(user_len, prefix_len, prefix_len + user_len);
        if (u_mask.empty())
            return false;

        ncnn::Extractor u_ex = models_.text_encoder->create_extractor();
        if (u_ex.input("in0", user_ids) != 0
            || u_ex.input("in1", u_cos) != 0
            || u_ex.input("in2", u_sin) != 0
            || u_ex.input("in3", u_mask) != 0
            || !bind_optional_edit_zeros(u_ex, user_len, text_config.multimodal_graph, pruned_edit)
            || !bind_te_kv_inputs(u_ex, kv_layers, &cached_k, &cached_v))
        {
            fprintf(stderr, "text encoder prefix-cached decode input failed\n");
            return false;
        }

        ncnn::Mat hidden;
        if (u_ex.extract("out0", hidden) != 0)
        {
            fprintf(stderr, "text encoder prefix-cached decode extraction failed\n");
            return false;
        }
        if (!valid_mat(hidden, kHidden, user_len))
        {
            fprintf(stderr, "text encoder prefix-cached shape failed: %dx%dx%d\n", hidden.w, hidden.h, hidden.c);
            return false;
        }
        valid_output_tokens = user_len;
        output = hidden;
        log_message(LogLevel::Info, "te", "prefix_kv_cache=%s prefix=%d user=%d layers=%d",
                    cache_source, prefix_len, user_len, kv_layers);
        return true;
    }

    ncnn::Mat in_cos;
    ncnn::Mat in_sin;
    if (!make_text_rope(input_tokens, 0, in_cos, in_sin))
        return false;
    ncnn::Mat in_mask = attention_mask_mat(input_tokens, 0, valid_input_tokens);
    if (in_mask.empty())
        return false;

    ncnn::Extractor extractor = models_.text_encoder->create_extractor();
    if (extractor.input("in0", input_ids) != 0
        || extractor.input("in1", in_cos) != 0
        || extractor.input("in2", in_sin) != 0
        || extractor.input("in3", in_mask) != 0
        || !bind_optional_edit_zeros(extractor, input_tokens, text_config.multimodal_graph, pruned_edit)
        || !bind_te_kv_inputs(extractor, kv_layers, nullptr, nullptr))
    {
        fprintf(stderr, "text encoder input failed\n");
        return false;
    }
    ncnn::Mat hidden;
    if (extractor.extract("out0", hidden) != 0)
    {
        fprintf(stderr, "text encoder extraction failed\n");
        return false;
    }
    if (!valid_mat(hidden, kHidden, input_tokens))
    {
        fprintf(stderr, "text encoder shape failed: %dx%dx%d\n", hidden.w, hidden.h, hidden.c);
        return false;
    }

    valid_output_tokens = valid_input_tokens - text_config.drop_system_tokens;
    const int output_tokens = text_config.dynamic_sequence ? valid_output_tokens : text_config.max_input_tokens - text_config.drop_system_tokens;
    if (output_tokens <= 0)
        return false;
    if (text_config.drop_system_tokens == 0 && valid_output_tokens == input_tokens)
    {
        output = hidden;
        return true;
    }

    // row_range does not retain its source, so cropped outputs need owned storage
    ncnn::Mat cropped(kHidden, output_tokens);
    if (!valid_mat(cropped, kHidden, output_tokens))
        return false;
    if (valid_output_tokens < output_tokens)
        cropped.fill(0.f);
    if (valid_output_tokens > 0)
        std::memcpy(cropped.data, hidden.row(text_config.drop_system_tokens), (size_t)valid_output_tokens * kHidden * sizeof(float));
    output = cropped;
    return true;
}

bool QwenTextEncoder::encode_edit(const ncnn::Mat& input_ids, const ncnn::Mat& cos, const ncnn::Mat& sin, const ncnn::Mat& attention_mask, const ncnn::Mat& image_embeds, const ncnn::Mat& image_mask, const std::vector<ncnn::Mat>& deepstack, ncnn::Mat& output) const
{
    if (!models_.text_encoder)
    {
        fprintf(stderr, "text encoder graph is not loaded\n");
        return false;
    }
    const int tokens = input_ids.w;
    if (tokens <= 0 || !valid_mat(input_ids, tokens, 1)
        || !valid_mat(cos, kRopeCacheDim, tokens, 3)
        || !valid_mat(sin, kRopeCacheDim, tokens, 3)
        || !valid_mat(attention_mask, tokens, tokens)
        || !valid_mat(image_embeds, kHidden, tokens)
        || !valid_mat(image_mask, 1, tokens)
        || deepstack.size() != 3)
        return false;
    for (const ncnn::Mat& value : deepstack)
        if (!valid_mat(value, kHidden, tokens))
            return false;

    ncnn::Extractor extractor = models_.text_encoder->create_extractor();
    if (extractor.input("in0", input_ids) != 0
        || extractor.input("in1", cos) != 0
        || extractor.input("in2", sin) != 0
        || extractor.input("in3", attention_mask) != 0
        || extractor.input("edit_image_embeds", image_embeds) != 0
        || extractor.input("edit_image_mask", image_mask) != 0
        || extractor.input("edit_deep0", deepstack[0]) != 0
        || extractor.input("edit_deep1", deepstack[1]) != 0
        || extractor.input("edit_deep2", deepstack[2]) != 0
        || !bind_te_kv_inputs(extractor, models_.text_encoder_kvcache_layers(), nullptr, nullptr))
    {
        fprintf(stderr, "edit text encoder input failed\n");
        return false;
    }
    ncnn::Mat hidden;
    if (extractor.extract("out0", hidden) != 0)
    {
        fprintf(stderr, "edit text encoder extraction failed\n");
        return false;
    }
    if (!valid_mat(hidden, kHidden, tokens))
    {
        fprintf(stderr, "edit text encoder shape failed: %dx%dx%d\n", hidden.w, hidden.h, hidden.c);
        return false;
    }
    output = hidden;
    return true;
}
}
