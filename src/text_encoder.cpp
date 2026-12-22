// qwen-image implemented with ncnn library

#include "text_encoder.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

#include "allocator.h"
#include "cpu.h"
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace qwenimage {
namespace {
constexpr int kHidden = 4096;
constexpr int kHeadDim = 128;
constexpr int kRopeCacheDim = kHeadDim / 2;

struct TePrefixCacheEntry
{
    std::string canon_model_bin;
    uint64_t model_size = 0;
    int64_t model_mtime = 0;
    uint32_t storage_flags = 0;
    int kv_layers = 0;
    std::vector<int> prefix_ids;
    std::vector<ncnn::Mat> keys;
    std::vector<ncnn::Mat> values;
};

static std::mutex g_te_prefix_cache_mu;
static std::vector<TePrefixCacheEntry> g_te_prefix_cache;
static std::atomic<uint64_t> g_te_tmp_seq{0};

uint32_t compute_te_storage_flags(const ncnn::Option& opt)
{
    uint32_t flags = 0;
    if (opt.use_vulkan_compute) flags |= 1u << 0;
    if (opt.use_bf16_storage)   flags |= 1u << 1;
    if (opt.use_bf16_packed)    flags |= 1u << 2;
    if (opt.use_fp16_storage)   flags |= 1u << 3;
    if (opt.use_fp16_packed)    flags |= 1u << 4;
    if (opt.use_packing_layout) flags |= 1u << 5;
    if (!opt.use_vulkan_compute)
    {
        // Encode CPU SDPA KV panel width so x86 SSE2/AVX/AVX-512 caches never cross-contaminate.
        uint32_t cpu_panel = 1u;
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
        if (ncnn::cpu_support_x86_avx512())
            cpu_panel = 16u;
        else if (ncnn::cpu_support_x86_avx())
            cpu_panel = 8u;
        else
            cpu_panel = 4u;
#endif
        flags |= (cpu_panel & 0xFFu) << 8;
    }
    return flags;
}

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
    const std::string& canon_model_bin,
    uint64_t model_size,
    int64_t model_mtime,
    uint32_t storage_flags,
    int kv_layers,
    const std::vector<int>& prefix_ids)
{
    if (canon_model_bin.empty() || model_size == 0)
        return {};

    uint64_t h = fnv1a_hash_bytes(canon_model_bin.data(), canon_model_bin.size());
    h = fnv1a_hash_bytes(&model_size, sizeof(model_size), h);
    h = fnv1a_hash_bytes(&model_mtime, sizeof(model_mtime), h);
    h = fnv1a_hash_bytes(&storage_flags, sizeof(storage_flags), h);
    h = fnv1a_hash_bytes(&kv_layers, sizeof(kv_layers), h);
    h = fnv1a_hash_bytes(prefix_ids.data(), prefix_ids.size() * sizeof(int), h);

    std::error_code ec;
    std::filesystem::path dir = std::filesystem::temp_directory_path(ec);
    if (ec)
        return {};
    dir /= "qwenimage-te-prefix-cache";
    std::filesystem::create_directories(dir, ec);
    if (ec)
        return {};
    char fname[64];
    std::snprintf(fname, sizeof(fname), "te_prefix_%016llx.qtp2", static_cast<unsigned long long>(h));
    return (dir / fname).string();
}

bool load_te_prefix_disk_cache(
    const std::string& path,
    uint64_t expect_size,
    int64_t expect_mtime,
    uint32_t expect_storage_flags,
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

    uint64_t running_hash = 14695981039346656037ULL;
    auto read_checked = [&](void* dst, size_t nbytes) -> bool {
        in.read(static_cast<char*>(dst), static_cast<std::streamsize>(nbytes));
        if (!in || static_cast<size_t>(in.gcount()) != nbytes)
            return false;
        running_hash = fnv1a_hash_bytes(dst, nbytes, running_hash);
        return true;
    };

    char magic[4] = {};
    uint64_t file_model_size = 0;
    int64_t file_model_mtime = 0;
    uint32_t file_storage_flags = 0;
    int32_t file_layers = 0;
    int32_t file_prefix_len = 0;
    if (!read_checked(magic, 4)
        || !read_checked(&file_model_size, sizeof(file_model_size))
        || !read_checked(&file_model_mtime, sizeof(file_model_mtime))
        || !read_checked(&file_storage_flags, sizeof(file_storage_flags))
        || !read_checked(&file_layers, sizeof(file_layers))
        || !read_checked(&file_prefix_len, sizeof(file_prefix_len)))
        return false;

    if (std::memcmp(magic, "QTP2", 4) != 0
        || file_model_size != expect_size || file_model_mtime != expect_mtime
        || file_storage_flags != expect_storage_flags
        || file_layers != expect_layers || file_prefix_len != (int32_t)expect_ids.size())
        return false;

    std::vector<int> file_ids((size_t)file_prefix_len);
    if (!read_checked(file_ids.data(), file_ids.size() * sizeof(int)) || file_ids != expect_ids)
        return false;

    auto read_mat = [&](ncnn::Mat& m) -> bool {
        int32_t hdr[7] = {}; // dims, w, h, c, elemsize, elempack, cstep
        if (!read_checked(hdr, sizeof(hdr)))
            return false;
        const int dims = hdr[0];
        const int w = hdr[1];
        const int h = hdr[2];
        const int c = hdr[3];
        const int elemsize = hdr[4];
        const int elempack = hdr[5];
        const int cstep_i32 = hdr[6];
        if (dims != 3 || w != kHeadDim || h != (int)expect_ids.size()
            || c <= 0 || c > 64
            || (elempack != 1 && elempack != 4 && elempack != 8 && elempack != 16)
            || c * elempack > 64
            || (elemsize != elempack * 2 && elemsize != elempack * 4)
            || cstep_i32 < w * h
            || (cstep_i32 % w) != 0)
            return false;
        const int alloc_h = cstep_i32 / w;
        // ncnn CPU SDPA reserves up to min(h, 256) + 16 extra kvcache rows.
        if (alloc_h < h || alloc_h > h + 272)
            return false;
        // Allocate with full panel-packed capacity height so m.cstep matches saved x86/Vulkan stride,
        // then restore logical sequence length m.h = h.
        m.create(w, alloc_h, c, (size_t)elemsize, elempack);
        if (m.empty() || m.cstep != (size_t)cstep_i32)
            return false;
        m.h = h;
        const size_t chan_bytes = (size_t)cstep_i32 * (size_t)elemsize;
        for (int q = 0; q < m.c; ++q)
        {
            if (!read_checked(m.channel(q).data, chan_bytes))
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

    uint64_t stored_hash = 0;
    in.read(reinterpret_cast<char*>(&stored_hash), sizeof(stored_hash));
    if (!in || in.gcount() != (std::streamsize)sizeof(stored_hash) || stored_hash != running_hash)
        return false;
    if (in.peek() != std::char_traits<char>::eof())
        return false;

    keys = std::move(loaded_k);
    values = std::move(loaded_v);
    return true;
}

void save_te_prefix_disk_cache(
    const std::string& path,
    uint64_t model_size,
    int64_t model_mtime,
    uint32_t storage_flags,
    int kv_layers,
    const std::vector<int>& prefix_ids,
    const std::vector<ncnn::Mat>& keys,
    const std::vector<ncnn::Mat>& values)
{
    if (path.empty() || (int)keys.size() != kv_layers || (int)values.size() != kv_layers)
        return;
#ifdef _WIN32
    const unsigned long pid = static_cast<unsigned long>(_getpid());
#else
    const unsigned long pid = static_cast<unsigned long>(getpid());
#endif
    const uint64_t seq = g_te_tmp_seq.fetch_add(1, std::memory_order_relaxed);
    const std::string tmp_path = path + ".tmp." + std::to_string(pid) + "." + std::to_string(seq);
    std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
    if (!out)
        return;

    uint64_t running_hash = 14695981039346656037ULL;
    auto write_hashed = [&](const void* src, size_t nbytes) -> bool {
        out.write(static_cast<const char*>(src), static_cast<std::streamsize>(nbytes));
        if (!out)
            return false;
        running_hash = fnv1a_hash_bytes(src, nbytes, running_hash);
        return true;
    };

    const char magic[4] = {'Q', 'T', 'P', '2'};
    const int32_t flayers = kv_layers;
    const int32_t fplen = (int32_t)prefix_ids.size();
    bool ok = write_hashed(magic, 4)
        && write_hashed(&model_size, sizeof(model_size))
        && write_hashed(&model_mtime, sizeof(model_mtime))
        && write_hashed(&storage_flags, sizeof(storage_flags))
        && write_hashed(&flayers, sizeof(flayers))
        && write_hashed(&fplen, sizeof(fplen))
        && write_hashed(prefix_ids.data(), prefix_ids.size() * sizeof(int));

    auto write_mat = [&](const ncnn::Mat& m) -> bool {
        if (m.empty() || m.dims != 3 || m.w != kHeadDim || m.cstep < (size_t)m.w * (size_t)m.h
            || (m.cstep % (size_t)m.w) != 0 || m.cstep > (size_t)INT32_MAX)
            return false;
        const int32_t hdr[7] = {
            m.dims, m.w, m.h, m.c, (int32_t)m.elemsize, m.elempack, (int32_t)m.cstep
        };
        if (!write_hashed(hdr, sizeof(hdr)))
            return false;
        const size_t chan_bytes = m.cstep * m.elemsize;
        for (int q = 0; q < m.c; ++q)
        {
            if (!write_hashed(m.channel(q).data, chan_bytes))
                return false;
        }
        return true;
    };

    for (int l = 0; ok && l < kv_layers; ++l)
        ok = write_mat(keys[l]) && write_mat(values[l]);

    if (ok)
    {
        out.write(reinterpret_cast<const char*>(&running_hash), sizeof(running_hash));
        ok = static_cast<bool>(out);
    }
    out.flush();
    out.close();
    if (!ok)
    {
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
        return;
    }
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
        const uint32_t storage_flags = compute_te_storage_flags(models_.text_encoder->opt);

        std::error_code stat_ec;
        const auto raw_sz = std::filesystem::file_size(model_bin, stat_ec);
        const uint64_t model_size = stat_ec ? 0ULL : static_cast<uint64_t>(raw_sz);
        std::error_code mt_ec;
        const auto raw_mt = std::filesystem::last_write_time(model_bin, mt_ec);
        const int64_t model_mtime = mt_ec ? 0LL : static_cast<int64_t>(raw_mt.time_since_epoch().count());
        std::error_code can_ec;
        const auto canon_p = std::filesystem::weakly_canonical(model_bin, can_ec);
        const std::string canon_model_bin = can_ec ? model_bin : canon_p.string();

        auto cache_matches = [&](const TePrefixCacheEntry& e) {
            return e.canon_model_bin == canon_model_bin
                && e.model_size == model_size
                && e.model_mtime == model_mtime
                && e.storage_flags == storage_flags
                && e.kv_layers == kv_layers
                && e.prefix_ids == prefix_vec;
        };
        auto insert_ram_cache = [&](const std::vector<ncnn::Mat>& ks, const std::vector<ncnn::Mat>& vs) {
            std::lock_guard<std::mutex> lock(g_te_prefix_cache_mu);
            for (const auto& entry : g_te_prefix_cache)
                if (cache_matches(entry))
                    return;
            if (g_te_prefix_cache.size() >= 4)
                g_te_prefix_cache.erase(g_te_prefix_cache.begin());
            g_te_prefix_cache.push_back(TePrefixCacheEntry{
                canon_model_bin, model_size, model_mtime, storage_flags, kv_layers, prefix_vec, ks, vs
            });
        };

        std::vector<ncnn::Mat> cached_k;
        std::vector<ncnn::Mat> cached_v;
        const char* cache_source = "prefill";
        {
            std::lock_guard<std::mutex> lock(g_te_prefix_cache_mu);
            for (const auto& entry : g_te_prefix_cache)
            {
                if (cache_matches(entry))
                {
                    cached_k = entry.keys;
                    cached_v = entry.values;
                    cache_source = "mem_hit";
                    break;
                }
            }
        }

        std::string disk_path;
        if (std::strcmp(cache_source, "prefill") == 0)
        {
            disk_path = make_te_prefix_disk_path(canon_model_bin, model_size, model_mtime, storage_flags, kv_layers, prefix_vec);
            if (load_te_prefix_disk_cache(disk_path, model_size, model_mtime, storage_flags, kv_layers, prefix_vec, cached_k, cached_v))
            {
                cache_source = "disk_hit";
                insert_ram_cache(cached_k, cached_v);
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

            save_te_prefix_disk_cache(disk_path, model_size, model_mtime, storage_flags, kv_layers, prefix_vec, cached_k, cached_v);
            insert_ram_cache(cached_k, cached_v);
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

        // Bind a distinct local KV allocator on u_ex so CPU SDPA never reuses/mutates
        // the shared prefix cache buffers in-place (cached_k/v have allocator == nullptr).
        ncnn::PoolAllocator decode_kv_allocator;
        ncnn::Extractor u_ex = models_.text_encoder->create_extractor();
        u_ex.set_kvcache_allocator(&decode_kv_allocator);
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
