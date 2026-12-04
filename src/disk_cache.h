// qwen-image implemented with ncnn library

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "mat.h"

namespace qwenimage {

enum class DiskCacheKind : uint32_t
{
    VisionFeatures = 1,
    VaeLatent = 2,
    EditCondition = 3,
    TextCondition = 4,
};

// In-memory binary serialization (QIC1 format) for distributed encode -> denoise transfer.
bool serialize_cache_blob(
    DiskCacheKind kind,
    const std::vector<uint8_t>& meta,
    const std::vector<ncnn::Mat>& mats,
    std::vector<uint8_t>& out_blob);

bool deserialize_cache_blob(
    const uint8_t* data,
    size_t size,
    DiskCacheKind expected_kind,
    std::vector<uint8_t>& meta_out,
    std::vector<ncnn::Mat>& mats_out);

// Lightweight 128-bit dual-lane FNV-1a content hasher (hex string output)
class ContentHasher
{
public:
    void update(const void* data, size_t len);
    void update_str(const std::string& s);
    void update_mat(const ncnn::Mat& m);
    template <typename T>
    void update_pod(const T& v)
    {
        update(&v, sizeof(T));
    }
    std::string hex() const;

private:
    uint64_t h1_ = 14695981039346656037ULL;
    uint64_t h2_ = 1099511628211ULL ^ 0x9e3779b97f4a7c15ULL;
};

// Crash-safe, bounded-size LRU disk cache for L1 (Vision/VAE) & L2 (EditCondition) tensors
class DiskLruCache
{
public:
    // Initializes cache directory and byte limit from env vars:
    //   QI_DISK_CACHE_DIR (default: <model_dir>/../.cache/qwenimage_disk_cache)
    //   QI_DISK_CACHE_MB  (default: 2048; 0 disables disk caching)
    void configure(const std::string& model_dir);
    bool enabled() const { return enabled_; }
    const std::string& dir() const { return cache_dir_; }

    bool exists(DiskCacheKind kind, const std::string& key) const;
    void remove_entry(DiskCacheKind kind, const std::string& key) const;

    bool load_entry(
        DiskCacheKind kind,
        const std::string& key,
        std::vector<uint8_t>& meta_out,
        std::vector<ncnn::Mat>& mats_out) const;

    bool save_entry(
        DiskCacheKind kind,
        const std::string& key,
        const std::vector<uint8_t>& meta,
        const std::vector<ncnn::Mat>& mats) const;

private:
    std::string entry_path(DiskCacheKind kind, const std::string& key) const;
    void evict_if_needed(const std::string& protect_path = std::string()) const;

    bool enabled_ = false;
    std::string cache_dir_;
    uint64_t max_bytes_ = 2048ULL * 1024 * 1024;
};

} // namespace qwenimage
