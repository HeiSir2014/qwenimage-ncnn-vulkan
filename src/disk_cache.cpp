// qwen-image implemented with ncnn library

#include "disk_cache.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>

#ifdef _WIN32
#include <process.h>
#define QI_GETPID() _getpid()
#else
#include <unistd.h>
#define QI_GETPID() getpid()
#endif

namespace qwenimage {

namespace fs = std::filesystem;

namespace {

constexpr uint32_t kDiskCacheMagic = 0x31434951U; // "QIC1"
constexpr uint32_t kDiskCacheVersion = 1U;

struct DiskCacheHeader
{
    uint32_t magic = kDiskCacheMagic;
    uint32_t version = kDiskCacheVersion;
    uint32_t kind = 0;
    uint32_t mat_count = 0;
    uint32_t meta_bytes = 0;
    uint32_t reserved = 0;
};

struct DiskMatHeader
{
    int32_t dims = 0;
    int32_t w = 0;
    int32_t h = 0;
    int32_t d = 0;
    int32_t c = 0;
    uint32_t elemsize = 0;
    uint64_t payload_bytes = 0;
};

const char* kind_prefix(DiskCacheKind kind)
{
    switch (kind)
    {
    case DiskCacheKind::VisionFeatures: return "l1_vis_";
    case DiskCacheKind::VaeLatent: return "l1_vae_";
    case DiskCacheKind::EditCondition: return "l2_cnd_";
    case DiskCacheKind::TextCondition: return "l2_txt_";
    }
    return "qi_";
}

bool write_all(std::ofstream& ofs, const void* data, size_t bytes)
{
    if (bytes == 0)
        return true;
    ofs.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    return ofs.good();
}

bool read_all(std::ifstream& ifs, void* data, size_t bytes)
{
    if (bytes == 0)
        return true;
    ifs.read(static_cast<char*>(data), static_cast<std::streamsize>(bytes));
    return ifs.good() && static_cast<size_t>(ifs.gcount()) == bytes;
}

} // namespace

void ContentHasher::update(const void* data, size_t len)
{
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; i++)
    {
        h1_ ^= p[i];
        h1_ *= 1099511628211ULL;
        h2_ ^= static_cast<uint64_t>(p[i]) + 0x9e3779b97f4a7c15ULL + (h2_ << 6) + (h2_ >> 2);
    }
}

void ContentHasher::update_str(const std::string& s)
{
    const uint64_t n = static_cast<uint64_t>(s.size());
    update(&n, sizeof(n));
    if (!s.empty())
        update(s.data(), s.size());
}

void ContentHasher::update_mat(const ncnn::Mat& m)
{
    const int32_t meta[6] = {
        m.dims, m.w, m.h, m.d, m.c, static_cast<int32_t>(m.elemsize)
    };
    update(meta, sizeof(meta));
    if (m.empty())
        return;

    if (m.dims == 1)
    {
        update(m.data, static_cast<size_t>(m.w) * m.elemsize);
    }
    else if (m.dims == 2)
    {
        const size_t row_bytes = static_cast<size_t>(m.w) * m.elemsize;
        for (int y = 0; y < m.h; y++)
            update(m.row(y), row_bytes);
    }
    else if (m.dims == 3)
    {
        const size_t row_bytes = static_cast<size_t>(m.w) * m.elemsize;
        for (int q = 0; q < m.c; q++)
        {
            const ncnn::Mat ch = m.channel(q);
            for (int y = 0; y < m.h; y++)
                update(ch.row(y), row_bytes);
        }
    }
    else
    {
        update(m.data, m.total() * m.elemsize);
    }
}

std::string ContentHasher::hex() const
{
    char buf[33];
    std::snprintf(buf, sizeof(buf), "%016llx%016llx",
        static_cast<unsigned long long>(h1_),
        static_cast<unsigned long long>(h2_));
    return std::string(buf);
}

void DiskLruCache::configure(const std::string& model_dir)
{
    enabled_ = false;
    max_bytes_ = 2048ULL * 1024 * 1024;

    if (const char* mb_env = std::getenv("QI_DISK_CACHE_MB"))
    {
        const long long mb = std::atoll(mb_env);
        if (mb <= 0)
            return;
        max_bytes_ = static_cast<uint64_t>(mb) * 1024ULL * 1024ULL;
    }

    fs::path dir_path;
    if (const char* dir_env = std::getenv("QI_DISK_CACHE_DIR"); dir_env && dir_env[0] != '\0')
    {
        dir_path = fs::path(dir_env);
    }
    else if (!model_dir.empty())
    {
        fs::path base = fs::path(model_dir).lexically_normal();
        if (base.filename().empty())
            base = base.parent_path();
        dir_path = base.parent_path() / ".cache" / "qwenimage_disk_cache";
    }
    else
    {
        return;
    }

    std::error_code ec;
    fs::create_directories(dir_path, ec);
    if (ec)
        return;

    cache_dir_ = dir_path.string();
    enabled_ = true;
}

std::string DiskLruCache::entry_path(DiskCacheKind kind, const std::string& key) const
{
    return (fs::path(cache_dir_) / (std::string(kind_prefix(kind)) + key + ".qicache")).string();
}

bool DiskLruCache::exists(DiskCacheKind kind, const std::string& key) const
{
    if (!enabled_ || key.empty())
        return false;
    std::error_code ec;
    const std::string path = entry_path(kind, key);
    if (!fs::is_regular_file(path, ec) || ec)
        return false;
    const uint64_t sz = fs::file_size(path, ec);
    return !ec && sz >= sizeof(DiskCacheHeader);
}

void DiskLruCache::remove_entry(DiskCacheKind kind, const std::string& key) const
{
    if (!enabled_ || key.empty())
        return;
    std::error_code ec;
    fs::remove(entry_path(kind, key), ec);
}

bool DiskLruCache::load_entry(
    DiskCacheKind kind,
    const std::string& key,
    std::vector<uint8_t>& meta_out,
    std::vector<ncnn::Mat>& mats_out) const
{
    if (!enabled_ || key.empty())
        return false;

    const std::string path = entry_path(kind, key);
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open())
        return false;

    auto fail_corrupt = [&]() -> bool {
        ifs.close();
        std::error_code ec;
        fs::remove(path, ec);
        meta_out.clear();
        mats_out.clear();
        return false;
    };

    DiskCacheHeader hdr;
    if (!read_all(ifs, &hdr, sizeof(hdr))
        || hdr.magic != kDiskCacheMagic
        || hdr.version != kDiskCacheVersion
        || hdr.kind != static_cast<uint32_t>(kind)
        || hdr.mat_count > 64
        || hdr.meta_bytes > (16U * 1024U * 1024U))
    {
        return fail_corrupt();
    }

    meta_out.resize(hdr.meta_bytes);
    if (!read_all(ifs, meta_out.data(), hdr.meta_bytes))
        return fail_corrupt();

    constexpr uint64_t kMaxMatPayloadBytes = 512ULL * 1024ULL * 1024ULL;
    mats_out.clear();
    mats_out.resize(hdr.mat_count);
    for (uint32_t i = 0; i < hdr.mat_count; i++)
    {
        DiskMatHeader mh;
        if (!read_all(ifs, &mh, sizeof(mh)))
            return fail_corrupt();
        if (mh.dims == 0)
            continue;

        if (mh.dims < 1 || mh.dims > 4
            || (mh.elemsize != 1 && mh.elemsize != 2 && mh.elemsize != 4 && mh.elemsize != 8)
            || mh.payload_bytes == 0 || mh.payload_bytes > kMaxMatPayloadBytes)
        {
            return fail_corrupt();
        }
        if (mh.w <= 0
            || (mh.dims >= 2 && mh.h <= 0)
            || (mh.dims >= 3 && mh.c <= 0)
            || (mh.dims == 4 && mh.d <= 0))
        {
            return fail_corrupt();
        }

        ncnn::Mat m;
        if (mh.dims == 1)
            m.create(mh.w, static_cast<size_t>(mh.elemsize));
        else if (mh.dims == 2)
            m.create(mh.w, mh.h, static_cast<size_t>(mh.elemsize));
        else if (mh.dims == 3)
            m.create(mh.w, mh.h, mh.c, static_cast<size_t>(mh.elemsize));
        else if (mh.dims == 4)
            m.create(mh.w, mh.h, mh.d, mh.c, static_cast<size_t>(mh.elemsize));
        else
            return fail_corrupt();

        if (m.empty())
            return fail_corrupt();

        if (mh.dims == 1)
        {
            const uint64_t expected = static_cast<uint64_t>(mh.w) * mh.elemsize;
            if (mh.payload_bytes != expected || !read_all(ifs, m.data, static_cast<size_t>(expected)))
                return fail_corrupt();
        }
        else if (mh.dims == 2)
        {
            const uint64_t row_bytes = static_cast<uint64_t>(mh.w) * mh.elemsize;
            if (mh.payload_bytes != row_bytes * static_cast<uint64_t>(mh.h))
                return fail_corrupt();
            for (int y = 0; y < mh.h; y++)
            {
                if (!read_all(ifs, m.row(y), static_cast<size_t>(row_bytes)))
                    return fail_corrupt();
            }
        }
        else if (mh.dims == 3)
        {
            const uint64_t row_bytes = static_cast<uint64_t>(mh.w) * mh.elemsize;
            if (mh.payload_bytes != row_bytes * static_cast<uint64_t>(mh.h) * static_cast<uint64_t>(mh.c))
                return fail_corrupt();
            for (int q = 0; q < mh.c; q++)
            {
                ncnn::Mat ch = m.channel(q);
                for (int y = 0; y < mh.h; y++)
                {
                    if (!read_all(ifs, ch.row(y), static_cast<size_t>(row_bytes)))
                        return fail_corrupt();
                }
            }
        }
        else
        {
            const uint64_t expected = static_cast<uint64_t>(m.total()) * mh.elemsize;
            if (mh.payload_bytes != expected || !read_all(ifs, m.data, static_cast<size_t>(expected)))
                return fail_corrupt();
        }

        mats_out[i] = std::move(m);
    }

    ifs.close();
    // Touch mtime for LRU freshness
    std::error_code ec;
    fs::last_write_time(path, fs::file_time_type::clock::now(), ec);
    return true;
}

bool DiskLruCache::save_entry(
    DiskCacheKind kind,
    const std::string& key,
    const std::vector<uint8_t>& meta,
    const std::vector<ncnn::Mat>& mats) const
{
    if (!enabled_ || key.empty())
        return false;

    static std::atomic<uint64_t> tmp_seq{0};
    const std::string final_path = entry_path(kind, key);
    const std::string tmp_path = final_path + ".tmp." + std::to_string(QI_GETPID())
        + "." + std::to_string(tmp_seq.fetch_add(1, std::memory_order_relaxed));

    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open())
            return false;

        DiskCacheHeader hdr;
        hdr.kind = static_cast<uint32_t>(kind);
        hdr.mat_count = static_cast<uint32_t>(mats.size());
        hdr.meta_bytes = static_cast<uint32_t>(meta.size());

        if (!write_all(ofs, &hdr, sizeof(hdr)) || !write_all(ofs, meta.data(), meta.size()))
        {
            ofs.close();
            std::error_code ec;
            fs::remove(tmp_path, ec);
            return false;
        }

        for (const ncnn::Mat& m : mats)
        {
            DiskMatHeader mh;
            if (!m.empty())
            {
                mh.dims = m.dims;
                mh.w = m.w;
                mh.h = m.h;
                mh.d = m.d;
                mh.c = m.c;
                mh.elemsize = static_cast<uint32_t>(m.elemsize);
                if (m.dims == 1)
                    mh.payload_bytes = static_cast<uint64_t>(m.w) * m.elemsize;
                else if (m.dims == 2)
                    mh.payload_bytes = static_cast<uint64_t>(m.w) * m.h * m.elemsize;
                else if (m.dims == 3)
                    mh.payload_bytes = static_cast<uint64_t>(m.w) * m.h * m.c * m.elemsize;
                else
                    mh.payload_bytes = static_cast<uint64_t>(m.total()) * m.elemsize;
            }

            if (!write_all(ofs, &mh, sizeof(mh)))
            {
                ofs.close();
                std::error_code ec;
                fs::remove(tmp_path, ec);
                return false;
            }

            if (m.empty())
                continue;

            bool ok = true;
            if (m.dims == 1)
            {
                ok = write_all(ofs, m.data, static_cast<size_t>(mh.payload_bytes));
            }
            else if (m.dims == 2)
            {
                const size_t row_bytes = static_cast<size_t>(m.w) * m.elemsize;
                for (int y = 0; y < m.h && ok; y++)
                    ok = write_all(ofs, m.row(y), row_bytes);
            }
            else if (m.dims == 3)
            {
                const size_t row_bytes = static_cast<size_t>(m.w) * m.elemsize;
                for (int q = 0; q < m.c && ok; q++)
                {
                    const ncnn::Mat ch = m.channel(q);
                    for (int y = 0; y < m.h && ok; y++)
                        ok = write_all(ofs, ch.row(y), row_bytes);
                }
            }
            else
            {
                ok = write_all(ofs, m.data, static_cast<size_t>(mh.payload_bytes));
            }

            if (!ok)
            {
                ofs.close();
                std::error_code ec;
                fs::remove(tmp_path, ec);
                return false;
            }
        }
        ofs.flush();
        if (!ofs.good())
        {
            ofs.close();
            std::error_code ec;
            fs::remove(tmp_path, ec);
            return false;
        }
    }

    std::error_code ec;
    fs::rename(tmp_path, final_path, ec);
    if (ec)
    {
        // Windows rename fails if destination already exists; remove then rename.
        fs::remove(final_path, ec);
        ec.clear();
        fs::rename(tmp_path, final_path, ec);
        if (ec)
        {
            fs::remove(tmp_path, ec);
            return false;
        }
    }

    evict_if_needed(final_path);
    return true;
}

void DiskLruCache::evict_if_needed(const std::string& protect_path) const
{
    if (!enabled_ || max_bytes_ == 0)
        return;

    struct CacheFile
    {
        fs::path path;
        uint64_t size = 0;
        fs::file_time_type mtime;
    };

    std::vector<CacheFile> files;
    uint64_t total_bytes = 0;
    std::error_code ec;

    for (const auto& entry : fs::directory_iterator(cache_dir_, ec))
    {
        if (ec)
            break;
        std::error_code item_ec;
        if (!entry.is_regular_file(item_ec) || item_ec)
            continue;
        const auto ext = entry.path().extension().string();
        if (ext != ".qicache")
            continue;
        const uint64_t sz = entry.file_size(item_ec);
        if (item_ec)
            continue;
        const auto mt = entry.last_write_time(item_ec);
        if (item_ec)
            continue;
        total_bytes += sz;
        files.push_back({entry.path(), sz, mt});
    }

    if (total_bytes <= max_bytes_)
        return;

    std::sort(files.begin(), files.end(), [](const CacheFile& a, const CacheFile& b) {
        return a.mtime < b.mtime;
    });

    const uint64_t target_bytes = (max_bytes_ * 85ULL) / 100ULL;
    const fs::path protected_fp = protect_path.empty() ? fs::path() : fs::path(protect_path);
    for (const auto& f : files)
    {
        if (total_bytes <= target_bytes)
            break;
        if (!protected_fp.empty() && f.path == protected_fp && f.size <= max_bytes_)
            continue;
        std::error_code rm_ec;
        fs::remove(f.path, rm_ec);
        if (!rm_ec)
            total_bytes = total_bytes > f.size ? (total_bytes - f.size) : 0;
    }
}

bool serialize_cache_blob(
    DiskCacheKind kind,
    const std::vector<uint8_t>& meta,
    const std::vector<ncnn::Mat>& mats,
    std::vector<uint8_t>& out_blob)
{
    out_blob.clear();
    if (mats.size() > 64 || meta.size() > (16U * 1024U * 1024U))
        return false;

    constexpr uint64_t kMaxMatPayloadBytes = 512ULL * 1024ULL * 1024ULL;
    size_t total_size = sizeof(DiskCacheHeader) + meta.size();
    std::vector<DiskMatHeader> mat_headers(mats.size());
    for (size_t i = 0; i < mats.size(); i++)
    {
        const ncnn::Mat& m = mats[i];
        DiskMatHeader& mh = mat_headers[i];
        if (!m.empty())
        {
            mh.dims = m.dims;
            mh.w = m.w;
            mh.h = m.h;
            mh.d = m.d;
            mh.c = m.c;
            mh.elemsize = static_cast<uint32_t>(m.elemsize);
            if (m.dims == 1)
                mh.payload_bytes = static_cast<uint64_t>(m.w) * m.elemsize;
            else if (m.dims == 2)
                mh.payload_bytes = static_cast<uint64_t>(m.w) * m.h * m.elemsize;
            else if (m.dims == 3)
                mh.payload_bytes = static_cast<uint64_t>(m.w) * m.h * m.c * m.elemsize;
            else
                mh.payload_bytes = static_cast<uint64_t>(m.total()) * m.elemsize;
            if (mh.payload_bytes > kMaxMatPayloadBytes)
                return false;
        }
        total_size += sizeof(DiskMatHeader) + static_cast<size_t>(mh.payload_bytes);
    }

    out_blob.reserve(total_size);
    auto append_bytes = [&](const void* p, size_t n) {
        if (n == 0)
            return;
        const auto* b = static_cast<const uint8_t*>(p);
        out_blob.insert(out_blob.end(), b, b + n);
    };

    DiskCacheHeader hdr;
    hdr.kind = static_cast<uint32_t>(kind);
    hdr.mat_count = static_cast<uint32_t>(mats.size());
    hdr.meta_bytes = static_cast<uint32_t>(meta.size());
    append_bytes(&hdr, sizeof(hdr));
    if (!meta.empty())
        append_bytes(meta.data(), meta.size());

    for (size_t i = 0; i < mats.size(); i++)
    {
        const ncnn::Mat& m = mats[i];
        const DiskMatHeader& mh = mat_headers[i];
        append_bytes(&mh, sizeof(mh));
        if (m.empty())
            continue;
        if (m.dims == 1)
        {
            append_bytes(m.data, static_cast<size_t>(m.w) * m.elemsize);
        }
        else if (m.dims == 2)
        {
            const size_t row_bytes = static_cast<size_t>(m.w) * m.elemsize;
            for (int y = 0; y < m.h; y++)
                append_bytes(m.row(y), row_bytes);
        }
        else if (m.dims == 3)
        {
            const size_t row_bytes = static_cast<size_t>(m.w) * m.elemsize;
            for (int q = 0; q < m.c; q++)
            {
                const ncnn::Mat ch = m.channel(q);
                for (int y = 0; y < m.h; y++)
                    append_bytes(ch.row(y), row_bytes);
            }
        }
        else
        {
            append_bytes(m.data, m.total() * m.elemsize);
        }
    }
    return true;
}

bool deserialize_cache_blob(
    const uint8_t* data,
    size_t size,
    DiskCacheKind expected_kind,
    std::vector<uint8_t>& meta_out,
    std::vector<ncnn::Mat>& mats_out)
{
    meta_out.clear();
    mats_out.clear();
    if (!data || size < sizeof(DiskCacheHeader))
        return false;

    size_t off = 0;
    auto read_bytes = [&](void* dst, size_t n) -> bool {
        if (n > size - off)
            return false;
        if (n > 0)
        {
            std::memcpy(dst, data + off, n);
            off += n;
        }
        return true;
    };

    DiskCacheHeader hdr;
    if (!read_bytes(&hdr, sizeof(hdr))
        || hdr.magic != kDiskCacheMagic
        || hdr.version != kDiskCacheVersion
        || hdr.kind != static_cast<uint32_t>(expected_kind)
        || hdr.mat_count > 64
        || hdr.meta_bytes > (16U * 1024U * 1024U))
    {
        return false;
    }

    meta_out.resize(hdr.meta_bytes);
    if (!read_bytes(meta_out.data(), hdr.meta_bytes))
        return false;

    constexpr uint64_t kMaxMatPayloadBytes = 512ULL * 1024ULL * 1024ULL;
    mats_out.resize(hdr.mat_count);
    for (uint32_t i = 0; i < hdr.mat_count; i++)
    {
        DiskMatHeader mh;
        if (!read_bytes(&mh, sizeof(mh)))
            return false;
        if (mh.dims == 0)
            continue;

        if (mh.dims < 1 || mh.dims > 4
            || (mh.elemsize != 1 && mh.elemsize != 2 && mh.elemsize != 4 && mh.elemsize != 8)
            || mh.payload_bytes == 0 || mh.payload_bytes > kMaxMatPayloadBytes)
        {
            return false;
        }
        if (mh.w <= 0
            || (mh.dims >= 2 && mh.h <= 0)
            || (mh.dims >= 3 && mh.c <= 0)
            || (mh.dims == 4 && mh.d <= 0))
        {
            return false;
        }

        ncnn::Mat m;
        if (mh.dims == 1)
            m.create(mh.w, static_cast<size_t>(mh.elemsize));
        else if (mh.dims == 2)
            m.create(mh.w, mh.h, static_cast<size_t>(mh.elemsize));
        else if (mh.dims == 3)
            m.create(mh.w, mh.h, mh.c, static_cast<size_t>(mh.elemsize));
        else if (mh.dims == 4)
            m.create(mh.w, mh.h, mh.d, mh.c, static_cast<size_t>(mh.elemsize));
        else
            return false;

        if (m.empty())
            return false;

        if (mh.dims == 1)
        {
            const uint64_t expected = static_cast<uint64_t>(mh.w) * mh.elemsize;
            if (mh.payload_bytes != expected || !read_bytes(m.data, static_cast<size_t>(expected)))
                return false;
        }
        else if (mh.dims == 2)
        {
            const uint64_t row_bytes = static_cast<uint64_t>(mh.w) * mh.elemsize;
            if (mh.payload_bytes != row_bytes * static_cast<uint64_t>(mh.h))
                return false;
            for (int y = 0; y < mh.h; y++)
            {
                if (!read_bytes(m.row(y), static_cast<size_t>(row_bytes)))
                    return false;
            }
        }
        else if (mh.dims == 3)
        {
            const uint64_t row_bytes = static_cast<uint64_t>(mh.w) * mh.elemsize;
            if (mh.payload_bytes != row_bytes * static_cast<uint64_t>(mh.h) * static_cast<uint64_t>(mh.c))
                return false;
            for (int q = 0; q < mh.c; q++)
            {
                ncnn::Mat ch = m.channel(q);
                for (int y = 0; y < mh.h; y++)
                {
                    if (!read_bytes(ch.row(y), static_cast<size_t>(row_bytes)))
                        return false;
                }
            }
        }
        else
        {
            const uint64_t expected = static_cast<uint64_t>(m.total()) * mh.elemsize;
            if (mh.payload_bytes != expected || !read_bytes(m.data, static_cast<size_t>(expected)))
                return false;
        }

        mats_out[i] = std::move(m);
    }

    return off == size;
}

} // namespace qwenimage
