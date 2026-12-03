// qwen-image implemented with ncnn library

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "mat.h"

namespace qwenimage {

struct QwenRgbImage
{
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb;
};

struct QwenRgbaImage
{
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgba;
};

bool load_rgb_image(const std::string& path, QwenRgbImage& image);
bool load_rgba_image(const std::string& path, QwenRgbaImage& image);
bool decode_rgb_from_memory(const uint8_t* data, size_t size, QwenRgbImage& image);
bool save_rgb_png(const std::string& path, const QwenRgbImage& image);
bool save_float_png(const std::string& path, const std::vector<float>& image, int width, int height);
std::string make_batch_output_path(const std::string& path, int b, int batch);

bool save_rgba_float_png(const std::string& path, ncnn::Mat& image);
bool encode_rgba_float_to_memory(ncnn::Mat& image, const std::string& format, std::vector<uint8_t>& out);
bool encode_pixels_to_memory(const uint8_t* pixels, int width, int height, int channels, const std::string& format, std::vector<uint8_t>& out);
} // namespace qwenimage
