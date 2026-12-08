// CPU reference of every GPU operation. Used ONLY by --verify to check that the
// CUDA kernels produce the same pixels; all real processing happens on the GPU.
#pragma once
#include "kernels.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace cpuref {

inline uint8_t toByte(float v) { return (uint8_t)std::fmin(std::fmax(v + 0.5f, 0.f), 255.f); }
inline int at(const std::vector<uint8_t> &im, int x, int y, int w, int h) {
    return im[std::min(std::max(y, 0), h - 1) * w + std::min(std::max(x, 0), w - 1)];
}

inline std::vector<uint8_t> blur(const std::vector<uint8_t> &in, int w, int h, float sigma) {
    float k[25], sum = 0.f;
    for (int y = -2; y <= 2; ++y)
        for (int x = -2; x <= 2; ++x) {
            float v = expf(-(x * x + y * y) / (2.f * sigma * sigma));
            k[(y + 2) * 5 + x + 2] = v; sum += v;
        }
    for (float &v : k) v /= sum;
    std::vector<uint8_t> out(in.size());
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            float acc = 0.f;
            for (int dy = 0; dy < 5; ++dy)
                for (int dx = 0; dx < 5; ++dx) acc += k[dy * 5 + dx] * at(in, x + dx - 2, y + dy - 2, w, h);
            out[y * w + x] = toByte(acc);
        }
    return out;
}

inline std::vector<uint8_t> sobel(const std::vector<uint8_t> &in, int w, int h, int thr) {
    std::vector<uint8_t> out(in.size());
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            int gx = -at(in, x - 1, y - 1, w, h) + at(in, x + 1, y - 1, w, h) - 2 * at(in, x - 1, y, w, h) +
                     2 * at(in, x + 1, y, w, h) - at(in, x - 1, y + 1, w, h) + at(in, x + 1, y + 1, w, h);
            int gy = -at(in, x - 1, y - 1, w, h) - 2 * at(in, x, y - 1, w, h) - at(in, x + 1, y - 1, w, h) +
                     at(in, x - 1, y + 1, w, h) + 2 * at(in, x, y + 1, w, h) + at(in, x + 1, y + 1, w, h);
            uint8_t m = (uint8_t)std::fmin(sqrtf((float)(gx * gx + gy * gy)), 255.f);
            out[y * w + x] = thr > 0 ? (m >= thr ? 255 : 0) : m;
        }
    return out;
}

inline std::vector<uint8_t> sharpen(const std::vector<uint8_t> &in, int w, int h, float sigma, float amount) {
    std::vector<uint8_t> b = blur(in, w, h, sigma), out(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        float o = in[i];
        out[i] = toByte(o + amount * (o - (float)b[i]));
    }
    return out;
}

inline std::vector<uint8_t> equalize(const std::vector<uint8_t> &in) {
    unsigned int hist[256] = {0}, cdf[256], run = 0, cdfMin = 0xFFFFFFFFu;
    for (uint8_t v : in) hist[v]++;
    for (int i = 0; i < 256; ++i) { run += hist[i]; cdf[i] = run; if (hist[i] && cdf[i] < cdfMin) cdfMin = cdf[i]; }
    unsigned int total = (unsigned int)in.size();
    uint8_t lut[256];
    for (int i = 0; i < 256; ++i)
        lut[i] = (total == cdfMin) ? (uint8_t)i : toByte((float)(cdf[i] - cdfMin) * 255.0f / (float)(total - cdfMin));
    std::vector<uint8_t> out(in.size());
    for (size_t i = 0; i < in.size(); ++i) out[i] = lut[in[i]];
    return out;
}

inline std::vector<uint8_t> runChain(const std::vector<Op> &ops, std::vector<uint8_t> img, int w, int h, const Params &p) {
    for (Op op : ops) {
        switch (op) {
        case Op::Blur: img = blur(img, w, h, p.sigma); break;
        case Op::Sobel: img = sobel(img, w, h, p.threshold); break;
        case Op::Sharpen: img = sharpen(img, w, h, p.sigma, p.amount); break;
        case Op::Equalize: img = equalize(img); break;
        }
    }
    return img;
}

}  // namespace cpuref
