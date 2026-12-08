#include "kernels.cuh"
#include "cuda_check.h"
#include <cmath>
#include <algorithm>
#include <sstream>

namespace {

constexpr int TILE = 16;
constexpr int RAD = 2;  // 5x5 kernel
__constant__ float c_gauss[25];

__device__ __forceinline__ uint8_t toByte(float v) {
    return (uint8_t)fminf(fmaxf(v + 0.5f, 0.f), 255.f);
}

// Shared-memory tiled 5x5 Gaussian with clamped borders.
__global__ void blurKernel(const uint8_t *in, uint8_t *out, int w, int h) {
    __shared__ uint8_t tile[TILE + 2 * RAD][TILE + 2 * RAD];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int gx = blockIdx.x * TILE + tx, gy = blockIdx.y * TILE + ty;

    for (int i = ty; i < TILE + 2 * RAD; i += TILE)
        for (int j = tx; j < TILE + 2 * RAD; j += TILE) {
            int sx = min(max((int)blockIdx.x * TILE + j - RAD, 0), w - 1);
            int sy = min(max((int)blockIdx.y * TILE + i - RAD, 0), h - 1);
            tile[i][j] = in[sy * w + sx];
        }
    __syncthreads();

    if (gx < w && gy < h) {
        float acc = 0.f;
        for (int dy = 0; dy < 5; ++dy)
            for (int dx = 0; dx < 5; ++dx)
                acc += c_gauss[dy * 5 + dx] * tile[ty + dy][tx + dx];
        out[gy * w + gx] = toByte(acc);
    }
}

__device__ __forceinline__ int px(const uint8_t *img, int x, int y, int w, int h) {
    return img[min(max(y, 0), h - 1) * w + min(max(x, 0), w - 1)];
}

__global__ void sobelKernel(const uint8_t *in, uint8_t *out, int w, int h, int thr) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int gx = -px(in, x - 1, y - 1, w, h) + px(in, x + 1, y - 1, w, h)
             - 2 * px(in, x - 1, y, w, h) + 2 * px(in, x + 1, y, w, h)
             - px(in, x - 1, y + 1, w, h) + px(in, x + 1, y + 1, w, h);
    int gy = -px(in, x - 1, y - 1, w, h) - 2 * px(in, x, y - 1, w, h) - px(in, x + 1, y - 1, w, h)
             + px(in, x - 1, y + 1, w, h) + 2 * px(in, x, y + 1, w, h) + px(in, x + 1, y + 1, w, h);
    float mag = sqrtf((float)(gx * gx + gy * gy));
    uint8_t m = (uint8_t)fminf(mag, 255.f);
    out[y * w + x] = thr > 0 ? (m >= thr ? 255 : 0) : m;
}

__global__ void unsharpKernel(const uint8_t *orig, const uint8_t *blurred, uint8_t *out,
                              int n, float amount) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float o = orig[i];
    out[i] = toByte(o + amount * (o - (float)blurred[i]));
}

// Per-block shared histogram, merged into the global one with atomics.
__global__ void histKernel(const uint8_t *in, unsigned int *hist, int n) {
    __shared__ unsigned int local[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) local[i] = 0;
    __syncthreads();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        atomicAdd(&local[in[i]], 1u);
    __syncthreads();
    for (int i = threadIdx.x; i < 256; i += blockDim.x)
        if (local[i]) atomicAdd(&hist[i], local[i]);
}

// Single block of 256 threads: inclusive scan -> CDF -> equalisation LUT.
__global__ void lutKernel(const unsigned int *hist, uint8_t *lut, int total) {
    __shared__ unsigned int scan[2][256];
    __shared__ unsigned int cdfMin;
    const int t = threadIdx.x;
    if (t == 0) cdfMin = 0xFFFFFFFFu;
    scan[0][t] = hist[t];
    __syncthreads();
    int src = 0;
    for (int off = 1; off < 256; off <<= 1) {
        scan[src ^ 1][t] = scan[src][t] + (t >= off ? scan[src][t - off] : 0u);
        src ^= 1;
        __syncthreads();
    }
    unsigned int cdf = scan[src][t];
    if (hist[t] > 0) atomicMin(&cdfMin, cdf);
    __syncthreads();
    if ((unsigned int)total == cdfMin) { lut[t] = (uint8_t)t; return; }
    float v = (float)(cdf - cdfMin) * 255.0f / (float)((unsigned int)total - cdfMin);
    lut[t] = toByte(v);
}

__global__ void applyLutKernel(const uint8_t *in, const uint8_t *lut, uint8_t *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = lut[in[i]];
}

}  // namespace

void DeviceWork::allocate(size_t maxPixels) {
    CUDA_CHECK(cudaMalloc(&a, maxPixels));
    CUDA_CHECK(cudaMalloc(&b, maxPixels));
    CUDA_CHECK(cudaMalloc(&tmp, maxPixels));
    CUDA_CHECK(cudaMalloc(&hist, 256 * sizeof(unsigned int)));
    CUDA_CHECK(cudaMalloc(&lut, 256));
}

void DeviceWork::release() {
    cudaFree(a); cudaFree(b); cudaFree(tmp); cudaFree(hist); cudaFree(lut);
}

bool parseOps(const std::string &csv, std::vector<Op> &ops) {
    std::stringstream ss(csv);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok == "blur") ops.push_back(Op::Blur);
        else if (tok == "sobel") ops.push_back(Op::Sobel);
        else if (tok == "equalize") ops.push_back(Op::Equalize);
        else if (tok == "sharpen") ops.push_back(Op::Sharpen);
        else return false;
    }
    return !ops.empty();
}

std::string opsTag(const std::vector<Op> &ops) {
    static const char *names[] = {"blur", "sobel", "equalize", "sharpen"};
    std::string s;
    for (size_t i = 0; i < ops.size(); ++i) s += (i ? "-" : "") + std::string(names[(int)ops[i]]);
    return s;
}

void uploadGaussianWeights(float sigma) {
    float w[25], sum = 0.f;
    for (int y = -RAD; y <= RAD; ++y)
        for (int x = -RAD; x <= RAD; ++x) {
            float v = expf(-(x * x + y * y) / (2.f * sigma * sigma));
            w[(y + RAD) * 5 + (x + RAD)] = v;
            sum += v;
        }
    for (float &v : w) v /= sum;
    CUDA_CHECK(cudaMemcpyToSymbol(c_gauss, w, sizeof(w)));
}

uint8_t *runChain(const std::vector<Op> &ops, DeviceWork &wk, int w, int h,
                  const Params &p, cudaStream_t s) {
    const int n = w * h;
    const dim3 blk2d(TILE, TILE);
    const dim3 grd2d((w + TILE - 1) / TILE, (h + TILE - 1) / TILE);
    const int blk1d = 256, grd1d = (n + blk1d - 1) / blk1d;
    uint8_t *cur = wk.a, *nxt = wk.b;

    for (Op op : ops) {
        switch (op) {
        case Op::Blur:
            blurKernel<<<grd2d, blk2d, 0, s>>>(cur, nxt, w, h);
            break;
        case Op::Sobel:
            sobelKernel<<<grd2d, blk2d, 0, s>>>(cur, nxt, w, h, p.threshold);
            break;
        case Op::Sharpen:
            blurKernel<<<grd2d, blk2d, 0, s>>>(cur, wk.tmp, w, h);
            unsharpKernel<<<grd1d, blk1d, 0, s>>>(cur, wk.tmp, nxt, n, p.amount);
            break;
        case Op::Equalize:
            CUDA_CHECK(cudaMemsetAsync(wk.hist, 0, 256 * sizeof(unsigned int), s));
            histKernel<<<std::min(grd1d, 64), blk1d, 0, s>>>(cur, wk.hist, n);
            lutKernel<<<1, 256, 0, s>>>(wk.hist, wk.lut, n);
            applyLutKernel<<<grd1d, blk1d, 0, s>>>(cur, wk.lut, nxt, n);
            break;
        }
        CUDA_CHECK(cudaGetLastError());
        uint8_t *t = cur; cur = nxt; nxt = t;
    }
    return cur;
}
