#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include <string>
#include <vector>

enum class Op { Blur, Sobel, Equalize, Sharpen };

struct Params {
    float sigma = 1.4f;       // Gaussian sigma (blur / sharpen)
    float amount = 1.5f;      // unsharp-mask strength
    int threshold = 0;        // Sobel binarisation threshold, 0 = keep magnitude
};

// Per-stream device scratch space. Buffers are sized for the largest image.
struct DeviceWork {
    uint8_t *a = nullptr, *b = nullptr, *tmp = nullptr;
    unsigned int *hist = nullptr;
    uint8_t *lut = nullptr;
    void allocate(size_t maxPixels);
    void release();
};

bool parseOps(const std::string &csv, std::vector<Op> &ops);
std::string opsTag(const std::vector<Op> &ops);

// Uploads the 5x5 Gaussian weights to constant memory (call once).
void uploadGaussianWeights(float sigma);

// Runs the chain on work.a (already holding the input). Returns the device
// pointer that holds the final image (either work.a or work.b).
uint8_t *runChain(const std::vector<Op> &ops, DeviceWork &work, int w, int h,
                  const Params &p, cudaStream_t stream);
