// cuda-batch-vision: runs a chain of GPU image operations over a whole folder of
// 8-bit PGM images, overlapping transfers and compute with several CUDA streams.
#include "cpu_ref.h"
#include "cuda_check.h"
#include "kernels.cuh"
#include "pgm.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

struct Options {
    std::string input, output = "output/result", log = "";
    std::string ops = "blur,sobel";
    int streams = 4, limit = 0;
    bool verify = false;
    Params params;
};

static void usage(const char *exe) {
    std::cout << "Usage: " << exe << " --input <dir|file.pgm> [options]\n"
              << "  --output <dir>      output folder              (default output/result)\n"
              << "  --ops a,b,c         blur|sobel|equalize|sharpen (default blur,sobel)\n"
              << "  --sigma <f>         Gaussian sigma              (default 1.4)\n"
              << "  --amount <f>        unsharp strength            (default 1.5)\n"
              << "  --threshold <n>     binarise Sobel output       (default 0 = off)\n"
              << "  --streams <n>       CUDA streams                (default 4)\n"
              << "  --limit <n>         only first n images\n"
              << "  --log <file.csv>    per-image timing log\n"
              << "  --verify            compare every result with a CPU reference\n";
}

static bool parseArgs(int argc, char **argv, Options &o) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto val = [&]() -> const char * { return (i + 1 < argc) ? argv[++i] : nullptr; };
        const char *v = nullptr;
        if (a == "--verify") o.verify = true;
        else if (!(v = val())) return false;
        else if (a == "--input") o.input = v;
        else if (a == "--output") o.output = v;
        else if (a == "--ops") o.ops = v;
        else if (a == "--log") o.log = v;
        else if (a == "--sigma") o.params.sigma = (float)atof(v);
        else if (a == "--amount") o.params.amount = (float)atof(v);
        else if (a == "--threshold") o.params.threshold = atoi(v);
        else if (a == "--streams") o.streams = std::max(1, atoi(v));
        else if (a == "--limit") o.limit = atoi(v);
        else return false;
    }
    return !o.input.empty();
}

// One in-flight image: its own stream, pinned host buffers and device scratch.
struct Slot {
    cudaStream_t stream;
    cudaEvent_t t0, t1;
    DeviceWork work;
    uint8_t *hin = nullptr, *hout = nullptr;
    int w = 0, h = 0;
    std::string name;
    uint8_t *devResult = nullptr;
    bool busy = false;
};

int main(int argc, char **argv) {
    Options opt;
    if (!parseArgs(argc, argv, opt)) { usage(argv[0]); return 1; }

    std::vector<Op> ops;
    if (!parseOps(opt.ops, ops)) { std::cerr << "Unknown op in --ops " << opt.ops << "\n"; return 1; }

    // ---- collect input files ----
    std::vector<std::string> files;
    if (fs::is_directory(opt.input)) {
        for (auto &e : fs::directory_iterator(opt.input))
            if (e.path().extension() == ".pgm") files.push_back(e.path().string());
        std::sort(files.begin(), files.end());
    } else {
        files.push_back(opt.input);
    }
    if (opt.limit > 0 && (int)files.size() > opt.limit) files.resize(opt.limit);
    if (files.empty()) { std::cerr << "No .pgm files found in " << opt.input << "\n"; return 1; }

    // ---- pre-scan sizes so every slot can be allocated once ----
    size_t maxPixels = 0;
    for (auto &f : files) {
        int w, h;
        if (!pgm::query(f, w, h)) { std::cerr << "Unsupported/corrupt PGM: " << f << "\n"; return 1; }
        maxPixels = std::max(maxPixels, (size_t)w * h);
    }

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::cout << "Device: " << prop.name << " (SM " << prop.major << "." << prop.minor << ")\n"
              << "Images: " << files.size() << "  ops: " << opsTag(ops)
              << "  streams: " << opt.streams << "\n";

    fs::create_directories(opt.output);
    uploadGaussianWeights(opt.params.sigma);

    std::vector<Slot> slots(opt.streams);
    for (auto &s : slots) {
        CUDA_CHECK(cudaStreamCreate(&s.stream));
        CUDA_CHECK(cudaEventCreate(&s.t0));
        CUDA_CHECK(cudaEventCreate(&s.t1));
        CUDA_CHECK(cudaMallocHost(&s.hin, maxPixels));
        CUDA_CHECK(cudaMallocHost(&s.hout, maxPixels));
        s.work.allocate(maxPixels);
    }

    std::ofstream csv;
    if (!opt.log.empty()) {
        csv.open(opt.log);
        csv << "file,width,height,gpu_ms" << (opt.verify ? ",max_abs_diff" : "") << "\n";
    }

    const std::string tag = opsTag(ops);
    double gpuMsTotal = 0;
    unsigned long long pixels = 0;
    int worstDiff = 0, written = 0;

    // Finish one slot: wait for its stream, write the result, optionally verify.
    auto finish = [&](Slot &s) {
        if (!s.busy) return;
        CUDA_CHECK(cudaStreamSynchronize(s.stream));
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, s.t0, s.t1));
        gpuMsTotal += ms;
        pixels += (unsigned long long)s.w * s.h;

        std::string stem = fs::path(s.name).stem().string();
        std::string outPath = opt.output + "/" + stem + "_" + tag + ".pgm";
        if (!pgm::write(outPath, s.w, s.h, s.hout)) std::cerr << "Could not write " << outPath << "\n";
        else ++written;

        int diff = -1;
        if (opt.verify) {
            std::vector<uint8_t> in(s.hin, s.hin + (size_t)s.w * s.h);
            auto ref = cpuref::runChain(ops, in, s.w, s.h, opt.params);
            diff = 0;
            for (size_t i = 0; i < ref.size(); ++i) diff = std::max(diff, std::abs((int)ref[i] - (int)s.hout[i]));
            worstDiff = std::max(worstDiff, diff);
        }
        if (csv.is_open()) {
            csv << fs::path(s.name).filename().string() << "," << s.w << "," << s.h << "," << ms;
            if (opt.verify) csv << "," << diff;
            csv << "\n";
        }
        s.busy = false;
    };

    auto wall0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < files.size(); ++i) {
        Slot &s = slots[i % slots.size()];
        finish(s);  // free the slot before reusing its buffers

        s.name = files[i];
        if (!pgm::read(files[i], s.w, s.h, s.hin)) { std::cerr << "Read failed: " << files[i] << "\n"; continue; }
        const size_t bytes = (size_t)s.w * s.h;

        CUDA_CHECK(cudaEventRecord(s.t0, s.stream));
        CUDA_CHECK(cudaMemcpyAsync(s.work.a, s.hin, bytes, cudaMemcpyHostToDevice, s.stream));
        s.devResult = runChain(ops, s.work, s.w, s.h, opt.params, s.stream);
        CUDA_CHECK(cudaMemcpyAsync(s.hout, s.devResult, bytes, cudaMemcpyDeviceToHost, s.stream));
        CUDA_CHECK(cudaEventRecord(s.t1, s.stream));
        s.busy = true;
    }
    for (auto &s : slots) finish(s);
    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();

    std::cout << "Processed " << written << " images (" << pixels / 1e6 << " Mpixels)\n"
              << "Wall time:          " << wall << " s  (" << written / wall << " images/s, includes file I/O)\n"
              << "Mean GPU time/img:  " << (written ? gpuMsTotal / written : 0) << " ms (copy + kernels + copy back)\n";
    if (opt.verify)
        std::cout << "Verify vs CPU ref:  max |diff| = " << worstDiff << " gray levels -> "
                  << (worstDiff <= 1 ? "PASS" : "FAIL") << "\n";

    for (auto &s : slots) {
        cudaFreeHost(s.hin); cudaFreeHost(s.hout);
        s.work.release();
        cudaEventDestroy(s.t0); cudaEventDestroy(s.t1);
        cudaStreamDestroy(s.stream);
    }
    return (opt.verify && worstDiff > 1) ? 2 : 0;
}
