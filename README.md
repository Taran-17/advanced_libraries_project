# cuda-batch-vision

Batch image-enhancement pipeline written with **hand-written CUDA kernels**.
It processes a whole folder of grayscale (PGM) images in one run, chaining any
combination of Gaussian blur, Sobel edge detection, histogram equalisation and
unsharp-mask sharpening, and overlaps host-device transfers with compute using
multiple CUDA streams.

Built for the *CUDA at Scale for the Enterprise* capstone (GPU image processing
on hundreds of small images). Project layout follows the course template.

## What is on the GPU

| Operation  | Kernel(s) | Technique |
|------------|-----------|-----------|
| `blur`     | `blurKernel` | 5x5 Gaussian, shared-memory tiling with halo, weights in `__constant__` memory |
| `sobel`    | `sobelKernel` | 3x3 gradients, magnitude clamp, optional binarisation (`--threshold`) |
| `equalize` | `histKernel`, `lutKernel`, `applyLutKernel` | shared-memory histogram + atomics, parallel inclusive scan for the CDF, LUT remap |
| `sharpen`  | `blurKernel`, `unsharpKernel` | unsharp mask: `orig + amount * (orig - blurred)` |

Operations are chained with `--ops a,b,c`; intermediate results ping-pong between
two device buffers and never leave the GPU.

## Pipeline design

* One `Slot` per stream: its own pinned host buffers, device scratch, events.
* Image *i* goes to stream `i % N`; while one image is computing, the next is being read from disk and uploaded.
* Device memory is allocated once (sized from a header pre-scan), not per image.
* `--verify` re-runs every chain on the CPU and reports the maximum per-pixel difference (PASS if <= 1 gray level, which allows for float rounding). The CPU path is a checker only, not the implementation.

## Dataset

`data/faces/` contains 390 grayscale face images (168x192, PGM) from six subjects
of the Extended Yale Face Database B (cropped version). Any folder of 8-bit
binary PGM files works.

## Build and run

```bash
make                       # or: make SM="75"
./run.sh                   # three pipelines over all 390 images, logs in output/

./bin/gpu_batch --input data/faces --output output/demo --ops equalize,blur,sobel --streams 8 --verify
```

Options: `--input`, `--output`, `--ops`, `--sigma`, `--amount`, `--threshold`,
`--streams`, `--limit`, `--log`, `--verify`.

## Proof of execution

`run.sh` writes `output/run_summary.log` (device, image count, wall time,
images/s, mean GPU ms, verification result) and per-image CSV logs. For picture
evidence:

```bash
pip install pillow
python3 scripts/make_contact_sheet.py data/faces output/edges blur-sobel output/edges_montage.png
python3 scripts/make_contact_sheet.py data/faces output/enhanced equalize-sharpen output/enhanced_montage.png
```

Commit the `output/` folder back to the repository before leaving the lab.

## Layout

```
bin/       built executable (gitignored)
data/      sample dataset
lib/       (empty - no external libraries)
output/    results, logs, montages
scripts/   montage helper
src/       main.cu, kernels.cu/.cuh, pgm.h, cpu_ref.h, cuda_check.h
INSTALL  Makefile  run.sh  README.md
```
