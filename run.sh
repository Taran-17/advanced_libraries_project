#!/usr/bin/env bash
# Build, then run three pipelines over the whole face dataset and keep the logs.
set -e
make clean all
mkdir -p output

IN=data/faces
{
  ./bin/gpu_batch --input $IN --output output/edges    --ops blur,sobel    --threshold 40 --verify --log output/edges_log.csv
  echo
  ./bin/gpu_batch --input $IN --output output/enhanced --ops equalize,sharpen              --verify --log output/enhanced_log.csv
  echo
  ./bin/gpu_batch --input $IN --output output/smooth   --ops blur --sigma 2.0              --verify --log output/smooth_log.csv
} | tee output/run_summary.log
