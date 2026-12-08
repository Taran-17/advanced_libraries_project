# Builds bin/gpu_batch with nvcc. No NPP / FreeImage dependency.
CUDA_PATH ?= /usr/local/cuda
NVCC      := $(CUDA_PATH)/bin/nvcc
SM        ?= 70 75 80
GENCODE   := $(foreach s,$(SM),-gencode arch=compute_$(s),code=sm_$(s))
NVFLAGS   := -O2 -std=c++17 $(GENCODE)

SRC := src/main.cu src/kernels.cu
HDR := $(wildcard src/*.h) $(wildcard src/*.cuh)
BIN := bin/gpu_batch

all: $(BIN)

$(BIN): $(SRC) $(HDR)
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) $(SRC) -o $@

clean:
	rm -rf bin/gpu_batch

.PHONY: all clean
