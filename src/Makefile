CC      = gcc
CFLAGS  = -O3 -std=c11 -Wall -Wextra -Wno-unused-parameter -Iinclude
LDFLAGS = -lm

CORE_SRCS = \
	memory/ama10_cuda.c \
	memory/ama10_opencl.c \
	memory/ama10_vmm.c \
	kernels/ama10_kernels.c \
	kernels/ama10_gpu_kernels.c \
	runtime/ama10_runtime.c \
	runtime/ama10_bdh.c \
	runtime/ama10_laahe.c \
	model/ama10_model.c \
	model/ama10_laahe_gpu.c \
	model/ama10_multimodal.c

all: build/libama10.dll build/ama10_engine.exe

build/libama10.dll: $(CORE_SRCS)
	$(CC) $(CFLAGS) -shared $(CORE_SRCS) -o $@ $(LDFLAGS)

build/ama10_engine.exe: $(CORE_SRCS) train/ama10_main.c
	$(CC) $(CFLAGS) $(CORE_SRCS) train/ama10_main.c -o $@ $(LDFLAGS)

clean:
	rm -f build/libama10.dll build/ama10_engine.exe
