ARCH = sm_60

HOST_COMP = mpicc

NVCC = nvcc

SOURCE = poisson_mpi_cuda_opt.cu

TARGET = poisson_mpi_cuda_opt

NVFLAGS = -O2 -std=c++11

.PHONY: all clean
all: $(TARGET)

$(TARGET): $(SOURCE)
	$(NVCC) -arch=$(ARCH) -ccbin=$(HOST_COMP) $(NVFLAGS) -o $@ $< -lm -lstdc++
clean:
	rm -f $(TARGET)
