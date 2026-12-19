ARCH = sm_60
HOST_COMP = mpicc
NVCC = nvcc
TARGET = poisson_mpi_cuda
SOURCE = poisson_mpi_cuda.cu
NVFLAGS = -O2 -std=c++11

.PHONY: all clean
all: $(TARGET)

$(TARGET): $(SOURCE)
	$(NVCC) -arch=$(ARCH) -ccbin=$(HOST_COMP) $(NVFLAGS) -o $@ $< -lm -lstdc++

clean:
	rm -f $(TARGET)
