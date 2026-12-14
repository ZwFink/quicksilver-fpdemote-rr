// A kernel with device globals, to test qs_replay.py on recordings that have them,
// as the recordings of IMP do.
#include <cstdio>
#include <hip/hip_runtime.h>

constexpr int N = 1024;

// The kernel reads and writes this global, so the replay must read it back.
__device__ int g_count = 0;
// The kernel reads this global (32 bytes, more than one word).
__constant__ double g_coeffs[4] = {2.0, 0.5, 0.25, 0.125};
// No kernel uses this global. Mneme records it, because it records every
// registered global of the binary, but the replay module does not contain it
// (like python_warning_printed in IMP).
__device__ int g_unused = 7;

__global__ void globalsKernel(double *x, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    x[i] = x[i] * g_coeffs[i & 3] + 1.0;
    atomicAdd(&g_count, 1);
  }
}

int main() {
  double *x;
  if (hipMalloc(&x, N * sizeof(double)) != hipSuccess)
    return 1;
  static double h[N];
  for (int i = 0; i < N; i++)
    h[i] = 0.5 * i;
  hipMemcpy(x, h, sizeof h, hipMemcpyHostToDevice);
  globalsKernel<<<N / 128, 128>>>(x, N);
  hipMemcpy(h, x, sizeof h, hipMemcpyDeviceToHost);
  int count;
  hipMemcpyFromSymbol(&count, HIP_SYMBOL(g_count), sizeof count);
  printf("x[5] = %g, g_count = %d\n", h[5], count);
  return count == N ? 0 : 1;
}
