// cuBLAS batch-1 GEMV baseline — the incumbent our q4 gemv is measured against. Same regime as
// decode: y[M] = W[M×K] · x[K], one column, weights in f16 (the standard inference precision;
// cuBLAS has no q4 path — that 4× weight-traffic cut is exactly our lever). Column-major W
// (W[k*M+r]) so cuBLAS op=N matches simt's layout. Protocol mirrors examples/simt_gemv.rs: boost
// warmup, L2-defeat by rotating C weight copies (footprint > 2× the 64 MB L2), best-of-N median.
//
//   nvcc -O3 -arch=sm_120 bench/cublas_gemm.cu -lcublas -o /tmp/cublas_gemm && /tmp/cublas_gemm
//
// Prints one line per shape: µs/iter (best, median) and effective GB/s over f16 weight traffic.
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <vector>

static void ck(cudaError_t e, const char* w) {
  if (e != cudaSuccess) { fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); exit(1); }
}
static void ckb(cublasStatus_t s, const char* w) {
  if (s != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "%s: cublas %d\n", w, (int)s); exit(1); }
}

// One shape: M rows, K contraction. Returns nothing — prints the row.
static void bench(cublasHandle_t h, int M, int K) {
  const int ITERS = 32;
  size_t wbytes = (size_t)M * K * sizeof(__half);
  // L2 defeat: rotate C copies so the working set overflows the 64 MB L2 at least twice.
  int copies = std::max<size_t>(1, std::min<size_t>(8, (size_t)160'000'000 / wbytes));

  std::vector<__half*> W(copies);
  for (int c = 0; c < copies; c++) {
    ck(cudaMalloc(&W[c], wbytes), "malloc W");
    // fill with a cheap deterministic pattern (host f16 memset would be slow; a kernel-free
    // approach: memset to a nonzero half bit pattern — value irrelevant to timing)
    ck(cudaMemset(W[c], 0x3c, wbytes), "memset W"); // 0x3c3c ≈ 1.06 in f16, harmless
  }
  __half *x, *y;
  ck(cudaMalloc(&x, (size_t)K * sizeof(__half)), "malloc x");
  ck(cudaMalloc(&y, (size_t)M * sizeof(__half)), "malloc y");
  ck(cudaMemset(x, 0x3c, (size_t)K * sizeof(__half)), "memset x");

  const float alpha = 1.0f, beta = 0.0f;
  // C(M×1) = W(M×K, col-major lda=M) · x(K×1). f16 in, f32 accumulate (CUBLAS_COMPUTE_32F).
  auto gemv = [&](int c) {
    ckb(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, M, 1, K, &alpha,
                     W[c], CUDA_R_16F, M, x, CUDA_R_16F, K, &beta,
                     y, CUDA_R_16F, M, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
        "cublasGemmEx");
  };

  // warm to boost (~500 ms)
  cudaEvent_t t0, t1; ck(cudaEventCreate(&t0), "ev"); ck(cudaEventCreate(&t1), "ev");
  for (int i = 0; i < 2000; i++) gemv(i % copies);
  ck(cudaDeviceSynchronize(), "warm");

  std::vector<double> times;
  for (int rep = 0; rep < 7; rep++) {
    ck(cudaEventRecord(t0), "rec");
    for (int i = 0; i < ITERS; i++) gemv(i % copies);
    ck(cudaEventRecord(t1), "rec");
    ck(cudaEventSynchronize(t1), "sync");
    float ms = 0; ck(cudaEventElapsedTime(&ms, t0, t1), "elapsed");
    times.push_back((double)ms * 1000.0 / ITERS); // µs/iter
  }
  std::sort(times.begin(), times.end());
  double best = times.front(), med = times[times.size() / 2];
  double bytes = (double)M * K * 2 + (double)K * 2 + (double)M * 2; // f16 W + x + y
  double gbs = bytes / (best * 1e-6) / 1e9;
  printf("cublas %6dx%-6d f16: %7.1f µs best (%.1f med)  %7.1f GB/s  (C=%d)\n",
         M, K, best, med, gbs, copies);

  for (auto* w : W) cudaFree(w);
  cudaFree(x); cudaFree(y);
  cudaEventDestroy(t0); cudaEventDestroy(t1);
}

int main() {
  int dev; ck(cudaGetDevice(&dev), "getdev");
  cudaDeviceProp p; ck(cudaGetDeviceProperties(&p, dev), "props");
  printf("== cublas gemv baseline · %s ==\n", p.name);
  cublasHandle_t h; ckb(cublasCreate(&h), "create");
  // The shapes simt_gemv benches (8192², 4096×14336) so ours (q4dp4a) and this (f16) are
  // directly comparable µs-for-µs, plus qwen2.5-0.5b decode projections.
  int shapes[][2] = {
      {8192, 8192},  // simt_gemv shape A
      {4096, 14336}, // simt_gemv shape B (llama-7b ffn)
      {9728, 896},   // qwen0.5b gate+up (2·4864)
      {896, 4864},   // qwen0.5b down
      {151936, 896}, // qwen0.5b lm_head
  };
  for (auto& s : shapes) bench(h, s[0], s[1]);
  cublasDestroy(h);
  return 0;
}
