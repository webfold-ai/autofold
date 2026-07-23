#!/usr/bin/env bash
# Named Blackwell (sm_120) SASS of the q4 chart-fold inner loop — the identical arithmetic our
# SPIR-V q4 kernel compiles to, disassembled the documented way (nvcc → cuobjdump). NVIDIA's
# Vulkan pipeline cache stores its kernels as zstd(NVDANVVM/NVuc), whose per-opcode encoding is
# undocumented; this discloses the same instruction sequence through the CUDA toolchain.
# Requires /opt/cuda (nvcc, cuobjdump). Prints the load/shift/mask/convert/fma inner loop.
set -euo pipefail
cu=$(mktemp --suffix=.cu); trap 'rm -f "$cu" "${cu%.cu}.cubin"' EXIT
cat > "$cu" <<'CU'
#include <cstdint>
extern "C" __global__ void q4row(const uint32_t* __restrict Wq, const float* __restrict x,
    const float* __restrict d, const float* __restrict m, const float* __restrict xs,
    float* __restrict y, int M, int K) {
  int r = blockIdx.x*blockDim.x + threadIdx.x; if (r >= M) return;
  int wordcol = r>>3, shamt = (r&7)*4; float acc = 0.f;
  for (int b=0;b<(K>>5);++b){ float dv=d[b*M+r],mv=m[b*M+r],xsv=xs[b],accq=0.f;
    for(int j=0;j<32;++j){int kk=b*32+j; uint32_t w=Wq[kk*(M>>3)+wordcol];
      accq += (float)((w>>shamt)&15u) * x[kk];}
    acc += dv*accq + mv*xsv; }
  y[r]=acc;
}
CU
nvcc -arch=sm_120 -cubin -o "${cu%.cu}.cubin" "$cu"
echo "=== q4 chart-fold inner loop, sm_120 SASS (the per-element ops) ==="
cuobjdump -sass "${cu%.cu}.cubin" | grep -E "LDG|SHF|LOP3|I2F|FFMA|IMAD" | head -40
