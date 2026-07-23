#!/usr/bin/env bash
# Named Blackwell (sm_120) SASS of the integer-dot chart fold — the identical arithmetic our
# SPIR-V `OpSUDot` kernel (gemv_q8dp4a_module) compiles to, disassembled the documented way
# (nvcc → cuobjdump). This is the CROSS-CHECK, not the target: the code we ship is vendor-neutral
# SPIR-V; this only confirms which instruction the silicon runs, and the energy story behind it.
# The float q4 loop (q4_sass.sh) is LDG·SHF·LOP3·I2F·FFMA per element; the integer form below
# should show one IDP4A per 4 codes (the DP4A hardware op) and NO I2F/FFMA in the inner loop.
# Requires /opt/cuda (nvcc, cuobjdump).
set -euo pipefail
cu=$(mktemp --suffix=.cu); trap 'rm -f "$cu" "${cu%.cu}.cubin"' EXIT
cat > "$cu" <<'CU'
#include <cstdint>
#include <sm_61_intrinsics.h>
// k-packed q8: W4[c*M+r] = 4 uint8 codes at k=4c..4c+3; xq[c] = 4 int8 activations; d'=d*sx.
extern "C" __global__ void q8dp4a(const uint32_t* __restrict W4, const uint32_t* __restrict xq,
    const float* __restrict d, const float* __restrict m, const float* __restrict xs,
    float* __restrict y, int M, int K) {
  int r = blockIdx.x*blockDim.x + threadIdx.x; if (r >= M) return;
  float acc = 0.f;
  for (int b=0;b<(K>>5);++b){ float dv=d[b*M+r],mv=m[b*M+r],xsv=xs[b]; int accq=0;
    for(int cj=0;cj<8;++cj){int c=b*8+cj;
      // signed activation · unsigned code → IDP4A (mixed signedness), Σ of 4 products, i32.
      // Inline PTX = the exact OpSUDot lowering (dp4a.s32.u32); the CUDA intrinsic has no
      // mixed-signedness overload, but the SASS mnemonic is the same hardware dot either way.
      int nx; unsigned w = W4[c*M+r];
      asm("dp4a.s32.u32 %0, %1, %2, %3;" : "=r"(nx) : "r"(xq[c]), "r"(w), "r"(accq));
      accq = nx;}
    acc += dv*(float)accq + mv*xsv; }
  y[r]=acc;
}
CU
nvcc -arch=sm_120 -cubin -o "${cu%.cu}.cubin" "$cu"
echo "=== q8 integer-dot inner loop, sm_120 SASS (the per-chunk ops) ==="
cuobjdump -sass "${cu%.cu}.cubin" | grep -E "LDG|IDP4A|DP4A|IMAD|I2F|FFMA|IADD" | head -40
echo "=== count: IDP4A vs the float tax (I2F/FFMA) in the whole kernel ==="
cuobjdump -sass "${cu%.cu}.cubin" | grep -cE "IDP4A|DP4A" | sed 's/^/  IDP4A: /'
cuobjdump -sass "${cu%.cu}.cubin" | grep -cE "I2F|FFMA" | sed 's/^/  I2F+FFMA: /'
