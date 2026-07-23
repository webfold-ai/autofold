#!/usr/bin/env bash
# Standalone GEMV bench: our q4 chart gemv vs cuBLAS f16, batch-1 (the decode regime), at the
# qwen2.5-0.5b projection shapes. cuBLAS has no q4 path — the 4× weight-traffic cut is our lever,
# so the honest baseline is cuBLAS's best inference precision (f16). Both sides: boost warmup,
# L2-defeat (rotate C weight copies), best-of-N. Every number lands in $OUT with the commit.
set -u
cd "$(dirname "$0")/.."
OUT="${OUT:-bench_gemm.$(git rev-parse --short HEAD).log}"
ARCH="${ARCH:-sm_120}"

nvcc -O3 -arch=$ARCH bench/cublas_gemm.cu -lcublas -o /tmp/cublas_gemm || exit 1
cargo build --release --features gpu --example simt_gemv 2>&1 | tail -1

{
echo "== bench_gemm @ $(git rev-parse --short HEAD) · $(date -Iseconds) =="
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
echo "--- cuBLAS f16 gemv (baseline, 2 B/weight; shapes match simt_gemv) ---"
/tmp/cublas_gemm
echo "--- ours: chart gemv (simt_gemv). q4dp4a = the crown jewel: 0.5 B/weight = the 4× lever ---"
../target/release/examples/simt_gemv 2>/dev/null | grep -E 'gemv.*GB/s'
} | tee "$OUT"
echo "written: $OUT"
