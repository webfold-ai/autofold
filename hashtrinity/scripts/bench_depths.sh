#!/usr/bin/env bash
# Depth benchmark: ours (dense + knot) vs llama.cpp, vLLM, and SGLang at matched KV depths,
# single-stream decode. tok/s from GPU timestamps (DEC_TSGPU, median of DEC_REPEATS×chunks),
# llama from llama-bench -d, vLLM/SGLang from their offline engines (scripts/bench/*_depths.py,
# prefill-differenced pure decode). Energy: ours = NVML counter (simt_profile whole-step pass);
# llama = power.draw sampled at 10 Hz over a single-depth tg run (approximate, labeled). Every
# number lands in $OUT with the commit hash. The engine arms auto-SKIP if their venvs are absent.
set -u
cd "$(dirname "$0")/.."
DEPTHS="${DEPTHS:-2048 8192 16384 32768 65536}"
MODEL="${MODEL:-$HOME/models/qwen2.5-0.5b}"
GGUF="${GGUF:-$HOME/models/gguf/qwen05b-Q4_K_M.gguf}"
LB="$HOME/Workspace/llama.cpp/build-cuda/bin/llama-bench"
OUT="${OUT:-bench_depths.$(git rev-parse --short HEAD).log}"
BIN=../target/release/examples/simt_decode

# Optional incumbent engines (single-stream tg): point these at venvs that have vllm / sglang.
# The qwen2.5-0.5b RoPE window is 32768, so vLLM/sglang honestly cap there — DEPTHS_ENG stays
# in-window while ours/llama extrapolate freely to 65536 (labeled).
VLLM_PY="${VLLM_PY:-$HOME/Workspace/bench-engines/.venv/bin/python}"
SGLANG_PY="${SGLANG_PY:-$HOME/Workspace/bench-engines/.venv-sglang/bin/python}"
DEPTHS_ENG="${DEPTHS_ENG:-2048 8192 16384 32000}"

cargo build --release --features gpu --example simt_decode --example simt_profile 2>&1 | tail -1
{
echo "== bench_depths @ $(git rev-parse --short HEAD) · $(date -Iseconds) =="
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

for d in $DEPTHS; do
  tmax=$((d + 256))
  echo "--- depth $d (tmax $tmax) ---"
  echo "[ours dense]"
  DEC_TSGPU=1 DEC_UNROLL=32 DEC_WARM=$d DEC_REPEATS=5 \
    "$BIN" "$MODEL" --carrier q4 --gate 0 --gen 128 --tmax $tmax 2>/dev/null | grep -E "TSGPU|µs/token|overhead"
  echo "[ours knot blk=64, derived cut]"
  DEC_KNOT=64 DEC_TSGPU=1 DEC_UNROLL=32 DEC_WARM=$d DEC_REPEATS=5 \
    "$BIN" "$MODEL" --carrier q4 --gate 0 --gen 128 --tmax $tmax 2>/dev/null | grep -E "TSGPU|µs/token|overhead|KNOT|kept"
done

echo "--- llama-bench (tg128 at depths, r=5, defaults incl. fa=auto) ---"
"$LB" -m "$GGUF" -p 0 -n 128 -r 5 -d "$(echo $DEPTHS | tr ' ' ',')" 2>/dev/null

echo "--- llama energy (power.draw @10Hz during single-depth tg) ---"
for d in $DEPTHS; do
  nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits -lms 100 > /tmp/pw.$$ &
  PWPID=$!
  "$LB" -m "$GGUF" -p 0 -n 128 -r 3 -d "$d" -o csv 2>/dev/null | tail -1 > /tmp/lb.$$
  kill $PWPID 2>/dev/null; wait $PWPID 2>/dev/null
  avgw=$(awk '{s+=$1; n++} END {if(n)printf "%.0f", s/n}' /tmp/pw.$$)
  echo "depth $d: avg ${avgw} W · $(cat /tmp/lb.$$)"
done
rm -f /tmp/pw.$$ /tmp/lb.$$

if [ -x "$VLLM_PY" ]; then
  echo "--- vLLM f16 (single-stream decode, in-window depths) ---"
  "$VLLM_PY" scripts/bench/vllm_depths.py --model "$MODEL" --depths "$DEPTHS_ENG" --gen 128 2>/dev/null | grep -E '^depth|== vllm'
else
  echo "--- vLLM: SKIP (no $VLLM_PY) ---"
fi
if [ -x "$SGLANG_PY" ]; then
  echo "--- SGLang f16 (single-stream decode, in-window depths) ---"
  "$SGLANG_PY" scripts/bench/sglang_depths.py --model "$MODEL" --depths "$DEPTHS_ENG" --gen 128 2>/dev/null | grep -E '^depth|== sglang'
else
  echo "--- SGLang: SKIP (no $SGLANG_PY) ---"
fi
} | tee "$OUT"
echo "written: $OUT"
