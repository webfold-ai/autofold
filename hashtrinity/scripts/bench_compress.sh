#!/usr/bin/env bash
# Lossless-compression bench: the hashtrinity codec (the .seed collapse's lossless face) vs the
# incumbents (gzip/zstd/xz/bzip2/lz4/brotli) on one file. Ratio + encode throughput; every number
# is on the same input, best of the tool's max setting.
set -u
F="${1:?usage: bench_compress.sh <file>}"
N=$(wc -c < "$F")
cargo build --release --features codec --example codec_bench 2>&1 | tail -1 >/dev/null
printf "input: %s (%d B)\n\n" "$F" "$N"
printf "%-16s %12s %8s %12s\n" "codec" "size(B)" "ratio" "enc(MB/s)"
run() { # name  cmd...
  local name="$1"; shift
  local t0 t1 sz
  t0=$(date +%s.%N)
  "$@" < "$F" > /tmp/bc.$$ 2>/dev/null
  t1=$(date +%s.%N)
  sz=$(wc -c < /tmp/bc.$$)
  awk -v n="$name" -v s="$sz" -v N="$N" -v dt="$(echo "$t1 - $t0" | bc -l)" \
    'BEGIN{printf "%-16s %12d %7.2fx %12.1f\n", n, s, N/s, N/1e6/dt}'
}
run "gzip -9"     gzip -9 -c
run "zstd -19"    zstd -19 -c
run "xz -9"       xz -9 -c
run "bzip2 -9"    bzip2 -9 -c
run "lz4 -9"      lz4 -9 -c
run "brotli -q11" brotli -q 11 -c
rm -f /tmp/bc.$$
echo "--- hashtrinity ---"
../target/release/examples/codec_bench "$F"
