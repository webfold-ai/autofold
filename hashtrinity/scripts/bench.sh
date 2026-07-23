#!/usr/bin/env bash
# The ratio×throughput frontier: our faces vs the incumbents on ONE file, sorted by encode
# speed, with a Pareto verdict ('<' = no codec on the board is both denser AND faster-enc).
#
# FAIRNESS (the 2026-07-10 correction): lz4/zstd are measured with their own IN-MEMORY bench
# mode (`-b`, no process/pipe/file overhead — the same conditions our in-process faces get).
# The old subprocess-pipe timing penalized them 1.3-3x and overstated our position; those
# numbers are retracted. brotli/xz ship no bench mode and stay subprocess-timed, marked '~'
# (at their <10 MB/s encode the pipe overhead is noise; their dec is '~'-accurate only).
# lz4/zstd verify losslessness internally in -b mode; brotli/xz rows are cmp-verified here.
#
# Usage: bench.sh <file> [<file> ...]
set -u
cd "$(dirname "$0")/.."
cargo build --release --features codec --example bench_faces 2>&1 | tail -1 >/dev/null
BIN=../target/release/examples/bench_faces
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

# parse `zstd -b`/`lz4 -b` output: take the LAST "(x?R), E MB/s, D MB/s" tuple
parse_b() { tr '\r' '\n' | grep -oE '\(x?[0-9.]+\), *[0-9.]+ MB/s, *[0-9.]+ MB/s' | tail -1 \
  | sed -E 's/\(x?([0-9.]+)\), *([0-9.]+) MB\/s, *([0-9.]+) MB\/s/\1 \2 \3/'; }

for F in "$@"; do
  N=$(wc -c < "$F")
  printf '\n================ %s (%d B) ================\n' "$(basename "$F")" "$N"
  ROWS="$TMP/rows"; : > "$ROWS"

  # zstd levels spanning both tiers; lz4 fast+dense — in-memory bench mode
  for l in 1 3 6 9 19; do
    read -r r e d <<< "$(zstd -b$l -i2 "$F" 2>/dev/null | parse_b)" || true
    [ -n "${r:-}" ] && echo "zstd-$l $r $e $d yes 0" >> "$ROWS"
  done
  for l in 1 9; do
    read -r r e d <<< "$(lz4 -b$l "$F" 2>/dev/null | parse_b)" || true
    [ -n "${r:-}" ] && echo "lz4-$l $r $e $d yes 0" >> "$ROWS"
  done

  # brotli/xz: subprocess+pipe (no bench mode) — marked '~'
  for spec in "brotli-11|brotli -q 11 -c|brotli -d -c" "xz-9|xz -9 -c|xz -d -c"; do
    IFS='|' read -r name cc dc <<< "$spec"
    command -v "${cc%% *}" >/dev/null 2>&1 || continue
    t0=$(date +%s.%N); eval "$cc" < "$F" > "$TMP/z" 2>/dev/null; t1=$(date +%s.%N)
    be=$(echo "$t1 - $t0" | bc -l)
    sz=$(wc -c < "$TMP/z")
    t0=$(date +%s.%N); eval "$dc" < "$TMP/z" > "$TMP/back" 2>/dev/null; t1=$(date +%s.%N)
    dd=$(echo "$t1 - $t0" | bc -l)
    ok=$(cmp -s "$F" "$TMP/back" && echo yes || echo NO)
    awk -v n="~$name" -v s="$sz" -v N="$N" -v e="$be" -v d="$dd" -v ok="$ok" \
      'BEGIN{printf "%s %.4f %.1f %.1f %s 0\n", n, N/s, N/1e6/e, N/1e6/d, ok}' >> "$ROWS"
  done

  # ours (in-process, best-of-N enc AND dec)
  "$BIN" "$F" | while read -r _ name ratio enc dec ok; do
    oks=$([ "$ok" = "true" ] && echo yes || echo NO)
    echo "$name $ratio $enc $dec $oks 1" >> "$ROWS"
  done

  # table sorted by enc speed; Pareto marker '<' on the FULL design space (ratio, enc, dec):
  # dominated = some codec is at-least-as-good on all three and better on one. '*' = ours,
  # '~' = pipe-timed row (enc honest at its speed class; dec approximate).
  sort -k3 -rn "$ROWS" | awk '
    { name[NR]=$1; r[NR]=$2; e[NR]=$3; d[NR]=$4; ok[NR]=$5; ours[NR]=$6 }
    END{
      printf "  %-11s %8s %9s %9s  %-8s %s\n","codec","ratio","enc MB/s","dec MB/s","lossless","frontier"
      for(i=1;i<=NR;i++){
        dom=0
        for(j=1;j<=NR;j++) if(j!=i && r[j]>=r[i] && e[j]>=e[i] && d[j]>=d[i] \
          && !(r[j]==r[i] && e[j]==e[i] && d[j]==d[i])) dom=1
        tag=(ours[i]=="1")?"*":" "
        front=(dom==0)?"<":""
        printf "  %s%-10s %7.3fx %9.1f %9.1f  %-8s %s\n",tag,name[i],r[i],e[i],d[i],ok[i],front
      }
    }'
done
