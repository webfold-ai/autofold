#!/usr/bin/env bash
# gauntlet.sh — drive the full evidence matrix. Each (backend, n) runs as its own process,
# L launches, interleaved round-robin so thermal/scheduler drift lands on every backend equally.
# Single-thread workloads are pinned to one P-core; parallel workloads run unpinned.
# Output: raw lines to $OUT; aggregate with scripts/gauntlet-report.py.
set -uo pipefail
cd "$(dirname "$0")/.."

BIN=${BIN:-../target/release/examples/gauntlet}
OUT=${OUT:-/tmp/gauntlet.raw}
PIN=${PIN:-taskset -c 2}   # one P-core thread on hybrid Intel; export PIN="" to disable

[ -x "$BIN" ] || { echo "build first: cargo build --release --example gauntlet"; exit 1; }
# APPEND=1 lets sectioned invocations accumulate into one raw file (spec written once, on create).
if [ "${APPEND:-0}" != 1 ] || [ ! -s "$OUT" ]; then : > "$OUT"; WRITE_SPEC=1; else WRITE_SPEC=0; fi

spec() {
  {
    echo "SPEC date $(date -Iseconds)"
    echo "SPEC rustc $(rustc +nightly --version 2>/dev/null || rustc --version)"
    echo "SPEC kernel $(uname -r)"
    echo "SPEC governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null)"
    echo "SPEC no_turbo $(cat /sys/devices/system/cpu/intel_pstate/no_turbo 2>/dev/null)"
    lscpu | grep -E "Model name|Core|Thread|L1d|L2|L3" | sed 's/^/SPEC /'
    grep MemTotal /proc/meminfo | sed 's/^/SPEC /'
  } >> "$OUT"
}
[ "$WRITE_SPEC" = 1 ] && spec

run_matrix() { # launches reps pin backends... -- sizes...
  local L=$1 reps=$2 pin=$3; shift 3
  local backends=() sizes=()
  local mode=b
  for a in "$@"; do
    if [ "$a" = "--" ]; then mode=s; continue; fi
    if [ "$mode" = b ]; then backends+=("$a"); else sizes+=("$a"); fi
  done
  for n in "${sizes[@]}"; do
    for l in $(seq 1 "$L"); do
      for b in "${backends[@]}"; do
        if [ -n "$pin" ]; then $pin "$BIN" "$b" "$n" "$reps" >> "$OUT"
        else "$BIN" "$b" "$n" "$reps" >> "$OUT"; fi
      done
      echo "  launch $l/$L done (n=$n)" >&2
    done
  done
}

# Sections are separately invocable (long total runtime); default runs everything sequentially.
SECTION=${1:-all}
case "$SECTION" in all|point1) echo "== point, opaque strings 1M (pinned) ==" >&2
  run_matrix 7 5 "$PIN" freq hb table hbid -- 1000000 ;; esac
case "$SECTION" in all|point4) echo "== point, opaque strings 4M (pinned) ==" >&2
  run_matrix 5 4 "$PIN" freq hb table hbid -- 4000000 ;; esac
case "$SECTION" in all|dense) echo "== point, dense u64 (pinned) ==" >&2
  run_matrix 5 5 "$PIN" coord hbdense -- 1000000 4000000 ;; esac
case "$SECTION" in all|sweep) echo "== sweep (unpinned — parallel backends need the cores) ==" >&2
  run_matrix 5 5 "" getall geteach hbloop hbrayon -- 1000000 4000000 ;; esac
case "$SECTION" in all|reduce) echo "== reduce (unpinned) ==" >&2
  run_matrix 5 5 "" encircle hbiter hbrayonred -- 1000000 4000000 ;; esac
case "$SECTION" in all|dedup) echo "== dedup, 4×n stream (pinned) ==" >&2
  run_matrix 5 3 "$PIN" dedupfreq dedupbloom dedupset dedupsetfold -- 1000000 ;; esac

echo "raw results: $OUT" >&2
