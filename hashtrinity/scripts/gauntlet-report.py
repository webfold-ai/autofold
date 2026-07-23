#!/usr/bin/env python3
"""Aggregate gauntlet raw lines into the BENCHMARK.md tables.

Per (backend, workload, n): cold = mean of rep-0 across launches; hot = mean +/- sd of reps >= 1
across all launches; min = the least-contended observation. Ratios are hot-mean vs the workload's
hashbrown baseline. CPU/wall reported for parallel workloads; peak-RSS deltas and dedup verification
echoed as measured.
"""
import sys
import statistics as st
from collections import defaultdict

raw = open(sys.argv[1] if len(sys.argv) > 1 else "/tmp/gauntlet.raw").read().splitlines()

R = defaultdict(list)   # (backend, workload, n) -> [(rep, ns)]
C = defaultdict(list)   # (backend, workload, n) -> [(cpu_ms, wall_ms)]
M = defaultdict(list)   # (backend, n) -> [(before_kb, after_kb, analytic)]
D = defaultdict(set)    # (backend, n) -> {distinct}
spec = []

for ln in raw:
    f = ln.split()
    if not f:
        continue
    if f[0] == "SPEC":
        spec.append(ln[5:])
    elif f[0] == "R":
        R[(f[1], f[2], int(f[3]))].append((int(f[4]), float(f[5])))
    elif f[0] == "C":
        C[(f[1], f[2], int(f[3]))].append((int(f[5]), int(f[6])))
    elif f[0] == "M":
        M[(f[1], int(f[2]))].append((int(f[3]), int(f[4]), int(f[5])))
    elif f[0] == "D":
        D[(f[1], int(f[2]))].add(int(f[3]))

print("## machine")
for s in spec[:12]:
    print("   ", s)

BASE = {"hit": "hb", "miss": "hb", "build": "hb", "sweep": "hbloop",
        "reduce": "hbiter", "dedup": "dedupset"}
DENSE_BASE = {"coord": "hbdense"}
BASELINES = {"hb", "hbdense", "hbloop", "hbiter", "dedupset"}

def agg(key):
    obs = R[key]
    cold = [v for r, v in obs if r == 0]
    hot = [v for r, v in obs if r >= 1]
    if not hot:
        hot = cold
    return (st.mean(cold), st.mean(hot),
            st.stdev(hot) if len(hot) > 1 else 0.0, min(hot), len(obs))

for wl in ["build", "hit", "miss", "sweep", "reduce", "dedup"]:
    keys = sorted(k for k in R if k[1] == wl)
    if not keys:
        continue
    print(f"\n## {wl}")
    print(f"{'backend':>12} {'n':>9} {'cold':>9} {'hot mean±sd':>16} {'min':>9} "
          f"{'vs base':>8} {'obs':>4}")
    for k in keys:
        b, _, n = k
        cold, mean, sd, mn, cnt = agg(k)
        base_b = DENSE_BASE.get(b, BASE[wl])
        bk = (base_b, wl, n)
        ratio = ""
        if b not in BASELINES and bk in R and b != base_b:
            _, bmean, _, _, _ = agg(bk)
            ratio = f"{(mean / bmean - 1) * 100:+.0f}%"
        print(f"{b:>12} {n:>9} {cold:>8.2f}n {mean:>9.2f}±{sd:<5.2f} {mn:>8.2f}n "
              f"{ratio:>8} {cnt:>4}")

if C:
    print("\n## cpu vs wall (parallel accounting; ms per rep, mean)")
    for k in sorted(C):
        cpus = [c for c, _ in C[k]]
        walls = [w for _, w in C[k]]
        util = st.mean(cpus) / max(st.mean(walls), 0.1)
        print(f"{k[0]:>12} n={k[2]:<9} cpu {st.mean(cpus):7.1f}  wall {st.mean(walls):7.1f}"
              f"  util {util:4.1f}x")

print("\n## memory (peak-RSS delta build..end, kB; analytic = slot math)")
for k in sorted(M):
    deltas = [a - b for b, a, _ in M[k]]
    analytic = M[k][0][2]
    print(f"{k[0]:>12} n={k[1]:<9} rss_delta {st.mean(deltas):9.0f} kB"
          f"   analytic {analytic / 1024:9.0f} kB")

if D:
    print("\n## dedup verification (distinct found — must equal n)")
    for k in sorted(D):
        print(f"{k[0]:>12} n={k[1]:<9} distinct {sorted(D[k])}")
