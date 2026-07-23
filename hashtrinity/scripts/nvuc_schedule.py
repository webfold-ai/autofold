#!/usr/bin/env python3
# The scheduler as a separable control plane — testing SpinorFold.one_half_decides on real vendor
# microcode. The 128-bit SM120 instruction inlines its schedule (stall/barrier/reuse control bits,
# high-word bytes 12-15). This asks: is that field the redundant `lower` half — storable in one O(1)
# structure (a SwissTable control plane / DagExecution's in-degree DAG) and mostly regenerable from
# the dataflow — or opaque information that must be carried per instruction?
#
# Needs the decompressed NVuc containers (see nvuc_descend.py). Register byte positions verified
# against `nvdisasm -hex` on an nvcc sm_120 cubin: byte 2 = dst GPR, byte 3 = srcA, byte 8 = srcC.
#
# Results (RTX 5080, our 7 GEMV carriers, 1031 instructions), 2026-07-08:
#   Part 1  SwissTable split : 74 distinct schedule patterns, 7-bit tag, bit-exact round-trip, -71%
#   Part 2  H(sched)=4.48 -> H(sched | local window)=0.61 bits  (86% is dec(local dataflow))
#   Part 3  leave-one-kernel-out regeneration: 69% of schedules reproduced BIT-EXACT from dataflow
import sys, math, glob
from collections import Counter, defaultdict

def code_rows(path, phase=8, w=16):
    ba = open(path, 'rb').read()
    rows = [ba[i:i+w] for i in range(phase, len(ba)-w, w)]
    runs, cur, W = [], None, 16
    for s in range(len(rows)-W):
        hit = sum(1 for r in rows[s:s+W] if 0x70 <= r[1] <= 0x9f)
        if hit/W >= 0.85: cur = (cur[0], s+W) if cur else (s, s+W)
        elif cur: runs.append(cur); cur = None
    if cur: runs.append(cur)
    runs.sort(key=lambda r: r[0]-r[1])
    return [bytes(r) for a,b in runs[:2] for r in rows[a:b] if len(r) == 16]

def H(seq):
    c, t = Counter(seq), len(seq)
    return -sum(n/t*math.log2(n/t) for n in c.values() if n) if t else 0.0

def Hcond(pairs):
    by = defaultdict(list)
    for x, y in pairs: by[x].append(y)
    t = len(pairs)
    return sum(len(v)/t*H(v) for v in by.values())

sched = lambda r: (r[12], r[13], r[14], r[15])   # the control field (the schedule)
op    = lambda r: (r[0], r[1])                    # the opcode word
def dist_bucket(d):
    if d is None: return 'x'
    return str(d) if d <= 2 else ('3-4' if d <= 4 else ('5-8' if d <= 8 else '9+'))

def context(rs):
    """Local-dataflow context per instruction: (op, producer-distance, prev-op, next-op)."""
    out, last = [], {}
    for i, r in enumerate(rs):
        srcs = [b for b in (r[3], r[8]) if b not in (0xff, 0xfe)]   # GPR srcs (minus RZ/special)
        dists = [i - last[s] for s in srcs if s in last]
        pd = dist_bucket(min(dists) if dists else None)
        pv = op(rs[i-1]) if i > 0 else (0, 0)
        nx = op(rs[i+1]) if i+1 < len(rs) else (0, 0)
        out.append(((op(r), pd, pv, nx), sched(r)))
        if r[2] not in (0xff, 0xfe): last[r[2]] = i   # byte 2 = dst GPR
    return out

if __name__ == '__main__':
    files = sorted(sys.argv[1:]) or sorted(glob.glob('nvuc*.bin'))
    kernels = [code_rows(f) for f in files]
    allc = [r for k in kernels for r in k]

    table = list(dict.fromkeys(sched(r) for r in allc))
    tag = {c: i for i, c in enumerate(table)}
    ok = all(table[tag[sched(r)]] == sched(r) for r in allc)
    tb = math.ceil(math.log2(len(table)))
    print(f"PART 1  SwissTable split: {len(allc)} insns, {len(table)} distinct schedules, "
          f"{tb}-bit tag, round-trip={ok}, "
          f"{(1-(len(allc)*tb/8+len(table)*4)/(len(allc)*4))*100:.0f}% smaller")

    sc = [sched(r) for r in allc]
    win = [(ctx, s) for k in kernels for ctx, s in context(k)]
    print(f"PART 2  H(sched)={H(sc):.2f}  H(sched|op)={Hcond([(op(r),sched(r)) for r in allc]):.2f}  "
          f"H(sched|local window)={Hcond(win):.2f} bits")

    total = exact = 0
    for h in range(len(kernels)):
        train = [c for j, k in enumerate(kernels) if j != h for c in context(k)]
        tabc = defaultdict(Counter)
        for ctx, s in train: tabc[ctx][s] += 1
        dec = {ctx: cnt.most_common(1)[0][0] for ctx, cnt in tabc.items()}
        fb = Counter(s for _, s in train).most_common(1)[0][0]
        for ctx, s in context(kernels[h]):
            total += 1; exact += (dec.get(ctx, fb) == s)
    print(f"PART 3  leave-one-out regeneration from dataflow: {exact}/{total} = {exact/total*100:.0f}% "
          f"bit-exact (one_half_decides); {total-exact} opaque residual (opaque_needs_lower)")
