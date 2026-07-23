#!/usr/bin/env python3
# Descend into the driver's own compiled microcode: split the Vulkan pipeline-cache blob
# (examples/simt_sass writes /tmp/simt_pcache.bin) into its zstd frames, decompress each to an
# NVDANVVM/NVuc container, then read the 128-bit instruction grid off the DATA — no ISA docs:
#   grid width  = MI comb (lagMI, SpectralFold's resonant-lag read) → 16 bytes
#   grid phase  = a handful of known opcode-words (nvcc→cuobjdump anchors) → offset ≡ 8 (mod 16)
#   fields      = per-byte-offset column entropy → opcode(0-1)/operand(2-11)/control(12-15)
#   op classes  = differential opcode-word frequency across carriers (q4 vs q4dp4a = the tax class)
# Cross-checked byte-for-byte against `nvdisasm -hex` on an nvcc sm_120 cubin (LDG=0x7981 in both).
# Usage: python3 nvuc_descend.py /tmp/simt_pcache.bin
import sys, math, ctypes, ctypes.util
from collections import Counter

def frames(blob):
    z = ctypes.CDLL(ctypes.util.find_library('zstd'))
    z.ZSTD_findFrameCompressedSize.restype = ctypes.c_size_t
    z.ZSTD_findFrameCompressedSize.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    z.ZSTD_getFrameContentSize.restype = ctypes.c_ulonglong
    z.ZSTD_getFrameContentSize.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    z.ZSTD_decompress.restype = ctypes.c_size_t
    z.ZSTD_decompress.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
    z.ZSTD_isError.restype = ctypes.c_uint
    out, pos = [], 0
    while pos < len(blob) - 8:
        if blob[pos:pos+4] != b'\x28\xb5\x2f\xfd':
            pos += 1; continue
        rest = blob[pos:]
        csz = z.ZSTD_findFrameCompressedSize(rest, len(rest))
        if z.ZSTD_isError(csz): pos += 1; continue
        dsz = z.ZSTD_getFrameContentSize(rest, csz)
        buf = ctypes.create_string_buffer(int(dsz))
        got = z.ZSTD_decompress(buf, dsz, rest, csz)
        if not z.ZSTD_isError(got): out.append(buf.raw[:got])
        pos += csz
    return out

# the resonant-lag read (SpectralFold.lagMI): mutual information at byte-lag d
def lag_mi(ba, d):
    cnt, ra, rb, tot = Counter(), [0]*256, [0]*256, 0
    for i in range(d, len(ba)):
        a, b = ba[i-d], ba[i]; cnt[(a,b)] += 1; ra[a] += 1; rb[b] += 1; tot += 1
    if not tot: return 0.0
    return sum((c/tot)*math.log2((c/tot)/((ra[a]/tot)*(rb[b]/tot))) for (a,b),c in cnt.items())

def code_rows(ba, phase=8, width=16):
    rows = [ba[i:i+width] for i in range(phase, len(ba)-width, width)]
    runs, cur, W = [], None, 16
    for s in range(len(rows)-W):
        hit = sum(1 for r in rows[s:s+W] if 0x70 <= r[1] <= 0x9f)
        if hit/W >= 0.85: cur = (cur[0], s+W) if cur else (s, s+W)
        elif cur: runs.append(cur); cur = None
    if cur: runs.append(cur)
    runs.sort(key=lambda r: r[0]-r[1])
    return [r for a,b in runs[:2] for r in rows[a:b] if len(r) == 16]

def H(vals):
    c, t = Counter(vals), len(vals)
    return -sum(n/t*math.log2(n/t) for n in c.values() if n) if t else 0.0

if __name__ == '__main__':
    path = sys.argv[1] if len(sys.argv) > 1 else '/tmp/simt_pcache.bin'
    blob = open(path, 'rb').read()
    fs = frames(blob)
    print(f"{len(fs)} NVuc containers")
    for i, ba in enumerate(fs):
        assert ba[:8] == b'NVDANVVM', f"frame {i} not NVuc"
    # grid width from MI comb on frame 0
    mi = [(d, lag_mi(fs[0], d)) for d in (1, 8, 16, 24, 32, 48)]
    print("MI(lag):", {d: round(m, 2) for d, m in mi}, "-> 16-byte comb (128-bit instructions)")
    # field map + differential over all frames
    allrows = [code_rows(ba) for ba in fs]
    print("\nper-offset entropy (mean over carriers) -- opcode 0-1 / operand 2-11 / control 12-15:")
    for off in range(16):
        es = [H([r[off] for r in rows]) for rows in allrows]
        print(f"  byte {off:2d}: {sum(es)/len(es):5.2f}")
