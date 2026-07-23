//! Codec — serialization as the `x = B/U` collapse (lifted from cerealize).
//!
//! The lift of bincode/bitcode/compactly/rkyv/prost/abomonation (via `sang adapt`) collapsed the
//! whole field to ONE operation — `code(predict(ctx), value)` — under three knobs:
//!   * **predictor** (the floor / Being arm `B`): none → structural → adaptive. The size lever.
//!   * **layout**: packed / columnar / zero-copy. The access-speed lever.
//!   * **coder** (the Null arm `U`): none / bit-pack / **entropy**. The size lever, with the floor.
//!
//! No competitor holds all three. The size kings (compactly) have no zero-copy layout; the speed
//! kings (rkyv/abomonation) have no predictor and no entropy coder. `.seed`'s own audit
//! (`theory/SEED_SPEC.md` §5.1) names the missing rung: *the entropy coder*. This module is that
//! rung, zero-dep — a range coder (the Null-arm entropy code) fed by the proven `quadSeq`/`triadGen`
//! floor (`proof/Substrate/Seed.lean`: `quadSeq_regenerates`, a quadratic stream → residual 0).
//!
//! Zero runtime dependencies. The competitors are dev-only — benchmarked against, never built on.

// The SIZE face (the `cm` coder + the floor) is unsafe-free. The SPEED face (`web`) confines the
// one cut to the metal — viewing bytes as a value at a coordinate (Axiom XI, the syscall-class cut)
// — to documented `unsafe` blocks in `web.rs`; everything else denies unchecked unsafe.
#![deny(unsafe_op_in_unsafe_fn)]

/// `#[derive(Collapse)]` — the columnar zero-copy bridge (feature `derive`). Generates
/// `T::collapse_encode(&[T]) -> Seed` + a zero-copy `TView` from a flat struct, so the column-gather
/// is generated, not hand-written. Build-time proc-macro; the runtime stays zero-dep.
#[cfg(feature = "derive")]
pub use hashtrinity_derive::Collapse;

// ════════════════════════════════════════════════════════════════════════════
// THE NULL-ARM CODER — the context-mixing entropy coder, LIFTED from SangClone (see `cm.rs`).
// `.seed`'s audit (SEED_SPEC §5.1) named the entropy coder the missing rung; refound-s built it
// (`SangClone.compressOk`): α = the bit, order-k KN backoff + SSE/APM + a 2-symbol Null-cell rANS,
// measured r5 ≈ 1.93 b/B on Lean source, past gzip -9. We lift that proven codec rather than
// reinvent it — the order-0 range coder this replaces was the reinvention.
// ════════════════════════════════════════════════════════════════════════════

#[cfg(feature = "compress")]
pub mod cm;
#[cfg(feature = "compress")]
pub mod lz;
#[cfg(feature = "compress")]
pub mod readout;
#[cfg(feature = "compress")]
pub mod gen;

pub(crate) mod bits;
pub mod huf;
pub mod tans;
#[cfg(feature = "codec")]
pub mod syntax;
#[cfg(feature = "codec")]
pub mod proto;
#[cfg(feature = "codec")]
pub mod msgpack;

/// THE SPEED FACE — the `Web` coordinate primitive over the seed layout (storage = execution).
/// Access is an `O(1)` coordinate read (`Web.getNode`) into the decoded structure; the decode cost
/// is paid up front, not per access. Substrate-invariant by `preduceAt_schedule_free`.
#[cfg(feature = "codec")]
pub mod web;
pub use syntax::{
    cerealize_http, cerealize_term, decerealize_http, decerealize_term, lint_http_surface,
    lint_surface, lint_term, parse_surface, render_surface, translate, validate_surface, AsTerm,
    HttpCall, LintLevel, Surface, SyntaxError, SyntaxLint, SyntaxTerm,
};

/// The default context order — r5 is the upstream sweet spot (past gzip -9).
pub const DEFAULT_ORDER: usize = 5;

/// Chunk size for the parallel split: ≥ this per chunk keeps the cross-chunk ratio loss small (each
/// chunk restarts the adaptive model, so bigger chunks lose less context). Below it, one chunk.
const PAR_CHUNK: usize = 1 << 20;

/// Peak-memory ceiling for the parallel split. The coder holds ~256× the chunk size resident (the
/// O(n) rANS scalar buffers dominate), so `MEM_BUDGET / (256·PAR_CHUNK)` chunks run at once and the
/// rest wait — DRAM stays bounded no matter how big the file is (a 100 MB file no longer wants 20 GB).
const MEM_BUDGET: usize = 3usize << 30;

/// **Compress `bytes`.** The public entry routes through the [`Bias::Balanced`] face-selector
/// ([`compress_shaped`]): it MEASURES cm/lz/hybrid on a calibration sample and sends the whole stream
/// to the right face for the data's shape — dense on text, fast on the repetitive. For a fixed face
/// use [`compress_shaped`] with an explicit [`Bias`], or [`compress_at`] for the raw parallel cm.
/// Self-delimiting; inverse is [`decompress`].
#[must_use]
pub fn compress(bytes: &[u8]) -> Vec<u8> {
    compress_shaped(Bias::Balanced, bytes)
}

/// Inverse of [`compress`] — reads the face tag and dispatches (see [`decompress_shaped`]).
#[must_use]
pub fn decompress(bytes: &[u8]) -> Vec<u8> {
    decompress_shaped(bytes)
}

/// Entropy-code `bytes` at order `k`, **split across the crate's schedule-free worker pool**
/// ([`crate::par::Pool`], `Web.preduceAt_schedule_free`): the buffer divides into ≤ `cores` chunks of
/// ≥ [`PAR_CHUNK`], each coded on its own core — near-linear CPU speedup at a small cross-chunk ratio
/// cost (nil below `PAR_CHUNK`). Framed `[nchunks][complen…][chunk bytes…]`.
#[must_use]
pub fn compress_at(k: usize, bytes: &[u8]) -> Vec<u8> {
    use crate::par::{Pool, SendPtr};
    let pool = Pool::global();
    let nch = (bytes.len() / PAR_CHUNK).clamp(1, pool.width().max(1));
    let chunk = bytes.len().div_ceil(nch);
    let mut parts: Vec<Vec<u8>> = (0..nch).map(|_| Vec::new()).collect();
    if nch <= 1 {
        parts[0] = cm::compress(k, bytes);
    } else {
        // process the chunks in WAVES of `wave` so peak DRAM stays under MEM_BUDGET regardless of file
        // size (all chunks resident at once is the ~256×len blowup).
        let wave = (MEM_BUDGET / (256 * chunk.max(1))).clamp(1, nch);
        let pptr = SendPtr(parts.as_mut_ptr());
        let mut base = 0;
        while base < nch {
            let this = wave.min(nch - base);
            pool.dispatch(this, |t| {
                let i = base + t;
                let lo = i * chunk;
                if lo < bytes.len() {
                    let hi = (lo + chunk).min(bytes.len());
                    // SAFETY: task t writes only parts[base+t]; distinct t ⇒ disjoint.
                    unsafe { *pptr.add(i) = cm::compress(k, &bytes[lo..hi]) };
                }
            });
            base += this;
        }
    }
    let mut out = Vec::new();
    write_uvarint(&mut out, nch as u64);
    for p in &parts {
        write_uvarint(&mut out, p.len() as u64);
    }
    for p in &parts {
        out.extend_from_slice(p);
    }
    out
}

/// Inverse of [`compress_at`] — unframes the chunks and decodes them across the pool. This is the
/// FRAMED decoder for a raw parallel-cm stream (no face tag); the public [`decompress`] adds the tag.
#[must_use]
pub fn decompress_framed(bytes: &[u8]) -> Vec<u8> {
    use crate::par::{Pool, SendPtr};
    let mut pos = 0usize;
    let nch = read_uvarint(bytes, &mut pos) as usize;
    if nch == 0 {
        return Vec::new();
    }
    let mut offs: Vec<(usize, usize)> = Vec::with_capacity(nch);
    let lens: Vec<usize> = (0..nch).map(|_| read_uvarint(bytes, &mut pos) as usize).collect();
    let mut o = pos;
    for &l in &lens {
        offs.push((o, o + l));
        o += l;
    }
    let mut parts: Vec<Vec<u8>> = (0..nch).map(|_| Vec::new()).collect();
    if nch <= 1 {
        parts[0] = cm::decompress(&bytes[offs[0].0..offs[0].1]);
    } else {
        let pool = Pool::global();
        // wave-cap by the largest chunk so decode DRAM stays bounded too (the tables are per-chunk).
        let maxc = lens.iter().copied().max().unwrap_or(1).max(1);
        let wave = (MEM_BUDGET / (256 * maxc)).clamp(1, nch);
        let pptr = SendPtr(parts.as_mut_ptr());
        let mut base = 0;
        while base < nch {
            let this = wave.min(nch - base);
            pool.dispatch(this, |t| {
                let (a, b) = offs[base + t];
                // SAFETY: task t writes only parts[base+t]; distinct t ⇒ disjoint.
                unsafe { *pptr.add(base + t) = cm::decompress(&bytes[a..b]) };
            });
            base += this;
        }
    }
    let mut out = Vec::new();
    for p in &parts {
        out.extend_from_slice(p);
    }
    out
}

// ════════════════════════════════════════════════════════════════════════════
// THE FACE-SELECTOR — route the whole stream to the right face by MEASURED shape.
//
// Three faces on a speed/density ladder:
//   * cm     — the density crown at SMALL scale, slowest (context-mixer; every byte modelled).
//   * hybrid — near-cm density at LZ speed on repetitive data (LZ tokens + cm literals).
//   * lz      — loosest, fastest, but GLOBAL-window (its match-finder spans the whole file).
// We MEASURE the three on a calibration sample (their real coded sizes) and route by that, never
// guess by heuristic. The speed/density preference is a named `Bias` (a level, like zstd's), not a
// buried constant.
//
// KNOWN BLIND SPOT (measured, honest). The sample can misrank two SCALE-DEPENDENT effects it cannot
// see: (1) `compress_at` chunks cm at PAR_CHUNK and RESTARTS the model per chunk, so on large data
// with long-range redundancy cm loses cross-chunk context — measured 2.82× density loss on 8 MB C4
// (10.32× single-chunk → 3.66× chunked); a <PAR_CHUNK sample is one chunk and shows none of it.
// (2) lz's global window finds MORE matches at full scale than in any window. So the sample is biased
// FOR chunked-cm and AGAINST lz on large redundant streams. Dispersing the sample (head/mid/tail)
// narrows (2) but not (1). The real fix is the parallel hybrid (global-lz dedup → chunked-cm on the
// residual), which folds the long-range redundancy BEFORE the chunk restarts, so they stop mattering
// — not yet built. Until then the selector is sound for homogeneous streams and small files.
// ════════════════════════════════════════════════════════════════════════════

/// The speed/density preference — the one honest knob a lossless codec must expose (the rungs of the
/// ladder are measured; which rung you want is yours to say). `Balanced` is the default.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Bias {
    /// Smallest output, whatever the cost — always the context-mixer crown.
    Dense,
    /// Take the faster face only when it stays within [`BALANCE_TOL`] of the densest — the knee.
    #[default]
    Balanced,
    /// Fastest face that still compresses — the pure suffix-web tokens.
    Fast,
}

/// The face tags written as byte 0 of a shaped stream (decode dispatches on it).
const FACE_CM: u8 = 0;
const FACE_LZ: u8 = 1;
const FACE_HYBRID: u8 = 2;

/// Calibration budget — read the shape from this many bytes, drawn as dispersed windows. Set ABOVE
/// [`PAR_CHUNK`] so the cm rung in the sample is itself CHUNKED (its restart penalty shows) and lz
/// sees enough span to find cross-chunk matches — the two scale effects the router must rank right.
const CALIB: usize = 4 << 20;

/// `Balanced`'s definition: take a faster face when the EXTRA bytes it costs (over the densest face)
/// are within this fraction of the RAW input — how much of the original you will trade for speed.
/// Measured against raw, not against the winner: on 1000×-crushed data a "4% larger than best" gap is
/// 0.004% of the file (take the fast face); on prose the same faster face costs 14% of the file (keep
/// the crown). 0.5% — the one named knob; the rungs it chooses between are all MEASURED.
const BALANCE_TOL: f64 = 0.005;

/// Build the calibration sample — up to [`CALIB`] bytes drawn as three dispersed windows
/// (head / middle / tail) so cross-region redundancy is visible to lz's global match-finder, not
/// just the head's local statistics. A file at or below `CALIB` is used whole (borrowed, no copy).
fn calib_sample(bytes: &[u8]) -> std::borrow::Cow<'_, [u8]> {
    use std::borrow::Cow;
    if bytes.len() <= CALIB {
        return Cow::Borrowed(bytes);
    }
    let w = CALIB / 3;
    let mid = bytes.len() / 2 - w / 2;
    let tail = bytes.len() - w;
    let mut s = Vec::with_capacity(w * 3);
    s.extend_from_slice(&bytes[..w]);
    s.extend_from_slice(&bytes[mid..mid + w]);
    s.extend_from_slice(&bytes[tail..]);
    Cow::Owned(s)
}

/// The coded bodies of `sample` under each face, in tag order `[cm, lz, hybrid]` — the measured
/// rungs. When the sample IS the whole input (a file ≤ `CALIB`), these bodies are the FINAL ones, so
/// the caller keeps the winner and never recompresses.
fn face_bodies(sample: &[u8]) -> [Vec<u8>; 3] {
    [
        compress_at(DEFAULT_ORDER, sample),
        lz::compress(sample),
        lz::compress_hybrid(sample),
    ]
}

/// Pick the face for `bias` given the measured `[cm, lz, hybrid]` sample sizes. `Dense` = the
/// smallest; `Fast` = lz if it compresses at all; `Balanced` = the fastest face (lz > hybrid > cm by
/// speed) whose size is within `BALANCE_TOL` of the smallest.
fn select_face(bias: Bias, sizes: [usize; 3], raw: usize) -> u8 {
    let best = sizes.iter().copied().min().unwrap();
    // the extra bytes a face costs over the densest, allowed as a fraction of raw (Balanced) or 0
    // (Dense — exact tie only). lz first, then hybrid: prefer the faster face when it qualifies.
    let ceil = match bias {
        Bias::Dense => best,
        Bias::Balanced => best + (raw as f64 * BALANCE_TOL) as usize,
        Bias::Fast => return FACE_LZ,
    };
    if sizes[FACE_LZ as usize] <= ceil {
        FACE_LZ
    } else if sizes[FACE_HYBRID as usize] <= ceil {
        FACE_HYBRID
    } else {
        FACE_CM
    }
}

/// **The face-selector.** Measure the three faces on a calibration sample, route the WHOLE stream to
/// the one `bias` wants, tag it. `[face byte][face-coded body]`. Lossless; decode reads the tag.
#[must_use]
pub fn compress_shaped(bias: Bias, bytes: &[u8]) -> Vec<u8> {
    // Fast skips the weigh-in — the seq-fast encoder under the same FACE_LZ tag (one seq format,
    // one decoder for every effort; the finder is the dial, `FinderRecall`).
    if bias == Bias::Fast {
        let mut out = vec![FACE_LZ];
        out.extend_from_slice(&lz::compress_seq_fast(bytes));
        return out;
    }
    let sample = calib_sample(bytes);
    let bodies = face_bodies(&sample);
    let sizes = [bodies[0].len(), bodies[1].len(), bodies[2].len()];
    let face = select_face(bias, sizes, sample.len());
    let mut out = vec![face];
    // If the sample IS the whole input (file ≤ CALIB), the winning body is already computed — keep it,
    // don't recompress. Otherwise the sample was a proxy; code the whole stream with the chosen face.
    if bytes.len() <= CALIB {
        out.extend_from_slice(&bodies[face as usize]);
    } else {
        match face {
            FACE_LZ => out.extend_from_slice(&lz::compress(bytes)),
            FACE_HYBRID => out.extend_from_slice(&lz::compress_hybrid(bytes)),
            _ => out.extend_from_slice(&compress_at(DEFAULT_ORDER, bytes)),
        }
    }
    out
}

/// Inverse of [`compress_shaped`] — read the face tag, dispatch to that face's decoder.
#[must_use]
pub fn decompress_shaped(bytes: &[u8]) -> Vec<u8> {
    let Some((&face, body)) = bytes.split_first() else {
        return Vec::new();
    };
    match face {
        FACE_LZ => lz::decompress(body),
        FACE_HYBRID => lz::decompress_hybrid(body),
        _ => decompress_framed(body),
    }
}

// ════════════════════════════════════════════════════════════════════════════
// THE FLOOR — the Being arm. `quadSeq`/`triadGen` (proven `quadSeq_regenerates`): predict each
// value as the order-2 extrapolation of the last three; store only the residual. On a
// linear/quadratic stream (ids, counters, slow drift) the residual is 0 — "from almost nothing".
// ════════════════════════════════════════════════════════════════════════════

/// The prediction of `v[i]` from the already-known prefix, at floor `order` ∈ {0,1,2}. The floor
/// is the only freedom; it is **selected** per column (below), never assumed (`SangClone.induce`'s
/// dual-finder `best := min` — the NB select, `δS=0`). Same on encode and decode.
///   * order 0 — none (store the value; right for noise, where a predictor amplifies it),
///   * order 1 — delta (right for monotone / slowly-drifting streams),
///   * order 2 — `quadSeq` quadratic extrapolation (right for counters / accelerating streams).
#[inline]
fn predict_at(order: u8, v: &[i64], i: usize) -> i64 {
    match order {
        0 => 0,
        1 => {
            if i >= 1 {
                v[i - 1]
            } else {
                0
            }
        }
        _ => match i {
            0 => 0,
            1 => v[0],
            2 => v[1].wrapping_mul(2).wrapping_sub(v[0]),
            _ => v[i - 1]
                .wrapping_mul(3)
                .wrapping_sub(v[i - 2].wrapping_mul(3))
                .wrapping_add(v[i - 3]),
        },
    }
}

/// The floor orders the select tries.
const FLOORS: [u8; 3] = [0, 1, 2];

/// Residual byte-stream under one floor: `quadSeq`/delta/none → zigzag → varint.
fn residual_bytes_at(order: u8, vals: &[i64]) -> Vec<u8> {
    let mut rb = Vec::with_capacity(vals.len() * 2);
    for i in 0..vals.len() {
        let r = vals[i].wrapping_sub(predict_at(order, vals, i));
        write_uvarint(&mut rb, zigzag(r));
    }
    rb
}

/// LEB128 length of a value — the proxy cost (bytes the residual would take), no coding.
fn uvarint_len(mut v: u64) -> usize {
    let mut n = 1;
    while v >= 128 {
        v >>= 7;
        n += 1;
    }
    n
}

/// **FIND the closed form, don't iterate.** A column is an exact degree-≤2 recurrence (constant /
/// arithmetic / quadratic — counters, ids, indices, timestamps) iff every value from index 3 on is
/// the order-2 extrapolation of the prior three (`quadSeq_regenerates`). One cheap pass, early-out.
fn exact_deg2(vals: &[i64]) -> bool {
    (3..vals.len()).all(|i| vals[i] == predict_at(2, vals, i))
}

/// **FIND the floor without iterating the CM coder.** Pick the order whose residual stream is
/// smallest (fewest varint bytes) in one O(n) proxy pass — not 3 full context-mixing encodes.
fn best_floor_by_proxy(vals: &[i64]) -> u8 {
    let mut best_order = 0u8;
    let mut best_cost = usize::MAX;
    for &d in &FLOORS {
        let cost: usize = (0..vals.len())
            .map(|i| uvarint_len(zigzag(vals[i].wrapping_sub(predict_at(d, vals, i)))))
            .sum();
        if cost < best_cost {
            best_cost = cost;
            best_order = d;
        }
    }
    best_order
}

const EXACT_TAG: u8 = 0xFF; // distinct from the floor orders 0/1/2

// ════════════════════════════════════════════════════════════════════════════
// THE BIT-PACK CODER — the Null arm's *speed* face (the design's middle knob, `none/bit-pack/
// entropy`). Floor (delta/quadSeq — the Being arm) removes the structure; FFOR (frame-of-reference +
// fixed-width bit-pack) stores the residual at its minimal bit width. This is FastLanes/pcodec's exact
// shape — no entropy model, so it runs at memory speed, and on a genuinely random column it lands at
// the bit-width floor (≈ the entropy of a uniform range). The entropy coder (`encode_i64`) still wins
// *ratio* where a model helps; this wins *speed* where the residual is already near-uniform.
// ════════════════════════════════════════════════════════════════════════════

const BITPACK_TAG: u8 = 0xFE;

/// Floor-then-FFOR: select the floor (`best_floor_by_proxy`), take the zigzag residual, subtract its
/// min (frame of reference), and pack each at `width = bits(max−min)`. Header: tag, order, len, min,
/// width. A constant/exact-recurrence column → `width = 0` → header only. No entropy model → fast.
#[must_use]
pub fn bitpack_i64(vals: &[i64]) -> Vec<u8> {
    // Exact degree-≤2 recurrence (ids/counters/timestamps): the floor removes *everything*, so store
    // the ≤3 seeds + length — the same O(1) seed form `encode_i64` uses, at recurrence-check speed.
    // (Single-block FFOR can't reach this: the first 1-3 boundary residuals are outliers that would
    // set the block width; patched/block FFOR is the general fix, this is the exact shortcut.)
    if exact_deg2(vals) {
        let mut out = vec![EXACT_TAG];
        write_uvarint(&mut out, vals.len() as u64);
        for &v in vals.iter().take(3) {
            write_uvarint(&mut out, zigzag(v));
        }
        return out;
    }
    // Select the floor by the FFOR *width* it produces — the bits bit-pack actually pays — not the
    // varint proxy (which ties floors that FFOR ranks very differently: a constant residual under one
    // floor with a single outlier under another cost the same in varints but wildly different in
    // width). This is the δS=0 select on the coder's own cost.
    let width_under = |order: u8| -> (u64, u64) {
        let (mut mn, mut mx) = (u64::MAX, 0u64);
        for i in 0..vals.len() {
            let r = zigzag(vals[i].wrapping_sub(predict_at(order, vals, i)));
            mn = mn.min(r);
            mx = mx.max(r);
        }
        if vals.is_empty() {
            (0, 0)
        } else {
            (mn, mx)
        }
    };
    let order = *FLOORS
        .iter()
        .min_by_key(|&&o| {
            let (mn, mx) = width_under(o);
            if mx == mn { 0u32 } else { 64 - (mx - mn).leading_zeros() }
        })
        .unwrap();
    let res: Vec<u64> = (0..vals.len())
        .map(|i| zigzag(vals[i].wrapping_sub(predict_at(order, vals, i))))
        .collect();
    let min = res.iter().copied().min().unwrap_or(0);
    let max = res.iter().copied().max().unwrap_or(0);
    let width = if max == min { 0 } else { (64 - (max - min).leading_zeros()) as usize };

    let mut out = vec![BITPACK_TAG, order];
    write_uvarint(&mut out, vals.len() as u64);
    write_uvarint(&mut out, min);
    out.push(width as u8);
    if width > 0 {
        let mut acc: u128 = 0;
        let mut nbits: u32 = 0;
        for &r in &res {
            acc |= ((r - min) as u128) << nbits;
            nbits += width as u32;
            while nbits >= 8 {
                out.push((acc & 0xff) as u8);
                acc >>= 8;
                nbits -= 8;
            }
        }
        if nbits > 0 {
            out.push((acc & 0xff) as u8);
        }
    }
    out
}

/// Inverse of [`bitpack_i64`].
#[must_use]
pub fn bitunpack_i64(bytes: &[u8]) -> Vec<i64> {
    let Some((&tag, rest)) = bytes.split_first() else {
        return Vec::new();
    };
    if tag == EXACT_TAG {
        // The exact-recurrence shortcut — same seed reconstruction as `decode_i64`.
        let mut pos = 0usize;
        let len = read_uvarint(rest, &mut pos) as usize;
        let mut vals: Vec<i64> = Vec::with_capacity(len);
        for _ in 0..len.min(3) {
            vals.push(unzigzag(read_uvarint(rest, &mut pos)));
        }
        while vals.len() < len {
            let i = vals.len();
            vals.push(predict_at(2, &vals, i));
        }
        return vals;
    }
    debug_assert_eq!(tag, BITPACK_TAG);
    let Some((&order, rest)) = rest.split_first() else {
        return Vec::new();
    };
    let mut pos = 0usize;
    let len = read_uvarint(rest, &mut pos) as usize;
    let min = read_uvarint(rest, &mut pos);
    let width = rest[pos] as usize;
    pos += 1;
    let packed = &rest[pos..];

    let mut vals: Vec<i64> = Vec::with_capacity(len);
    if width == 0 {
        for i in 0..len {
            let r = unzigzag(min);
            vals.push(r.wrapping_add(predict_at(order, &vals, i)));
        }
        return vals;
    }
    let mask: u128 = (1u128 << width) - 1;
    let mut acc: u128 = 0;
    let mut nbits: u32 = 0;
    let mut bi = 0usize;
    for i in 0..len {
        while nbits < width as u32 {
            let byte = if bi < packed.len() { packed[bi] } else { 0 };
            acc |= (byte as u128) << nbits;
            nbits += 8;
            bi += 1;
        }
        let v = (acc & mask) as u64;
        acc >>= width;
        nbits -= width as u32;
        let r = unzigzag(v + min);
        vals.push(r.wrapping_add(predict_at(order, &vals, i)));
    }
    vals
}

/// Encode an integer column — **find, don't iterate**. If the column is an exact degree-≤2
/// recurrence, store the closed form: its ≤3 seeds + the length, **O(1) output regardless of N**
/// (a million sequential ids → ~4 bytes, the `quadSeq` collapse, no per-element coding). Otherwise
/// FIND the best floor in one O(n) proxy pass and code its residual ONCE. 1-byte tag.
#[must_use]
pub fn encode_i64(vals: &[i64]) -> Vec<u8> {
    if exact_deg2(vals) {
        let mut out = vec![EXACT_TAG];
        write_uvarint(&mut out, vals.len() as u64);
        for &v in vals.iter().take(3) {
            write_uvarint(&mut out, zigzag(v));
        }
        return out;
    }
    let order = best_floor_by_proxy(vals);
    let mut out = vec![order];
    out.extend_from_slice(&cm::compress(
        DEFAULT_ORDER,
        &residual_bytes_at(order, vals),
    ));
    out
}

/// Inverse of [`encode_i64`]. `EXACT_TAG` → regenerate from the seeds by the order-2 recurrence
/// (exact for degree ≤2); else reconstruct the residual under the tagged floor.
#[must_use]
pub fn decode_i64(bytes: &[u8]) -> Vec<i64> {
    let Some((&tag, rest)) = bytes.split_first() else {
        return Vec::new();
    };
    if tag == EXACT_TAG {
        let mut pos = 0usize;
        let len = read_uvarint(rest, &mut pos) as usize;
        let mut vals: Vec<i64> = Vec::with_capacity(len);
        for _ in 0..len.min(3) {
            vals.push(unzigzag(read_uvarint(rest, &mut pos)));
        }
        while vals.len() < len {
            let i = vals.len();
            vals.push(predict_at(2, &vals, i)); // the order-2 recurrence regenerates degree ≤2
        }
        return vals;
    }
    let order = tag;
    let residual_bytes = cm::decompress(rest);
    let mut vals: Vec<i64> = Vec::new();
    let mut pos = 0usize;
    while pos < residual_bytes.len() {
        let r = unzigzag(read_uvarint(&residual_bytes, &mut pos));
        let i = vals.len();
        vals.push(r.wrapping_add(predict_at(order, &vals, i)));
    }
    vals
}

/// **O(1) random access — find, don't iterate the decode.** For an exact-recurrence column, read
/// element `i` by evaluating the degree-≤2 closed form (Newton forward difference) at coordinate
/// `i` directly — no regeneration, no decompression, O(1). Returns `None` if the column was stored
/// floored (then access needs the residual stream; use [`decode_i64`]).
#[must_use]
pub fn get_at(bytes: &[u8], i: usize) -> Option<i64> {
    let (&tag, rest) = bytes.split_first()?;
    if tag != EXACT_TAG {
        return None;
    }
    let mut pos = 0usize;
    let len = read_uvarint(rest, &mut pos) as usize;
    if i >= len {
        return None;
    }
    let k = len.min(3);
    let mut seed = [0i64; 3];
    for s in seed.iter_mut().take(k) {
        *s = unzigzag(read_uvarint(rest, &mut pos));
    }
    // v(i) = v0 + Δ¹·i + Δ²·C(i,2): the degree-≤2 closed form, exact (mod 2⁶⁴), O(1).
    let d1 = if k >= 2 {
        seed[1].wrapping_sub(seed[0])
    } else {
        0
    };
    let d2 = if k >= 3 {
        seed[2]
            .wrapping_sub(seed[1].wrapping_mul(2))
            .wrapping_add(seed[0])
    } else {
        0
    };
    let tri = if i >= 1 {
        (((i as u128) * (i as u128 - 1)) / 2) as i64
    } else {
        0
    };
    Some(
        seed[0]
            .wrapping_add(d1.wrapping_mul(i as i64))
            .wrapping_add(d2.wrapping_mul(tri)),
    )
}

// ── varint + zigzag (the LEB128 word↔byte of Seed.lean: serWord/deWord) ──────

pub(crate) fn write_uvarint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            break;
        }
        out.push(b | 0x80);
    }
}

pub(crate) fn read_uvarint(bytes: &[u8], pos: &mut usize) -> u64 {
    let mut shift = 0u32;
    let mut acc = 0u64;
    loop {
        let b = bytes[*pos];
        *pos += 1;
        acc |= ((b & 0x7f) as u64) << shift;
        if b & 0x80 == 0 {
            break;
        }
        shift += 7;
    }
    acc
}

#[inline]
fn zigzag(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

#[inline]
fn unzigzag(v: u64) -> i64 {
    ((v >> 1) as i64) ^ -((v & 1) as i64)
}

// ════════════════════════════════════════════════════════════════════════════
// THE UNIVERSAL ENCODING — Polymorphic.Term, the one form everything lifts to.
// Faithful port of proof/Substrate/Ski/TermCore.lean (the 3-constructor Term) and
// UniverseSyntaxSerialisation.lean (serialise/deserialise, round-trip proven). This is the
// answer to "fields out of a type": you don't traverse the type, you LIFT any value to one
// Term over a leaf-α and code that (Axiom XX — the lift can't branch on what a symbol means).
//
// Serialise splits a Term into the proven shape `[atom B U, ext, ext, …]`: the token TAGS are
// the structure (the Being skeleton), the α-VALUES are the leaves (the Null content). The
// floor+coder above run on the leaf stream; the skeleton entropy-codes to ~nothing when flat.
// ════════════════════════════════════════════════════════════════════════════

/// The polymorphic bulk Term — three constructors (`TermCore.lean`). The *spec* form; the
/// operational form at scale is the flat token list (`lift_to_tokens`), since a deep nested
/// `Term` is a left-spine the proofs themselves treat as "a non-empty list of tokens".
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Term<A> {
    /// `K B U` — the initial constant cell (the head atom).
    K(A, A),
    /// `S_routeF prev outer` — extend left.
    SRouteF(Box<Term<A>>, A),
    /// `S_routeG outer prev` — extend right.
    SRouteG(A, Box<Term<A>>),
}

/// The structural unit of universe-syntax serialisation (`Token`, `UniverseSyntaxSerialisation`).
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Token<A> {
    Atom(A, A),
    ExtendF(A),
    ExtendG(A),
}

/// `universalLiftCons` — the canonical lift of an α-stream of length ≥ 2: `K(s0,s1)` extended
/// outward by `S_routeF` for each later element. Format-agnostic (`universalLift_map`).
#[must_use]
pub fn universal_lift<A: Clone>(stream: &[A]) -> Option<Term<A>> {
    if stream.len() < 2 {
        return None; // no K-atom can be formed (matches `universalLift` on lists of length < 2)
    }
    let mut t = Term::K(stream[0].clone(), stream[1].clone());
    for x in &stream[2..] {
        t = Term::SRouteF(Box::new(t), x.clone());
    }
    Some(t)
}

/// `serialise : Term α → List (Token α)`. Iterative (the spine is collected outermost→innermost,
/// then reversed) so it matches the recursive Lean `serialise prev ++ [ext outer]`.
#[must_use]
pub fn serialise<A: Clone>(t: &Term<A>) -> Vec<Token<A>> {
    let mut exts: Vec<Token<A>> = Vec::new();
    let mut cur = t;
    let head = loop {
        match cur {
            Term::K(b, u) => break Token::Atom(b.clone(), u.clone()),
            Term::SRouteF(prev, outer) => {
                exts.push(Token::ExtendF(outer.clone()));
                cur = prev;
            }
            Term::SRouteG(outer, prev) => {
                exts.push(Token::ExtendG(outer.clone()));
                cur = prev;
            }
        }
    };
    exts.reverse(); // collected root→K (outer-first); serialise order is innermost-first
    let mut out = Vec::with_capacity(exts.len() + 1);
    out.push(head);
    out.extend(exts);
    out
}

/// `deserialise : List (Token α) → Option (Term α)`. `None` for empty or non-atom-headed lists.
#[must_use]
pub fn deserialise<A: Clone>(tokens: &[Token<A>]) -> Option<Term<A>> {
    let (b, u) = match tokens.first()? {
        Token::Atom(b, u) => (b.clone(), u.clone()),
        _ => return None,
    };
    let mut t = Term::K(b, u);
    for tk in &tokens[1..] {
        match tk {
            Token::Atom(_, _) => return None, // atoms are invalid mid-list
            Token::ExtendF(o) => t = Term::SRouteF(Box::new(t), o.clone()),
            Token::ExtendG(o) => t = Term::SRouteG(o.clone(), t.into()),
        }
    }
    Some(t)
}

/// The flat operational lift — `serialise ∘ universalLift` built directly, no deep nesting
/// (proven equal by `serialise_universalLiftCons`): `[Atom(s0,s1), ExtendF(s2), …]`.
#[must_use]
pub fn lift_to_tokens<A: Clone>(stream: &[A]) -> Option<Vec<Token<A>>> {
    if stream.len() < 2 {
        return None;
    }
    let mut out = Vec::with_capacity(stream.len() - 1);
    out.push(Token::Atom(stream[0].clone(), stream[1].clone()));
    for x in &stream[2..] {
        out.push(Token::ExtendF(x.clone()));
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn term_roundtrip_matches_lean() {
        // deserialise (serialise t) = some t, on each constructor shape (deserialise_serialise).
        let terms: Vec<Term<i32>> = vec![
            Term::K(1, 2),
            Term::SRouteF(Box::new(Term::K(1, 2)), 3),
            Term::SRouteG(9, Box::new(Term::SRouteF(Box::new(Term::K(1, 2)), 3))),
        ];
        for t in &terms {
            // every serialised term begins with an atom (serialise_head_is_atom)
            assert!(matches!(serialise(t).first(), Some(Token::Atom(_, _))));
            assert_eq!(deserialise(&serialise(t)).as_ref(), Some(t));
        }
    }

    #[test]
    fn universal_lift_and_flat_tokens_agree() {
        // the flat lift equals serialise(universalLift(..)) (serialise_universalLiftCons),
        // and lifts of length < 2 are None (universalLift_singleton/_nil).
        assert_eq!(universal_lift::<i32>(&[]), None);
        assert_eq!(universal_lift(&[7]), None);
        let s = [10, 20, 30, 40, 50];
        let viaterm = serialise(&universal_lift(&s).unwrap());
        assert_eq!(viaterm, lift_to_tokens(&s).unwrap());
        // round-trip the stream through the universe-syntax
        let toks = lift_to_tokens(&s).unwrap();
        let t = deserialise(&toks).unwrap();
        assert_eq!(t, universal_lift(&s).unwrap());
    }

    #[test]
    fn byte_roundtrip() {
        for case in [
            vec![],
            vec![0u8; 1000],
            b"the quick brown fox jumps over the lazy dog".to_vec(),
            (0..=255u8).cycle().take(5000).collect(),
        ] {
            assert_eq!(decompress(&compress(&case)), case);
        }
    }

    #[test]
    fn shaped_roundtrip_every_bias_every_shape() {
        // the face-selector must be lossless for every bias on every shape, and the tag must route.
        let prose = b"the meek shall inherit. ".repeat(2000);
        let repeat = vec![0u8; 40_000];
        let mixed = {
            let mut v = prose.clone();
            v.extend(b"AABBCCDD".repeat(3000));
            v
        };
        let cases: Vec<&[u8]> = vec![b"", b"x", &prose, &repeat, &mixed];
        for bias in [Bias::Dense, Bias::Balanced, Bias::Fast] {
            for c in &cases {
                let enc = compress_shaped(bias, c);
                assert_eq!(&decompress_shaped(&enc), c, "shaped round-trip {bias:?} len {}", c.len());
            }
        }
        // Fast must actually route to the lz face on repetitive data; Dense must never exceed cm.
        assert_eq!(compress_shaped(Bias::Fast, &repeat)[0], FACE_LZ);
        let dense = compress_shaped(Bias::Dense, &prose);
        assert!(dense.len() <= 1 + compress_at(DEFAULT_ORDER, &prose).len());
    }

    #[test]
    fn i64_roundtrip() {
        let cases: Vec<Vec<i64>> = vec![
            vec![],
            vec![42],
            (0..1000).collect(),                // perfectly linear → residual 0
            (0..1000).map(|n| n * n).collect(), // quadratic → residual 0 after warmup
            vec![-5, 3, -100, 1 << 40, -(1 << 50), 0, 7], // arbitrary
        ];
        for c in cases {
            assert_eq!(
                decode_i64(&encode_i64(&c)),
                c,
                "column roundtrip failed: {c:?}"
            );
        }
    }

    #[test]
    fn floor_collapses_structured_columns() {
        // sequential ids (delta 1) and a quadratic both collapse far below raw 8 bytes/value.
        let ids: Vec<i64> = (1000..2000).collect();
        let enc = encode_i64(&ids);
        let raw = ids.len() * 8;
        assert!(
            enc.len() * 20 < raw,
            "floor should crush a linear column: {} vs raw {}",
            enc.len(),
            raw
        );
    }

    #[test]
    fn exact_recurrence_is_o1_storage_and_random_access() {
        // an exact recurrence column → O(1) output (seed only) AND O(1) random access by coordinate.
        let arith: Vec<i64> = (0..50_000).map(|i| 1000 + 7 * i).collect();
        let quad: Vec<i64> = (0..50_000).map(|i| 3 * i * i - 5 * i + 11).collect();
        for c in [&arith, &quad] {
            let enc = encode_i64(c);
            assert!(
                enc.len() <= 12,
                "exact column must store O(1): {} bytes",
                enc.len()
            );
            assert_eq!(decode_i64(&enc), *c); // whole-column round-trip
            for &i in &[0usize, 1, 2, 3, 17, 9999, c.len() - 1] {
                assert_eq!(get_at(&enc, i), Some(c[i]), "O(1) random access at {i}");
            }
            assert_eq!(get_at(&enc, c.len()), None); // out of range
        }
        // a noisy column stores floored → random access not O(1) (None; caller uses decode_i64).
        let noisy = vec![5i64, 100, -3, 42, 7, 999, -250, 8];
        let enc = encode_i64(&noisy);
        assert_eq!(decode_i64(&enc), noisy);
        assert_eq!(get_at(&enc, 0), None);
    }
}
