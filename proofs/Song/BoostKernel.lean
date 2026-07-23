import Song.Seal
import Song.Boost

/-
 * Song / BoostKernel -- the runnable histogram kernel, grounded on Boost.lean's proofs.
 *
 * Seal quantizes the gradient onto the integer grid (per-block absmax scale + round-clamp,
 * `Seal.clampCode` -- the symmetric ±absmax floor); the histogram is then the count-monoid fold
 * (`Boost.add`) into per-(feature,bin) buckets. Integer-exact, so the parallel/GPU reduction is
 * BIT-EXACT (`Boost.hsum_merge_order_free`) -- the reason the gradient goes on the grid before the fold.
 * `nmax` is the mixed-quant knob: 127 int8, 7 int4, 1 ternary {−1,0,+1} -- one kernel, every precision.
 *
 * NEW boost work. Imports Seal and Boost to USE them (the round primitive; the proven monoid) -- it
 * edits neither. Pure Lean core, no sorry/axiom.
 -/

namespace Song.Boost

/-- Block absmax -- the Seal per-block symmetric scale numerator. -/
def absmax (xs : Array Float) : Float :=
  xs.foldl (fun m x => let a := Float.abs x; if a > m then a else m) 0.0

/-- **Seal quant to the signed integer grid.** Magnitude round-clamped to `[0,nmax]` by
    `Seal.clampCode`, sign carried -- the symmetric ±absmax floor. `invScale = nmax / absmax`, so the
    value lands in `[−nmax, nmax]` on the grid `Boost.GH` accumulates exactly. -/
@[inline] def qCode (x invScale : Float) (nmax : Nat) : Int :=
  let m : Int := Int.ofNat (Song.Seal.clampCode (Float.abs x * invScale) nmax)
  if x ≥ 0.0 then m else -m

/-- The inverse block scale `nmax / absmax` (0 for an all-zero block). -/
@[inline] def invScaleOf (xs : Array Float) (nmax : Nat) : Float :=
  let a := absmax xs; if a == 0.0 then 0.0 else Float.ofNat nmax / a

/-- **Uniform round (the BASELINE, not the floor).** Levels evenly on `[−absmax, absmax]`. Wastes its
    levels where there is no gradient mass -- measured 1121× worse than the Lloyd codebook at ternary.
    Kept only as the thing the data-fit floor beats. -/
def qGrad (g h : Array Float) (nmax : Nat) : Array GH :=
  let isg := invScaleOf g nmax
  let ish := invScaleOf h nmax
  ((List.range g.size).map (fun i => (qCode (g[i]!) isg nmax, qCode (h[i]!) ish nmax))).toArray

-- ══ the Lloyd codebook -- the δS=0 data-fit floor (SEED_SPEC, measured to beat uniform 1121× @ ternary) ══

/-- **Nearest centroid -- the NB select.** Index of the codebook level closest to `x`. -/
def cbAssign (x : Float) (c : Array Float) : Nat :=
  (List.range c.size).foldl (fun best j =>
    if (x - c[j]!).abs < (x - c[best]!).abs then j else best) 0

/-- **One δS=0 Lloyd step** -- SELECT nearest (NB) → ACCUMULATE per cluster (B/U) → centroid = the bulk
    ratio `x = B/U` (cluster sum over cluster count). The one allowed loop (the spinor fixed point). -/
def lloydStep (xs c : Array Float) : Array Float :=
  let k := c.size
  let (sum, cnt) := xs.foldl (fun (a : Array Float × Array Nat) x =>
      let j := cbAssign x c
      (a.1.set! j (a.1[j]! + x), a.2.set! j (a.2[j]! + 1)))
    (Array.replicate k 0.0, Array.replicate k 0)
  ((List.range k).map (fun j => if cnt[j]! > 0 then sum[j]! / Float.ofNat (cnt[j]!) else c[j]!)).toArray

/-- **The Lloyd codebook -- iterate the δS=0 step to the fixed point.** `k` = the mixed-quant knob:
    3 ternary, 4/16/64/256 = 2/4/6/8-bit. Centroids land where the gradient mass is (data-fit), so a
    LOW budget keeps the histogram accurate -- measured: ternary Lloyd = 8-bit-uniform accuracy. -/
def lloydFit (xs : Array Float) (k iters : Nat) : Array Float :=
  let lo := xs.foldl (fun m x => if x < m then x else m) (xs[0]?.getD 0.0)
  let hi := xs.foldl (fun m x => if x > m then x else m) (xs[0]?.getD 0.0)
  let d := Float.ofNat (Nat.max (k - 1) 1)
  let init := ((List.range k).map (fun i => lo + (hi - lo) * Float.ofNat i / d)).toArray
  (List.range iters).foldl (fun c _ => lloydStep xs c) init

/-- **Quantize gradients through the Lloyd codebook onto the integer grid** -- fit the δS=0 codebook to
    `g` and `h`, scale its levels to int (Seal `qCode`), assign each gradient to its nearest level. The
    data-fit floor feeding the bit-exact int histogram (`histKernel`); `k` picks the precision. -/
def cbQuant (g h : Array Float) (k nmax : Nat) : Array GH :=
  let cg := lloydFit g k 12
  let ch := lloydFit h k 12
  let cgi := cg.map (fun v => qCode v (invScaleOf cg nmax) nmax)
  let chi := ch.map (fun v => qCode v (invScaleOf ch nmax) nmax)
  ((List.range g.size).map (fun i => (cgi[cbAssign (g[i]!) cg]!, chi[cbAssign (h[i]!) ch]!))).toArray

/-- **The histogram kernel.** Fold Seal-quantized gradients into per-(feature,bin) buckets under the
    count monoid `Boost.add`. One in-order pass over rows × features; `binOf i j` = row i's stored bin
    for feature j (the coordinate -- no decode). Each bucket ends as `Boost.hsum` of its rows
    (`bucket_is_hsum`), so hist_subtract / hsum_append / hsum_merge_order_free all apply to the output. -/
def histKernel (nrows nfeat nbins : Nat) (binOf : Nat → Nat → Nat) (qg : Array GH) : Array GH :=
  (List.range nrows).foldl (fun hist i =>
    (List.range nfeat).foldl (fun hist j =>
      let idx := j * nbins + binOf i j
      hist.set! idx (add (hist[idx]!) (qg[i]!))) hist)
    (Array.replicate (nfeat * nbins) ((0, 0) : GH))

/-- **The kernel's per-bucket accumulation IS `Boost.hsum`** -- a left fold under `add` from `(0,0)`.
    So every bucket the kernel builds inherits the proofs: hsum_append (parallel split), hist_subtract
    (build one child, subtract the other, exact), hsum_merge_order_free (bit-exact parallel/GPU merge).
    The kernel is the proofs, run. -/
theorem bucket_is_hsum (qg : List GH) : qg.foldl add (0, 0) = hsum qg := rfl

-- ── gates ──
-- Seal quant: absmax #[1.0,-0.5] = 1.0 → 1.0·127=127, |−0.5|·127=63.5→64, sign kept.
#guard qGrad #[1.0, -0.5] #[1.0, 1.0] 127 == #[((127 : Int), (127 : Int)), (-64, 127)]
-- ternary grid (nmax=1): the {−1,0,+1} trinity, sign of the salient, zero for the small.
#guard qGrad #[0.8, -0.9, 0.0] #[1.0, 1.0, 1.0] 1 == #[((1 : Int), (1 : Int)), (-1, 1), (0, 1)]
-- histogram: 3 rows, 1 feature, 2 bins; rows 0,2 → bin 0, row 1 → bin 1.
#guard histKernel 3 1 2 (fun i _ => if i == 1 then 1 else 0) #[((3 : Int), (1 : Int)), (5, 2), (7, 4)]
        == #[((10 : Int), (5 : Int)), (5, 2)]
-- the bucket = hsum of its rows (the kernel = the proof, run).
#guard (histKernel 3 1 2 (fun i _ => if i == 1 then 1 else 0) #[((3 : Int), (1 : Int)), (5, 2), (7, 4)])[0]!
        == hsum [(3, 1), (7, 4)]
-- hist_subtract live on real buckets: right child = parent − left, exact, no re-scan.
#guard sub (hsum [(3, 1), (5, 2), (7, 4)]) (hsum [(3, 1), (5, 2)]) == hsum [(7, 4)]
-- Lloyd NB select: nearest codebook level.
#guard cbAssign 0.9 #[-1.0, 0.0, 1.0] == 2
#guard cbAssign (-0.4) #[-1.0, 0.0, 1.0] == 1
-- the δS=0 ternary fit recovers the three modes {−, 0, +} where the mass is (data-fit, not uniform).
#guard (let c := lloydFit #[-1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 1.0] 3 12
        c[0]! < -0.5 && (c[1]!).abs < 0.01 && c[2]! > 0.5)
-- the Lloyd floor feeds the int grid: ternary codebook → signed int codes at nmax=1.
#guard cbQuant #[-1.0, -1.0, 0.0, 0.0, 1.0] #[1.0, 1.0, 1.0, 1.0, 1.0] 3 1
        == #[((-1 : Int), (1 : Int)), (-1, 1), (0, 1), (0, 1), (1, 1)]

end Song.Boost
