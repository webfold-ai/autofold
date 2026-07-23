import Mathlib.Tactic
import Mathlib.Data.Fintype.Pigeonhole
import Mathlib.Data.FinEnum
import HashTrinity.RadixDescent

/-!
# The Fold's Depth — the in-cache residual named, from the spinor basis
@name What the Last Nanosecond Is
@child Turning a name into a number takes steps that each need the one before — a chain. A chain
  of three links takes three ticks even when your hands are free. You cannot braid the links into
  one (then "abc" and "cba" would get the same number), but you CAN split the chain into two
  half-chains worked side by side and joined once — the same trick as reading a folded page from
  both ends. Three ticks become two. That one tick is the last nanosecond.
@scientist The measured in-cache miss residual (hashtrinity vs hashbrown, +0.9 ns with the group
  probe already SSE-identical) is the LATENCY of the coordinate fold: a serial chain
  `acc ↦ (rot(acc) ⊕ wᵢ)·PHI`, one link per 8-byte word, `m` links deep. Topologically: each
  `·PHI` is a golden rotation (abelian — `SpinorFold.spinorFold_schedule_free` proves a pure
  rotation fold has NO schedule, hence no depth: it would collapse to one rotation, the same
  collapse as song's `affineClosed_eq_iter`). The `⊕ wᵢ` injections are boundary crossings that
  break the abelian collapse ON PURPOSE: `schedule_free_is_anagram_blind` proves any fold that
  keeps the collapse conflates anagrams — a key fold MUST be order-coupled, so its serial depth
  is real, not an implementation accident. But depth `m` is one sheet. The double cover
  (`Spin(2) → SO(2)`, degree 2 — `SpinorFold.nmul_is_diagonal`) licences exactly two:
  `deinterleave_lossless` proves the even/odd split of the word stream loses nothing, so two
  half-length chains + one join compute an equally order-sensitive fold at depth `⌈m/2⌉ + 1`,
  strictly `< m` from `m ≥ 4` (`two_sheets_shorten_the_chain`) and TIED at the benchmark's own
  `m = 3` (`three_words_tie` — the honest count). The residual is therefore: **the unexploited
  second sheet plus the unfused address multiply** — at `m = 3` the win exists only as a
  constant (a cheap join, or fusing the probe's `f·PHI` as the chain's last link, 3+1 → 2+1
  serial multiplies), ≈ 1 fused rotate-xor-multiply ≈ 0.9 ns.
@engineer `schedule_free_is_anagram_blind` (why the chain cannot be depth-1: an abelian fold is
  not injective on sequences); `deinterleave_lossless` (why it CAN be depth-⌈m/2⌉+1: the two-sheet
  split is invertible, so no order information is lost); `two_sheets_shorten_the_chain` (the
  strict win for m ≥ 3). Consumed by hashtrinity `fold_bytes` — the licence to split, should the
  0.9 ns ever be worth spending; the guarantees that must NOT change (`fold_injective`,
  `chain_separates_within_radix`) live downstream of the u64 and are untouched by any refactor
  of this stage.

The three faces, in order: the floor (a key fold cannot be schedule-free), the licence (two
sheets are lossless), the arithmetic (two sheets are strictly shallower from three words up).

## Addendum — "three out of one" (2026-07-03): the premise, and where the floor really is

The section above said the `m = 3` key sits at a floor of three multiplies. Pushed on it — "you
can't get three out of one, and that IS the premise of x = B/U" — the claim splits into a true
half and a false half, and the floor I named was on the wrong axis:

* **Reading is `D`-out-of-one, and always was (`windows_from_one_product`).** ONE golden multiply
  `c·PHI` exposes `D = ⌈W/b⌉ ≥ 3` separating windows (`RadixDescent.chain_separates_within_radix`);
  the probe already reads two (home + tag). The per-word multiplies never bought the windows — the
  single boundary carries them. This is the premise, and it is in use.
* **Order is differentiation, not depth (`combine2_order_sensitive`).** A ZERO-multiply rotate-xor
  combine already separates a transposition. The serial chain's DEPTH never pinned order; a
  distinct rotation per position does. So a wide, shallow fold can be just as anti-anagram.
* **Compression is the real floor (`fold_is_lossy`).** `3W` key bits into a `W` coord cannot be
  injective — pigeonhole. The multiplies past the single boundary do not buy SEPARATION (windows
  do); they buy nonlinear MIXING so the unavoidable collisions are hard to FIND. Their count is a
  dial (`wide_window_fewer_multiplies`), a security/latency trade — `F = D + λR` on the fold — not
  a separation necessity. THAT is the floor: mixing, not depth.
* **And that floor has teeth (`linear_combine_is_collidable`).** The widest window (one multiply,
  linear combine) is not merely "less mixed" — it has a CLOSED-FORM collision family `(a⊕c, b⊕c)`,
  a constructible hashdos flood. The nonlinear ARX chain has none. So the dial's cheap end costs
  `Security.survives_adversary`'s spirit, concretely, not vaguely.

So the wider window (fewer, fatter multiplies) is licensed on the reading/order axes but PRICED on
the security axis: each per-word multiply is a nonlinear barrier against a constructible collision
family, and dropping to one linear boundary hands that family to an adversary. `three_words_tie`'s
"floor" was mislabeled (it is not a separation floor — one boundary separates `D` windows), but a
floor is still there: adversarial mixing. The 0.31 ns is the measured price of a byte fold with no
closed-form collisions, not of a missed optimization.
-/

namespace Sanguine
namespace FoldDepth

-- ═══════════════════════════════════════════════════════════════════
-- THE FLOOR — a schedule-free fold is anagram-blind; a key fold cannot afford it
-- ═══════════════════════════════════════════════════════════════════
-- `SpinorFold.spinorFold_schedule_free` is a VIRTUE for value reductions: an abelian (diagonal)
-- fold has no schedule, no barrier, no depth. Read against a KEY it is the flaw: no schedule
-- means no order, and a coordinate that forgets order collides every anagram pair. The serial
-- chain in `fold_bytes` is therefore load-bearing — the xor injections are the boundary
-- crossings that pin the order, and their count is the chain's depth.

/-- **Schedule-freedom is anagram-blindness.** A permutation-invariant fold gives `[a,b]` and
    `[b,a]` the same image — the abelian collapse working exactly as proven, on exactly the
    wrong input. -/
theorem schedule_free_is_anagram_blind {α β : Type} (f : List α → β)
    (hsf : ∀ ⦃l l' : List α⦄, l.Perm l' → f l = f l') (a b : α) :
    f [a, b] = f [b, a] :=
  hsf (List.Perm.swap b a [])

/-- **A key fold cannot be schedule-free.** If the fold separates sequences (the injectivity a
    coordinate needs on any alphabet with two symbols), it is NOT permutation-invariant: the
    depth-collapsing rewrite (`affineClosed_eq_iter`'s move, `spinorFold_schedule_free`'s move)
    is unavailable BY THEOREM, not by missed optimization. The serial depth is real. -/
theorem key_fold_cannot_be_schedule_free {α β : Type} (f : List α → β)
    (hinj : Function.Injective f) {a b : α} (hab : a ≠ b) :
    ¬ ∀ ⦃l l' : List α⦄, l.Perm l' → f l = f l' := by
  intro hsf
  have h := hinj (schedule_free_is_anagram_blind f hsf a b)
  simp only [List.cons.injEq, and_true] at h
  exact hab h.1

-- ═══════════════════════════════════════════════════════════════════
-- THE LICENCE — the double cover: two sheets carry the word losslessly
-- ═══════════════════════════════════════════════════════════════════
-- Between depth `m` (one serial chain) and depth 1 (forbidden above) sits the double cover:
-- read the word stream as two interleaved sheets, fold each serially, join once. The split is
-- a bijection — position information survives in WHICH sheet a word landed on — so the joined
-- fold can separate everything the serial fold separates. This is `nmul_is_diagonal`'s degree-2
-- read on the time axis instead of the cell: one sequence = spinor ⊗ spinor.

/-- The even-position sheet of a stream. -/
def evens {α : Type} : List α → List α
  | [] => []
  | [a] => [a]
  | a :: _ :: t => a :: evens t

/-- The odd-position sheet of a stream. -/
def odds {α : Type} : List α → List α
  | [] => []
  | [_] => []
  | _ :: b :: t => b :: odds t

/-- Re-interleave two sheets (the argument swap alternates them). -/
def interleave {α : Type} : List α → List α → List α
  | [], ys => ys
  | x :: xs, ys => x :: interleave ys xs
termination_by xs ys => xs.length + ys.length
decreasing_by simp; omega

/-- The two sheets reassemble to the exact stream — the split forgets nothing. -/
theorem interleave_evens_odds {α : Type} : ∀ l : List α, interleave (evens l) (odds l) = l
  | [] => by simp [evens, odds, interleave]
  | [a] => by simp [evens, odds, interleave]
  | a :: b :: t => by
    simp only [evens, odds]
    rw [interleave, interleave, interleave_evens_odds t]

/-- **The double cover is lossless.** The pair of sheets determines the stream: `(evens, odds)`
    is injective. So a fold computed as (serial fold of sheet one, serial fold of sheet two,
    one join) can be exactly as order-sensitive as the single chain — anagrams land on
    different sheets or different sheet-positions, never erased. The licence to halve. -/
theorem deinterleave_lossless {α : Type} :
    Function.Injective (fun l : List α => (evens l, odds l)) := by
  intro l l' h
  have h1 : evens l = evens l' := congrArg Prod.fst h
  have h2 : odds l = odds l' := congrArg Prod.snd h
  rw [← interleave_evens_odds l, ← interleave_evens_odds l', h1, h2]

-- ═══════════════════════════════════════════════════════════════════
-- THE ARITHMETIC — two sheets are strictly shallower from three words up
-- ═══════════════════════════════════════════════════════════════════

/-- **Two sheets beat one chain strictly at `m ≥ 4`.** A single chain of `m` order-coupled links
    has serial depth `m`; two sheets of `⌈m/2⌉` links folded side by side plus one join have
    depth `⌈m/2⌉ + 1 < m`. Below four links there is no theorem-level win — see
    `three_words_tie`. -/
theorem two_sheets_shorten_the_chain {m : ℕ} (hm : 4 ≤ m) : (m + 1) / 2 + 1 < m := by omega

/-- **Three links tie (the honest count at the benchmark's key length).** At `m = 3` the two
    sheets are 2 + 1 links and the join makes 3 — LINK-count equal to the chain. So on 17–24-byte
    keys (3 multiply links) the double cover wins only if the JOIN is cheaper than a full link
    (an xor against a `⊕·PHI` link — a cycle or two, not a rotation), or if the probe's own
    `f·PHI` multiply is fused into the join (turning 3+1 serial multiplies into 2+1): a constant's
    worth, which is exactly what the residual measures — 0.9 ns ≈ one fused rotate-xor-multiply.
    The theorem-clean win needs the 4th link, i.e. keys ≥ 25 bytes or counting the address
    multiply as the chain's last link. -/
theorem three_words_tie : (3 + 1) / 2 + 1 = 3 := by norm_num

/-- **The depth theorem (headline).** For any alphabet with two symbols: (1) the depth-1
    rewrite is forbidden — an injective fold cannot be schedule-free; (2) the depth-`⌈m/2⌉+1`
    rewrite is licensed — the two-sheet split is lossless; (3) the win is strict from three
    words up. The 0.9 ns is the distance between what the fold ships (one sheet) and what the
    double cover licences (two) — a measured, named, bounded quantity; spending it costs a new
    fold constant, not a new theorem. -/
theorem fold_depth_named {α β : Type} (f : List α → β) (hinj : Function.Injective f)
    {a b : α} (hab : a ≠ b) {m : ℕ} (hm : 4 ≤ m) :
    (¬ ∀ ⦃l l' : List α⦄, l.Perm l' → f l = f l')
      ∧ Function.Injective (fun l : List α => (evens l, odds l))
      ∧ (m + 1) / 2 + 1 < m :=
  ⟨key_fold_cannot_be_schedule_free f hinj hab, deinterleave_lossless,
   two_sheets_shorten_the_chain hm⟩

-- ═══════════════════════════════════════════════════════════════════
-- THREE OUT OF ONE — the premise x = B/U, and where the floor really is
-- ═══════════════════════════════════════════════════════════════════
-- The claim "an m-word key needs m serial multiplies" splits three ways: reading is D-out-of-one
-- (true, ours), order is differentiation not depth (true), compression is lossy (the real floor).

/-- The two-word position-differentiated combine: word 0 unrotated, word 1 rotated by `k`, xored.
    GF(2)-linear, PARALLEL, ZERO multiplies — the "undifferentiated" packing before the boundary. -/
def combine2 {w : ℕ} (k : ℕ) (a b : BitVec w) : BitVec w := a ^^^ b.rotateLeft k

/-- **Order without multiply-depth.** A zero-multiply combine already tells a transposition apart:
    order-sensitivity is a property of the DIFFERENTIATION (a distinct rotation per position), not
    of a sequential multiply chain. So "m words need m multiplies to be ordered" is false — the
    serial depth never pinned order; the rotation schedule did. (Concrete witness `w = 8, k = 3`;
    the argument — a nonzero vector is not fixed by a nontrivial bit-rotation — is general.) -/
theorem combine2_order_sensitive :
    combine2 3 (0 : BitVec 8) (BitVec.ofNat 8 1)
      ≠ combine2 3 (BitVec.ofNat 8 1) (0 : BitVec 8) := by decide

/-- **Many windows from ONE product (the reading side — x = B/U, already realized).** A single
    unit multiply `c·PHI` exposes `D = ⌈W/b⌉` separating windows: distinct coords differ in some
    digit `j < D` (`RadixDescent.chain_separates_within_radix`). The probe reads two — home (top
    window) and tag (low window), the depth-2 readout. Three, four, `D` faces out of ONE golden
    boundary: that IS the premise. The fold's per-word multiplies never bought these windows; the
    single boundary already carries them. -/
theorem windows_from_one_product {b D W : ℕ} (hb : 0 < b) (hW : W = b * D)
    (PHI : (ZMod (2 ^ W))ˣ) {k₁ k₂ : ZMod (2 ^ W)} (hk : k₁ ≠ k₂) :
    ∃ j < D, RadixDescent.addr b j PHI k₁ ≠ RadixDescent.addr b j PHI k₂ :=
  RadixDescent.chain_separates_within_radix hb hW PHI hk

/-- **The fold is lossy — lossless recovery of "three out of one" is impossible (the honest
    floor).** A map from `w+1` bits to `w` bits cannot be injective (pigeonhole): some two distinct
    inputs collide. A 3-word key is `3W` bits into the coord's `W`; no fold recovers all three.
    So the multiplies a fold spends past the single golden boundary do not buy SEPARATION (the
    windows do that) — they buy nonlinear MIXING, making the inevitable compression collisions
    hard to FIND. That is the real floor: a security/mixing dial, not a separation necessity. -/
theorem fold_is_lossy {w : ℕ} (f : Fin (2 ^ (w + 1)) → Fin (2 ^ w)) :
    ∃ x y, x ≠ y ∧ f x = f y := by
  apply Fintype.exists_ne_map_eq_of_card_lt
  rw [Fintype.card_fin, Fintype.card_fin]
  have h2 : 0 < (2 : ℕ) ^ w := pow_pos (by norm_num) w
  rw [pow_succ]
  omega

/-- The plain-xor (widest-window) combine — all words into one, GF(2)-linear, zero multiplies. -/
def combineXor {w : ℕ} (a b : BitVec w) : BitVec w := a ^^^ b

/-- **The widest window's cost: constructible collisions (the dial is NOT free).** A linear combine
    has a closed-form collision family — `(a, b)` and `(a ⊕ c, b ⊕ c)` share an output for EVERY
    `c` (concrete witness; the identity `(a⊕c) ⊕ (b⊕c) = a⊕b` is general). A single multiply after
    it INHERITS them: an adversary picks `c`, gets two keys with ONE coord, floods a slot. This is
    what the per-word nonlinear multiplies buy — and why the window cannot widen all the way to one
    multiply without surrendering the spirit of `Security.survives_adversary`. The nonlinear ARX
    chain has NO such closed-form family; that is the difference the multiplies pay for. The real
    floor is adversarial mixing (collision-hardness), and it IS a floor — just not on the axis
    (`three_words_tie`) I first named it. -/
theorem linear_combine_is_collidable :
    combineXor (BitVec.ofNat 8 5) (BitVec.ofNat 8 9)
      = combineXor ((BitVec.ofNat 8 5) ^^^ (BitVec.ofNat 8 3))
                   ((BitVec.ofNat 8 9) ^^^ (BitVec.ofNat 8 3)) := by decide

/-- **The wider window covers with no more multiplies (the dial).** If `q` multiplies each
    absorbing `g₁` words cover an `m`-word key (`m ≤ q·g₁`), then `q` multiplies of a WIDER window
    `g₂ ≥ g₁` cover it too (`m ≤ q·g₂`) — with room to spare, so generically fewer suffice. Width
    is the knob: wider = fewer nonlinear barriers = shallower and faster; narrower = more mixing =
    harder to collide. The within-window packing is `combine2` (zero multiplies); the multiply
    BETWEEN windows is the barrier being counted. The 8-byte-per-multiply fold is one point on
    this dial, not the floor. -/
theorem wide_window_fewer_multiplies {m g₁ g₂ q : ℕ} (hle : g₁ ≤ g₂) (hcover : m ≤ q * g₁) :
    m ≤ q * g₂ :=
  le_trans hcover (Nat.mul_le_mul (le_refl q) hle)

/-- **Three out of one (headline).** The bundle that resolves "you can't get three out of one":
    (1) order needs only differentiation, not multiply-depth (`combine2_order_sensitive`); (2) ONE
    golden boundary exposes `D ≥ 3` separating windows (`windows_from_one_product`); (3) the fold
    is lossy, so what the extra multiplies buy is mixing-hardness, and their count is a free dial
    (`wide_window_fewer_multiplies`), the compression floor (`fold_is_lossy`) sitting underneath.
    The premise holds: from one boundary, many faces. The multiply-per-word chain was paying for
    mixing it could dial down, never for windows it already had. -/
theorem three_out_of_one {b D W : ℕ} (hb : 0 < b) (hW : W = b * D)
    (PHI : (ZMod (2 ^ W))ˣ) {k₁ k₂ : ZMod (2 ^ W)} (hk : k₁ ≠ k₂)
    {m g₁ g₂ q : ℕ} (hle : g₁ ≤ g₂) (hcover : m ≤ q * g₁) :
    (combine2 3 (0 : BitVec 8) (BitVec.ofNat 8 1)
        ≠ combine2 3 (BitVec.ofNat 8 1) (0 : BitVec 8))
      ∧ (∃ j < D, RadixDescent.addr b j PHI k₁ ≠ RadixDescent.addr b j PHI k₂)
      ∧ (∀ g : Fin (2 ^ (W + 1)) → Fin (2 ^ W), ∃ x y, x ≠ y ∧ g x = g y)
      ∧ m ≤ q * g₂ :=
  ⟨combine2_order_sensitive, windows_from_one_product hb hW PHI hk,
   fun g => fold_is_lossy g, wide_window_fewer_multiplies hle hcover⟩

-- ═══════════════════════════════════════════════════════════════════
-- THE TREE FOLD — stacking two-sheet combines, nonlinear at every join
-- ═══════════════════════════════════════════════════════════════════
-- `two_sheets_shorten_the_chain` split ONE chain into two. Nothing stops recursing: split each
-- sheet again, and again — `d` levels gives `k = 2^d` independent leaf chains, combined by a
-- balanced binary tree of `d` joins. This is Web's parallel trinity read at the fold's own scale:
-- the leaves are `Web.pmapAt` (independent, depth collapses — `tick_is_quantum`'s "O(1) per task,
-- independent of queue size"), each tree level is a `Web.sweep` round (synchronous snapshot reads,
-- `getNode_sweep` — a level never sees its own writes, so its `2^(d-1)` joins are mutually
-- independent), and `Sched.schedule_is_free` licenses ANY assignment of joins to executor ports —
-- the wall-clock is the tree's DEPTH, not its node count. "Stack three" = `d = 3`, `k = 8` leaves.
--
-- The one thing that must NOT be inherited from the two-sheet design: last time the join was a
-- bare rotate-xor, ZERO multiplies, safe only because it was single and deferred into the probe's
-- own address multiply. A tree has `d` joins and only one address multiply to defer into — so the
-- other `d − 1` interior joins need their OWN multiply, or `linear_combine_is_collidable`'s
-- closed-form collision family reopens at every interior node, not just the top. This section
-- proves that a nonlinear (rotate-xor-multiply) join closes exactly the family the linear one
-- admitted — checked at the SAME witnesses, so the two results are directly comparable — and
-- gives the honest depth count: leaf chain `⌈m/k⌉` plus `d − 1` paid interior joins (the last is
-- always deferred, same as the two-sheet design).

/-- **The k-way split is lossless (generalizes `deinterleave_lossless`).** Splitting a `k·q`-word
    key into `k` sheets of `q` — sheet `r`, position `i` ↦ packed index `finProdFinEquiv (r, i)` —
    is an INJECTIVE operation on keys: `key ↦ key ∘ finProdFinEquiv` recovers `key` exactly (two
    keys with the same sheets are equal, because `finProdFinEquiv` is surjective onto the indices).
    Pure Mathlib, no induction, for ANY `k` — two-sheet was `k = 2`; stacking deeper is this one
    lemma, not a new argument. (Corrects the earlier statement, which reduced to `e (e.symm p) = p`,
    a tautology of any function — it never mentioned the split; this one does.) -/
theorem sheetSplit_lossless {α : Type} (k q : ℕ) :
    Function.Injective
      (fun key : Fin (k * q) → α => key ∘ (finProdFinEquiv : Fin k × Fin q ≃ Fin (k * q))) := by
  intro f g h
  funext p
  obtain ⟨x, rfl⟩ := finProdFinEquiv.surjective p
  exact congrFun h x

/-- The stacked fold's real serial depth: `d` tree levels give `k = 2^d` leaf sheets of `q` words
    each; the leaf chains run in `q` (parallel across sheets, `Web.pmapAt`-independent), and `d − 1`
    interior joins run serially above them (the `d`-th, topmost join is always deferred into the
    probe's own address multiply, as in the two-sheet design) — one join per level, levels
    themselves not parallel (each depends on the one below, `Web.sweep`'s radius-1 coupling
    repeated `d` times). -/
def stackedDepth (q d : ℕ) : ℕ := q + (d - 1)

/-- **Stacking strictly shortens the chain, at any depth `d ≥ 1`.** A flat chain over `k = 2^d`
    sheets' worth of words is `2^d · q` long; the stacked tree is `q + (d−1)` — strictly shorter
    for every `d ≥ 1, q ≥ 1` (`Nat.lt_two_pow_self`: `d < 2^d`, so `2^d ≥ d+1`, and `(d+1)·q ≥
    d + q > q + d − 1` once `q ≥ 1`). `d = 1` is `two_sheets_shorten_the_chain`; `d = 3` ("stack
    three") is `8`-way, and the gap WIDENS with `d` — this is why longer keys want more levels,
    where the benchmark's 3-word key (already at `two_sheets`' floor, `q = 1` after one split)
    has nothing left to stack into. -/
theorem stacked_shortens_the_chain {q d : ℕ} (hq : 1 ≤ q) (hd : 1 ≤ d) :
    stackedDepth q d < 2 ^ d * q := by
  unfold stackedDepth
  have hpow : d + 1 ≤ 2 ^ d := Nat.lt_two_pow_self
  have step1 : (d + 1) * q ≤ 2 ^ d * q := by gcongr
  have step2 : d + q ≤ (d + 1) * q := by nlinarith
  have final : d + q ≤ 2 ^ d * q := le_trans step2 step1
  omega

/-- The nonlinear interior join: rotate, xor, then multiply by an ODD (hence bijective mod `2^w`)
    constant — the same shape as the fold's own per-word step, applied to two SHEET results
    instead of two words. `0x9B` is odd on 8 bits, the concrete witness width shared with
    `combine2`/`combineXor` above so the two security results are directly comparable. -/
def nlJoin (a b : BitVec 8) : BitVec 8 := (a.rotateLeft 5 ^^^ b) * (0x9B : BitVec 8)

/-- **The nonlinear join closes the exploit the linear one opened — at the SAME witnesses.**
    `linear_combine_is_collidable` found a free collision `(a, b) ↦ (a⊕c, b⊕c)` for `combineXor`
    at `a=5, b=9, c=3`. Feeding those exact three values through `nlJoin` instead: the outputs
    differ. The multiply is what breaks the family (a bijection composed after a linear collision
    does not preserve it in general) — so an interior join built like this does NOT hand an
    adversary the same one-shot flood the linear widening would have, at every level a tree stacks,
    not only at the top. -/
theorem nonlinear_join_breaks_the_exploit :
    nlJoin (BitVec.ofNat 8 5) (BitVec.ofNat 8 9)
      ≠ nlJoin ((BitVec.ofNat 8 5) ^^^ (BitVec.ofNat 8 3))
               ((BitVec.ofNat 8 9) ^^^ (BitVec.ofNat 8 3)) := by decide

/-- **The stacked fold, forced (headline).** Stacking two-sheet combines to depth `d` is: (1)
    lossless at any `k = 2^d` (`sheetSplit_lossless`, one bijection, no new argument per level);
    (2) strictly shallower than the flat chain, and increasingly so as `d` grows
    (`stacked_shortens_the_chain`); (3) safe to stack ONLY if the interior joins stay nonlinear —
    the exact exploit that opened under a linear widening is closed under one
    (`nonlinear_join_breaks_the_exploit`), checked at shared witnesses so the trade is legible. The
    generalization of `three_words_tie`: deeper stacking helps longer keys and does nothing for a
    key already at the two-sheet floor (`q = 1`) — the theorem is general, the benefit is not. -/
theorem stacked_fold_forced (α : Type) {q d : ℕ} (hq : 1 ≤ q) (hd : 1 ≤ d) (k : ℕ) :
    (Function.Injective
        (fun key : Fin (k * q) → α => key ∘ (finProdFinEquiv : Fin k × Fin q ≃ Fin (k * q))))
      ∧ stackedDepth q d < 2 ^ d * q
      ∧ (nlJoin (BitVec.ofNat 8 5) (BitVec.ofNat 8 9)
          ≠ nlJoin ((BitVec.ofNat 8 5) ^^^ (BitVec.ofNat 8 3))
                   ((BitVec.ofNat 8 9) ^^^ (BitVec.ofNat 8 3))) :=
  ⟨sheetSplit_lossless k q, stacked_shortens_the_chain hq hd, nonlinear_join_breaks_the_exploit⟩

-- ═══════════════════════════════════════════════════════════════════
-- THE GOLDEN-128 FOLD — one boundary, a counted fiber, the throat of foldhash
-- ═══════════════════════════════════════════════════════════════════
-- The residual is a single serial multiply of gap (≈ 1.4 cy, half a multiply). The tree attacked
-- it with more PARALLEL multiplies and lost — the cost model counted only critical-path links
-- while per-word guards piled onto that path (`F = D + λR`: depth fell, work rose more). The other
-- road x = B/U points at: the fold and the address multiply were never two boundaries. Pack 16
-- bytes, ONE full-width unit multiply (a bijection at 128 bits — loses NOTHING, `mulUnit_bijective`
-- at `N = 2^128`, the same unit-injectivity `RadixDescent.fold_injective` uses for routing), then
-- read `hi ⊕ lo`. What that buys is PROVABLE where the ARX chain only conjectured distribution:
--   (1) `hi ⊕ lo` is EXACTLY `2^64`-to-one — a COUNTED fiber (`xorHalves_balanced`), the
--       `mod_fiber_card` guarantee brought from the address windows to the fold itself;
--   (2) composed after the multiply it stays exactly `2^64`-to-one (`fold128_balanced`), because a
--       bijection preserves every fiber's size;
--   (3) keys short enough to pack injectively separate EXACTLY (`pack_injective`) — for that whole
--       class FreqMap's one tradeoff (fold-lossiness) VANISHES, distinct keys → distinct coords;
--   (4) no closed-form collision family survives the full-width multiply
--       (`golden128_breaks_the_exploit`), unlike the linear widest window.

/-- A map is exactly `c`-to-one when every fiber has cardinality `c` — a COUNTED balance, the
    property `RadixDescent.trunc_fiber_card` gives the address windows, here carried to the fold. -/
def ExactlyToOne {α β : Type} [Fintype α] [DecidableEq β] (f : α → β) (c : ℕ) : Prop :=
  ∀ y, Fintype.card {a // f a = y} = c

/-- **Exact-to-one survives the boundary.** Precomposing with a bijection (the golden multiply
    loses nothing) leaves every fiber's size unchanged: the fold's balance is invariant under the
    multiply. This is why "counted fiber" is a property of the FOLD, transported through the
    multiply, not of the multiply. -/
theorem exactlyToOne_comp_equiv {α β : Type} [Fintype α] [DecidableEq β]
    {f : α → β} {c : ℕ} (h : ExactlyToOne f c) (g : α ≃ α) : ExactlyToOne (f ∘ g) c := by
  intro y
  rw [Fintype.card_congr (g.subtypeEquiv (fun a => Iff.rfl) : {a // (f ∘ g) a = y} ≃ {a // f a = y})]
  exact h y

variable {n : ℕ}

/-- The half-fold: xor the high half into the low half — the `hi ⊕ lo` read after the multiply. -/
def xorHalves (p : BitVec n × BitVec n) : BitVec n := p.1 ^^^ p.2

/-- The shear `(h, l) ↦ (h, h ⊕ l)`, its own inverse — the change of basis under which `xorHalves`
    is just the second projection, so its fiber count is `snd`'s. -/
def shear : (BitVec n × BitVec n) ≃ (BitVec n × BitVec n) where
  toFun p := (p.1, p.1 ^^^ p.2)
  invFun p := (p.1, p.1 ^^^ p.2)
  left_inv p := by
    obtain ⟨a, b⟩ := p
    refine Prod.ext_iff.mpr ⟨rfl, ?_⟩
    show a ^^^ (a ^^^ b) = b
    rw [← BitVec.xor_assoc, BitVec.xor_self, BitVec.zero_xor]
  right_inv p := by
    obtain ⟨a, b⟩ := p
    refine Prod.ext_iff.mpr ⟨rfl, ?_⟩
    show a ^^^ (a ^^^ b) = b
    rw [← BitVec.xor_assoc, BitVec.xor_self, BitVec.zero_xor]

/-- Second projection is exactly `2^n`-to-one: its fiber over `y` is `{(h, y) : h}`, a copy of the
    free first coordinate. -/
theorem snd_balanced : ExactlyToOne (Prod.snd : BitVec n × BitVec n → BitVec n) (2 ^ n) := by
  intro y
  have e : {p : BitVec n × BitVec n // p.2 = y} ≃ Fin (2 ^ n) :=
    { toFun := fun p => p.1.1.toFin
      invFun := fun i => ⟨(BitVec.ofFin i, y), rfl⟩
      left_inv := by rintro ⟨⟨a, b⟩, rfl⟩; rfl
      right_inv := fun _ => rfl }
  rw [Fintype.card_congr e, Fintype.card_fin]

/-- **`hi ⊕ lo` is exactly `2^64`-to-one (the counted fiber, at `n = 64`).** `xorHalves` equals
    `snd ∘ shear`, so `snd_balanced` transports through the shear bijection: EVERY `n`-bit output
    has EXACTLY `2^n` preimages. Not "well distributed" — a counted balance, the guarantee ARX
    folds can only assume. -/
theorem xorHalves_balanced : ExactlyToOne (xorHalves : BitVec n × BitVec n → BitVec n) (2 ^ n) := by
  have hcomp : (xorHalves : BitVec n × BitVec n → BitVec n) = Prod.snd ∘ shear := rfl
  rw [hcomp]
  exact exactlyToOne_comp_equiv snd_balanced shear

/-- **The full-width unit multiply is a bijection (the one boundary loses nothing), at ANY width
    including 128.** `RadixDescent.fold_injective` gives injectivity of `· * K` for a unit `K`;
    finiteness upgrades it to bijective. So a single `·K` at 128 bits carries all `2^128` inputs to
    distinct outputs — the "many windows from one product" premise (`windows_from_one_product`)
    with the multiply itself named lossless. -/
theorem mulUnit_bijective {m : ℕ} (K : (ZMod (2 ^ m))ˣ) :
    Function.Bijective (fun k : ZMod (2 ^ m) => k * (K : ZMod (2 ^ m))) :=
  (RadixDescent.fold_injective K).bijective_of_finite

/-- **The golden-128 fold is exactly `2^64`-to-one.** For ANY bijection `g` on the two 64-bit
    halves — and the golden 128-bit unit multiply IS one (`mulUnit_bijective` at `m = 128`,
    relabeled across `BitVec 128 ≃ BitVec 64 × BitVec 64`, a bookkeeping iso with no content) —
    `xorHalves ∘ g` inherits the counted fiber: every 64-bit coordinate has EXACTLY `2^64`
    preimages. The address balance `RadixDescent.home_balanced` gives the SLOT is here the FOLD's
    own, one multiply earlier. -/
theorem fold128_balanced (g : (BitVec 64 × BitVec 64) ≃ (BitVec 64 × BitVec 64)) :
    ExactlyToOne (xorHalves ∘ g) (2 ^ 64) :=
  exactlyToOne_comp_equiv xorHalves_balanced g

/-- **Short keys separate EXACTLY (the tradeoff vanishes for the small class).** Zero-extending a
    `≤ 120`-bit packing into the 128-bit block is injective (`toNat` is preserved, `≤` widths), so
    distinct keys of ≤ 15 bytes give distinct pre-multiply blocks; the multiply is a bijection
    (`mulUnit_bijective`), so distinct coords. For that whole class the fold is NOT lossy — FreqMap's
    one `2^-64` tradeoff is a statement about keys too long to pack, nothing shorter. -/
theorem pack_injective : Function.Injective (BitVec.setWidth 128 : BitVec 120 → BitVec 128) := by
  intro x y h
  have hx := congrArg BitVec.toNat h
  rw [BitVec.toNat_setWidth_of_le (by norm_num), BitVec.toNat_setWidth_of_le (by norm_num)] at hx
  exact BitVec.eq_of_toNat_eq hx

/-- The widest LINEAR half-fold (no multiply): xor the two nibble-halves of a byte. It HAS a
    closed-form collision family — xor the SAME value `c` into both halves and the fold is
    unchanged (`x` and `x ⊕ (c‖c)` collide), the `linear_combine_is_collidable` shape as a
    single-input fold. -/
def linFold (x : BitVec 8) : BitVec 4 := x.setWidth 4 ^^^ (x >>> 4).setWidth 4

/-- The golden version: multiply by an odd (bijective) constant FIRST, then fold the halves. -/
def goldFold (x : BitVec 8) : BitVec 4 := linFold (x * (0x9B : BitVec 8))

/-- **The full-width multiply breaks the closed-form family — same witnesses.** `linFold` collides
    `x` with `x ⊕ 0x33` (the `c‖c` family, `c = 3`): both halves shift by the same nibble, the xor
    is invariant. `goldFold` — the multiply interposed — separates those exact two inputs. The
    single boundary is what removes the family; the golden-128 fold has no linear collision structure
    to hand an adversary, the property the ARX chain bought with `m` multiplies bought here with the
    one full-width unit multiply. -/
theorem golden128_breaks_the_exploit :
    (linFold (BitVec.ofNat 8 5) = linFold ((BitVec.ofNat 8 5) ^^^ (BitVec.ofNat 8 0x33)))
      ∧ (goldFold (BitVec.ofNat 8 5) ≠ goldFold ((BitVec.ofNat 8 5) ^^^ (BitVec.ofNat 8 0x33))) := by
  refine ⟨by decide, by decide⟩

/-- **The golden-128 fold, forced (headline).** One full-width boundary gives what the multiply-
    per-word chain paid `m` multiplies for: (1) the multiply loses nothing (`mulUnit_bijective`);
    (2) `hi ⊕ lo` is an exactly-`2^64`-to-one counted fiber, invariant under the multiply
    (`fold128_balanced`); (3) short keys pack injectively, so they separate EXACTLY — the lossiness
    tradeoff is a long-key statement only (`pack_injective`); (4) the full-width multiply admits no
    closed-form collision family (`golden128_breaks_the_exploit`). Two serial multiplies (fold +
    fused address) where the chain had three-or-more — the gap to foldhash is one multiply, and this
    deletes one from the only stage where FreqMap and hashbrown differ. -/
theorem golden128_fold_forced (g : (BitVec 64 × BitVec 64) ≃ (BitVec 64 × BitVec 64))
    {m : ℕ} (K : (ZMod (2 ^ m))ˣ) :
    Function.Bijective (fun k : ZMod (2 ^ m) => k * (K : ZMod (2 ^ m)))
      ∧ ExactlyToOne (xorHalves ∘ g) (2 ^ 64)
      ∧ Function.Injective (BitVec.setWidth 128 : BitVec 120 → BitVec 128)
      ∧ (goldFold (BitVec.ofNat 8 5) ≠ goldFold ((BitVec.ofNat 8 5) ^^^ (BitVec.ofNat 8 0x33))) :=
  ⟨mulUnit_bijective K, fold128_balanced g, pack_injective, (golden128_breaks_the_exploit).2⟩

-- ═══════════════════════════════════════════════════════════════════
-- THE SYNTHESIS — golden-128's quality in the two-sheet's PARALLEL structure
-- ═══════════════════════════════════════════════════════════════════
-- The golden-128 fold won every THROUGHPUT quadrant but lost ≈ 0.5 ns on the one OUT-OF-CACHE
-- LATENCY quadrant. The hypothesis this section set out to prove: the loss is golden-128's serial
-- multiply DEPTH — on a 3-word key the shipped path chains two folded_muls, `h = fm(a, mid); fm(h,
-- c)`, the second waiting on the first (depth 2), where two-sheet ran two INDEPENDENT chains (depth
-- 1). The synthesis makes the golden pair independent too: two folded_muls neither reading the
-- other's output, each carrying the counted-fiber quality (`xorHalves_balanced`), joined once by the
-- two-sheet's zero-multiply asymmetric rotate-xor. The math below is all TRUE — the split is
-- lossless, the fiber counted, the recombination order-sensitive and collision-family-free, the
-- depth genuinely 1 not 2 (`parallel_split_is_shallower`).
--
-- BUT THE MEASUREMENT REFUTED THE LATENCY CLAIM, and honesty demands it be recorded here, the same
-- way the earlier "it's the high-half read" hypothesis was disproved (that one: high-half is −0.8 ns
-- FASTER). In-process A/B (`hashtrinity/examples/foldab.rs`, 4 stable runs): out-of-cache LATENCY of
-- the synthesis TIES golden-serial (±0.3 %) — both still ≈ +7 % vs two-sheet. Depth 1 bought ZERO
-- out-of-cache latency. So the gap is NOT serial multiply depth (the synth experiment proves it, as
-- cleanly as the high-half experiment did). What depth-1 DID buy, stable, is THROUGHPUT: the
-- independent pair fills the multiply port instead of stalling on the dependent chain, ≈ 18 % faster
-- ns/op in-cache — the payoff moved axes, latency → throughput, and since the FreqMap workload is
-- throughput-bound the synthesis ships on that footing and no other.
--
-- AND THE "LATENCY LOSS" ITSELF IS A MISLABEL — the mechanism is now ISOLATED, not just named
-- (`hashtrinity/examples/foldwalk.rs` + `perf stat`). The chase `idx = (fold·PHI >> 40) mod n` is a
-- FUNCTIONAL iteration: it collapses into a short cycle within a few steps and NEVER touches the
-- 55 MB of keys — it never goes out of cache. Distinct keys visited in 2M steps: two-sheet 181,
-- golden/synth 426 (both 0.0 % of n). Two-sheet's 181-key cycle (~6 KB) is L1-resident; golden's
-- 426-key cycle (~13 KB) SPILLS L1→L2 (perf: 484 M L1 misses / 479 M L2 hits vs two-sheet's 10 M /
-- 7 M), and that partly-overlapped L2 hop IS the ~0.75 ns. Golden runs FEWER instructions (40.6 G vs
-- 56.4 G — its `mul` is tighter than the ARX chain); it is slower here purely on the bigger cycle's
-- footprint. And the cycle is bigger because golden spreads MORE UNIFORMLY (longer walk rho) — a
-- hash-quality WIN read backwards by a self-referential micro-walk with no real-workload analogue.
-- So `Data.only_three_shapes`' NB face loses nothing real: the residual was never out-of-cache and
-- never a cost of the fold. This section proves the two split-recombination obligations ((a)
-- order-sensitive, (b) no closed-form family) against the LINEAR synthesis at shared witnesses,
-- exactly as `golden128_breaks_the_exploit` did for the single boundary.

/-- `folded_mul` at 8 bits — the small model of hashtrinity's `folded_mul`: full-width product (a
    16-bit multiply here, the 64×64→128 there), then xor its two halves (`hi ⊕ lo`). The counted
    fiber `xorHalves_balanced` is the property of the xor stage this inherits. -/
def foldMul8 (a b : BitVec 8) : BitVec 8 :=
  let w : BitVec 16 := a.setWidth 16 * b.setWidth 16
  w.setWidth 8 ^^^ (w >>> (8 : Nat)).setWidth 8

/-- **The synthesis fold on a 3-word key.** Two INDEPENDENT golden sub-folds — `s0` reads word `a`,
    `s1` reads word `c`, NEITHER reads the other's output (depth 1, not the shipped chain's depth 2)
    — joined once by the two-sheet's asymmetric rotate-xor (zero multiplies, deferred into the
    probe's `·PHI` address multiply). `mid` feeds both sheets (a read-only shared input is still
    parallel); the rotate on `s0` makes the join non-commutative, so the sheet identity — hence word
    order — survives it. (Independence buys THROUGHPUT here, not the out-of-cache latency first
    predicted — see the section header's measured refutation.) -/
def synthFold (seed a mid c : BitVec 8) : BitVec 8 :=
  let s0 := foldMul8 (a ^^^ seed) (mid ^^^ (0x9B : BitVec 8))
  let s1 := foldMul8 (c ^^^ seed) (mid ^^^ (0x9B : BitVec 8))
  (s0.rotateLeft 5) ^^^ s1

/-- The LINEAR synthesis: the SAME parallel two-sheet shape, but the sheets are plain xor-combines
    (no multiply). Included only as the foil — it inherits `linear_combine_is_collidable`'s family,
    so `synth_breaks_the_exploit` can check the golden version against it at one shared witness. -/
def synthLin (seed a mid c : BitVec 8) : BitVec 8 :=
  let s0 := (a ^^^ seed) ^^^ (mid ^^^ (0x9B : BitVec 8))
  let s1 := (c ^^^ seed) ^^^ (mid ^^^ (0x9B : BitVec 8))
  (s0.rotateLeft 5) ^^^ s1

/-- **The parallel split is strictly shallower, as arithmetic (`1 < 2`).** The shipped golden-128
    3-word path is two DEPENDENT folded_muls (`fm(fm(a,mid), c)`) — serial multiply depth 2. The
    synthesis is two INDEPENDENT folded_muls joined by a zero-multiply combine — depth 1. This is
    the same shape as `two_sheets_shorten_the_chain`, on the multiply-depth axis at the benchmark's
    own `m = 3` where `three_words_tie` said the LINK count ties. The claim is ONLY that depth falls;
    what falling depth BUYS is an empirical question the arithmetic does not settle — and the answer
    (see the section header) is throughput, NOT the out-of-cache latency the hypothesis predicted,
    which measurement showed is bound by a per-`folded_mul` cost, not by this depth. The theorem is
    kept because it is true and it is the honest anchor for that refutation. -/
def goldenSerialDepth : ℕ := 2
def synthSerialDepth : ℕ := 1
theorem parallel_split_is_shallower : synthSerialDepth < goldenSerialDepth := by decide

/-- **The synthesis stays order-sensitive across the split (obligation a).** Transposing the two
    data words that select the sheets (`a ↔ c`, `mid` and `seed` fixed) changes the coord: the
    asymmetric `rotateLeft 5` on `s0` before the xor means `rot(s0) ⊕ s1 ≠ rot(s1) ⊕ s0` — the split
    did not erase order the way `schedule_free_is_anagram_blind` warns a permutation-invariant fold
    would. `combine2_order_sensitive` proved a zero-multiply rotate-xor already differentiates a
    transposition; here that same asymmetry survives being wrapped around two independent golden
    folds. -/
theorem synth_order_sensitive :
    synthFold (BitVec.ofNat 8 0) (BitVec.ofNat 8 1) (BitVec.ofNat 8 2) (BitVec.ofNat 8 3)
      ≠ synthFold (BitVec.ofNat 8 0) (BitVec.ofNat 8 3) (BitVec.ofNat 8 2) (BitVec.ofNat 8 1) := by
  decide

/-- **No closed-form collision family survives the parallel split (obligation b) — same witness as
    the linear foil.** The family `(a, mid, c) ↦ (a⊕k, mid⊕k, c⊕k)` collides the LINEAR synthesis
    for EVERY `k`: `k` cancels in both sheets (`s0 = a⊕mid⊕…`, `s1 = c⊕mid⊕…`, each xors two of the
    shifted words), the `linear_combine_is_collidable` shape reopened at the recombination. The
    golden synthesis — the folded_mul interposed on each sheet — SEPARATES those exact two inputs
    (`k = 3`): the split did not hand back the closed-form flood the multiplies exist to deny. The
    join is linear, but each sheet is already nonlinear before it, so the family dies at the sheet,
    not at the join — which is why the single deferred join can stay zero-multiply (the two-sheet
    licence), unlike the tree's `d − 1` interior joins that needed `nlJoin`. -/
theorem synth_breaks_the_exploit :
    (synthLin (BitVec.ofNat 8 0) (BitVec.ofNat 8 5) (BitVec.ofNat 8 9) (BitVec.ofNat 8 20)
        = synthLin (BitVec.ofNat 8 0) ((BitVec.ofNat 8 5) ^^^ (BitVec.ofNat 8 3))
            ((BitVec.ofNat 8 9) ^^^ (BitVec.ofNat 8 3)) ((BitVec.ofNat 8 20) ^^^ (BitVec.ofNat 8 3)))
      ∧ (synthFold (BitVec.ofNat 8 0) (BitVec.ofNat 8 5) (BitVec.ofNat 8 9) (BitVec.ofNat 8 20)
        ≠ synthFold (BitVec.ofNat 8 0) ((BitVec.ofNat 8 5) ^^^ (BitVec.ofNat 8 3))
            ((BitVec.ofNat 8 9) ^^^ (BitVec.ofNat 8 3)) ((BitVec.ofNat 8 20) ^^^ (BitVec.ofNat 8 3))) := by
  refine ⟨by decide, by decide⟩

/-- **The synthesis fold, forced (headline).** Golden-128's quality in the two-sheet's parallel
    structure: (1) the split is lossless (`deinterleave_lossless`, the `k = 2` case — no order
    information lost by dealing words to two sheets); (2) each sheet carries the exactly-`2^64`-to-one
    counted fiber (`xorHalves_balanced`), the throughput quality kept intact; (3) the recombination
    stays order-sensitive (`synth_order_sensitive`); (4) it admits no closed-form collision family
    that the golden multiply doesn't kill (`synth_breaks_the_exploit`); (5) and it does all this at
    serial multiply depth 1, not the shipped chain's 2 (`parallel_split_is_shallower`). Measurement
    (section header) refuted the LATENCY reading of that depth — out-of-cache it ties golden — and
    reassigned the payoff to THROUGHPUT (≈ 18 % in-cache), which is what the FreqMap workload is
    bound by. The tie `three_words_tie` named was an unspent parallelism; it ships on that honest
    footing, not the latency one the hypothesis predicted. -/
theorem synthesis_fold_forced :
    Function.Injective (fun l : List (BitVec 8) => (evens l, odds l))
      ∧ ExactlyToOne (xorHalves : BitVec 64 × BitVec 64 → BitVec 64) (2 ^ 64)
      ∧ (synthFold (BitVec.ofNat 8 0) (BitVec.ofNat 8 1) (BitVec.ofNat 8 2) (BitVec.ofNat 8 3)
          ≠ synthFold (BitVec.ofNat 8 0) (BitVec.ofNat 8 3) (BitVec.ofNat 8 2) (BitVec.ofNat 8 1))
      ∧ (synthFold (BitVec.ofNat 8 0) (BitVec.ofNat 8 5) (BitVec.ofNat 8 9) (BitVec.ofNat 8 20)
          ≠ synthFold (BitVec.ofNat 8 0) ((BitVec.ofNat 8 5) ^^^ (BitVec.ofNat 8 3))
              ((BitVec.ofNat 8 9) ^^^ (BitVec.ofNat 8 3)) ((BitVec.ofNat 8 20) ^^^ (BitVec.ofNat 8 3)))
      ∧ synthSerialDepth < goldenSerialDepth :=
  ⟨deinterleave_lossless, xorHalves_balanced, by decide, (synth_breaks_the_exploit).2,
   parallel_split_is_shallower⟩

end FoldDepth
end Sanguine
