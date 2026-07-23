import HashTrinity.RadixDescent
import Mathlib.Tactic

/-!
# The Group Probe — SwissTable's three bare assertions, proved; and the top-window blindness
@name Sixteen Boxes at a Glance, and Why the Glance Is Legal
@child A fast table checks sixteen boxes in one glance, stops the moment it sees an empty box, and
  keeps walking past crossed-out boxes. The designers found these rules by trying things. We prove
  all three: when the glance is allowed to be sloppy, why an empty box really does mean "not here,"
  and why a crossed-out box must NOT mean "not here."
@scientist SwissTable's design note asserts three load-bearing behaviours with no justification:
  (1) SSE-winnow 16 candidates cheaply, (2) "an empty element [stops] probing", (3) "a deleted
  element does not cease probing". Each is a theorem: (1) a candidate filter with no false
  negatives composed with an exact confirm stays exact (`winnow_exact` — the licence for SWAR
  filters whose borrow contamination gives false positives only); (2) under first-fit placement
  and monotone occupancy the probe cannot stop strictly before the key's group
  (`stop_not_before_placement`); (3) drop monotonicity (a deletion) and the early stop misses a
  placed key (`deletion_breaks_the_stop`) — the DELETED ≠ EMPTY third control state is forced,
  the ternary decision again. Additionally: any top-window tag is a FUNCTION of the home address
  (`top_window_is_home_determined`) — blind exactly where the probe starts — while the low window
  is exactly balanced within every home fiber (`home_and_tag_jointly_balanced`), so the tag must
  be a window DISJOINT from the address windows, the `digit1` prescription
  (`SpinorReadout.concrete_spinor_depth_two`) read at the other end of the word.
@engineer `winnow_exact` (SWAR licence), `stop_not_before_placement`/`deletion_breaks_the_stop`
  (the empty/deleted asymmetry), `tagWindow`/`mod_fiber_card`/`low_window_balanced` (fp mass
  exactly `2^{−t}`), `top_window_is_home_determined` (the home-band blindness this file corrects),
  `home_and_tag_jointly_balanced` (the fix is exact). Consumed by hashtrinity's `FreqLine`.

The group probe is the Null cell's two-flaw readout (`NullReadout.one_flaw_is_blind` /
`readout_injective`, operationally `SpinorReadout.resolve₂`) run on `w` slots per glance instead
of one — the glance itself is the OR-face reduce the corpus already owns
(`SimtSelect.present_iff_movemask`, schedule-free by `movemask_schedule_free`). What was missing,
and what SwissTable's designers assert bare, is the probe's CONTROL FLOW: when may the glance be
sloppy, when may it stop, and what the coarse flaw must be a window OF. This file closes those
three, and names the drift it corrects: the previous control (`GoldenRouting.band`) read the TOP
of the fold — a function of the home address (`top_window_is_home_determined`), hence carrying
zero information precisely at the home group, where most of a probe's work happens.
-/

namespace Sanguine
namespace GroupProbe

open Finset

-- ═══════════════════════════════════════════════════════════════════
-- THE WINNOW LICENCE — a no-false-negative filter + exact confirm = exact
-- ═══════════════════════════════════════════════════════════════════

/-- **The winnow licence.** A candidate filter over a group of `w` stored states that never
    misses a true match (`hnfn`: no false negatives; false POSITIVES are unrestricted), composed
    with the exact confirm on its candidates, decides group membership exactly. This is
    `resolve₂`'s shape on a group: flaw one may be lossy in ANY direction that keeps its rejects
    sound. It is the licence for SWAR nibble filters, whose cross-lane borrows produce spurious
    candidates but never suppress a real one — and for SwissTable's `_mm_cmpeq_epi8` winnow,
    which is exact per-lane (the degenerate case). -/
theorem winnow_exact {w : ℕ} {σ : Type} (stored : Fin w → σ) (q : σ)
    (cand : Fin w → Bool) (hnfn : ∀ i, stored i = q → cand i = true) :
    (∃ i, cand i = true ∧ stored i = q) ↔ (∃ i, stored i = q) :=
  ⟨fun ⟨i, _, h⟩ => ⟨i, h⟩, fun ⟨i, h⟩ => ⟨i, hnfn i h, h⟩⟩

-- ═══════════════════════════════════════════════════════════════════
-- THE STOP — an empty group is a sound miss; a deletion breaks the stop
-- ═══════════════════════════════════════════════════════════════════
-- The abstract table: a key's probe visits the groups `chain 0, chain 1, …` (in hashtrinity, the
-- PHI-descent read at group granularity — `group_descent_dichotomy` below; NOT a bare
-- instantiation of `chain_separates_within_radix`, whose `W = b·D` hypothesis the shipped
-- `gbits = bits−4` window fails whenever `gbits ∤ 64`). FIRST-FIT placement: the key was inserted
-- into `chain j` because every
-- earlier `chain i`, `i < j`, was full at insert time. MONOTONE occupancy: no deletion, so a
-- group once full stays full. Those two hypotheses are exactly what "an empty element stops
-- probing" needs — and the second is exactly what a deletion destroys.

/-- **The probe cannot stop before the key (the empty-stop is sound).** Under first-fit placement
    (`hfirstfit`: every group before the key's was full at insert time) and monotone occupancy
    (`hmono`: full stays full — no deletion), any group that is not full NOW lies at or beyond
    the key's group. So a probe that stops at the first non-full group has already glanced at
    every group the key could occupy: the early stop never misses a present key. This is
    SwissTable's "an empty element [stops probing]", proved. -/
theorem stop_not_before_placement {G : Type} (chain : ℕ → G)
    (fullAtInsert fullNow : G → Prop)
    (hmono : ∀ g, fullAtInsert g → fullNow g)
    (j : ℕ) (hfirstfit : ∀ i < j, fullAtInsert (chain i))
    (s : ℕ) (hstop : ¬ fullNow (chain s)) : j ≤ s := by
  by_contra h
  exact hstop (hmono _ (hfirstfit s (by omega)))

/-- **A deletion breaks the stop (why "a deleted element does not cease probing").** Drop the
    monotonicity hypothesis — one deletion re-opens a group that was full at insert time — and
    the conclusion fails: the key sits at `chain 1` (placed there because `chain 0` was full),
    the deletion empties `chain 0`, and the probe stops at `s = 0 < 1`, missing a present key.
    So a table that deletes must either mark the vacated slot with a third state that does NOT
    stop the probe — SwissTable's DELETED tombstone, its {empty, deleted, full} forced to be
    ternary, the trinity's decision again — or repair fullness on delete. The asymmetry between
    empty and deleted is not a design taste; it is exactly the monotonicity hypothesis of
    `stop_not_before_placement`. -/
theorem deletion_breaks_the_stop :
    ∃ (G : Type) (chain : ℕ → G) (fullAtInsert fullNow : G → Prop) (j s : ℕ),
      (∀ i < j, fullAtInsert (chain i)) ∧ ¬ fullNow (chain s) ∧ s < j :=
  ⟨Unit, fun _ => (), fun _ => True, fun _ => False, 1, 0,
   fun _ _ => trivial, not_false, Nat.zero_lt_one⟩

-- ═══════════════════════════════════════════════════════════════════
-- THE TAG WINDOW — the low bits of the fold: balanced, and NOT home-determined
-- ═══════════════════════════════════════════════════════════════════
-- The coarse flaw must carry information the address does not already carry. `digit1`
-- (`RadixDescent`) prescribes the window BENEATH the address window; the implementation reads
-- the mirror end — the LOW `t` bits of the fold, `tagWindow` — disjoint from every address
-- window the shallow descent consumes. The two theorems below are the two halves of "the tag is
-- the frequency's own residual, not a fingerprint": its false-positive mass is exactly `2^{−t}`
-- (`low_window_balanced` — a fiber count, no independence assumption), and it stays exactly
-- balanced WITHIN each home fiber (`home_and_tag_jointly_balanced`) — where a top-window tag is
-- constant (`top_window_is_home_determined`).

/-- **The tag window.** The low `t` bits of the fold `c·PHI` — the coarse end of the residual
    (`SeedSizing.residual` is the low `W−b` bits; this is its bottom `t`). The stored control is
    a prefix of the Seed itself, not an added fingerprint. -/
def tagWindow {W : ℕ} (t : ℕ) (PHI : (ZMod (2 ^ W))ˣ) (c : ZMod (2 ^ W)) : ℕ :=
  (c * (PHI : ZMod (2 ^ W))).val % 2 ^ t

theorem tagWindow_lt {W t : ℕ} (PHI : (ZMod (2 ^ W))ˣ) (c : ZMod (2 ^ W)) :
    tagWindow t PHI c < 2 ^ t :=
  Nat.mod_lt _ (by positivity)

/-- The mod-`2^t` fiber over `[0, 2^W)` is exactly `2^(W−t)`-to-one — the residue class
    `{s, s+2^t, s+2·2^t, …}`. The low-window twin of `RadixDescent.trunc_fiber_card`. -/
theorem mod_fiber_card {W t s : ℕ} (ht : t ≤ W) (hs : s < 2 ^ t) :
    ((range (2 ^ W)).filter (fun v => v % 2 ^ t = s)).card = 2 ^ (W - t) := by
  have ht0 : 0 < 2 ^ t := pow_pos (by norm_num) _
  have hpow : 2 ^ (W - t) * 2 ^ t = 2 ^ W := by rw [← pow_add]; congr 1; omega
  have hset : (range (2 ^ W)).filter (fun v => v % 2 ^ t = s)
      = (range (2 ^ (W - t))).image (fun k => s + k * 2 ^ t) := by
    ext v
    simp only [mem_filter, mem_range, mem_image]
    constructor
    · rintro ⟨hv, hm⟩
      refine ⟨v / 2 ^ t, (Nat.div_lt_iff_lt_mul ht0).mpr (by rw [hpow]; exact hv), ?_⟩
      conv_rhs => rw [← Nat.mod_add_div v (2 ^ t)]
      rw [hm]; ring
    · rintro ⟨k, hk, rfl⟩
      have h1 : (k + 1) * 2 ^ t ≤ 2 ^ W := by
        calc (k + 1) * 2 ^ t ≤ 2 ^ (W - t) * 2 ^ t := Nat.mul_le_mul_right _ hk
          _ = 2 ^ W := hpow
      have h2 : (k + 1) * 2 ^ t = k * 2 ^ t + 2 ^ t := by ring
      exact ⟨by linarith,
        by rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hs]⟩
  rw [hset,
    Finset.card_image_of_injective _
      (fun a b h => Nat.eq_of_mul_eq_mul_right ht0 (Nat.add_left_cancel h)),
    Finset.card_range]

/-- **The tag's false-positive mass is exactly `2^{−t}` (no independence assumption).** Every tag
    value `s < 2^t` is taken by exactly `2^(W−t)` coordinates — the fold is a unit multiply, so
    the low window is perfectly balanced, the twin of `RadixDescent.home_balanced` at the other
    end of the word. The tag's width `t` is therefore a RATE dial with an exactly-known
    distortion (the confirm mass), the `F = D + λR` trade of `Seed` §8 — where SwissTable's
    `t = 7` is a byte minus a presence bit, an unproven point on the same dial. -/
theorem low_window_balanced {W t : ℕ} (ht : t ≤ W) (PHI : (ZMod (2 ^ W))ˣ) {s : ℕ}
    (hs : s < 2 ^ t) :
    (univ.filter (fun c : ZMod (2 ^ W) => tagWindow t PHI c = s)).card = 2 ^ (W - t) := by
  haveI : NeZero (2 ^ W) := ⟨by positivity⟩
  rw [← mod_fiber_card ht hs]
  apply Finset.card_bij (fun c _ => (c * (PHI : ZMod (2 ^ W))).val)
  · intro c hc
    rw [mem_filter] at hc ⊢
    exact ⟨mem_range.mpr (ZMod.val_lt _), hc.2⟩
  · intro c₁ _ c₂ _ heq
    exact RadixDescent.fold_injective PHI (ZMod.val_injective _ heq)
  · intro v hv
    rw [mem_filter, mem_range] at hv
    refine ⟨(v : ZMod (2 ^ W)) * (↑PHI⁻¹ : ZMod (2 ^ W)), ?_, ?_⟩
    · rw [mem_filter]
      refine ⟨mem_univ _, ?_⟩
      show ((v : ZMod (2 ^ W)) * (↑PHI⁻¹) * (PHI : ZMod (2 ^ W))).val % 2 ^ t = s
      rw [mul_assoc, ← Units.val_mul, inv_mul_cancel, Units.val_one, mul_one,
          ZMod.val_natCast_of_lt hv.1]
      exact hv.2
    · show ((v : ZMod (2 ^ W)) * (↑PHI⁻¹) * (PHI : ZMod (2 ^ W))).val = v
      rw [mul_assoc, ← Units.val_mul, inv_mul_cancel, Units.val_one, mul_one,
          ZMod.val_natCast_of_lt hv.1]

-- ═══════════════════════════════════════════════════════════════════
-- THE BLINDNESS THEOREM — a top-window tag is a function of the home address
-- ═══════════════════════════════════════════════════════════════════

/-- **A top-window tag is determined by the home address (the blindness).** Any tag read as a
    top window of the fold (`homeSlot t`, `t ≤ b`) is a pure function — a further truncation —
    of the `b`-bit home address: `homeSlot t = homeSlot b / 2^(b−t)`. Two coordinates sharing a
    home share the tag ALWAYS, so at the home group — the probe's first and hottest stop — such
    a control rejects nothing: flaw one carries zero information beyond the address it is
    supposed to refine. This is the drift `GoldenRouting.band` carried (its `⌊val·3/2^W⌋` is the
    top-window read at ternary scaling, inheriting the same failure up to band-boundary mass);
    the corpus's own prescription was always the DISJOINT window — `digit1` beneath the address
    (`SpinorReadout.concrete_spinor_depth_two`), or `tagWindow` at the low end. -/
theorem top_window_is_home_determined {W t b : ℕ} (htb : t ≤ b) (hb : b ≤ W)
    (PHI : (ZMod (2 ^ W))ˣ) (c : ZMod (2 ^ W)) :
    RadixDescent.homeSlot t PHI c = RadixDescent.homeSlot b PHI c / 2 ^ (b - t) := by
  unfold RadixDescent.homeSlot
  rw [Nat.div_div_eq_div_mul, ← pow_add]
  congr 2
  omega

/-- **The low window is exactly balanced within every home fiber (the fix is exact).** Among the
    coordinates sharing a home `s`, every tag value `r < 2^t` appears exactly `2^(W−b−t)` times
    (`t ≤ W−b`: the tag fits under the address). So where the top-window tag is constant
    (`top_window_is_home_determined`), the low-window tag partitions the home fiber perfectly —
    the joint `(address, tag)` balance, the group-probe twin of
    `ProbabilisticBounds.top_pair_fiber_card`. -/
theorem home_and_tag_jointly_balanced {W t b : ℕ} (htb : t + b ≤ W) (PHI : (ZMod (2 ^ W))ˣ)
    {s r : ℕ} (hs : s < 2 ^ b) (hr : r < 2 ^ t) :
    (univ.filter (fun c : ZMod (2 ^ W) =>
        RadixDescent.homeSlot b PHI c = s ∧ tagWindow t PHI c = r)).card
      = 2 ^ (W - b - t) := by
  haveI : NeZero (2 ^ W) := ⟨by positivity⟩
  -- count the val-fibers: v/2^(W−b) = s ∧ v % 2^t = r over v < 2^W. Decompose v = u·2^t + r:
  -- the joint fiber is the image of the top-window fiber {u < 2^(W−t) | u/2^(W−t−b) = s}
  -- (`trunc_fiber_card` one level up) under u ↦ u·2^t + r.
  have hvcard : ((range (2 ^ W)).filter
      (fun v => v / 2 ^ (W - b) = s ∧ v % 2 ^ t = r)).card = 2 ^ (W - b - t) := by
    have ht0 : 0 < 2 ^ t := pow_pos (by norm_num) _
    have hpowW : 2 ^ (W - t) * 2 ^ t = 2 ^ W := by rw [← pow_add]; congr 1; omega
    have hpowM : 2 ^ t * 2 ^ (W - t - b) = 2 ^ (W - b) := by rw [← pow_add]; congr 1; omega
    have hset : (range (2 ^ W)).filter (fun v => v / 2 ^ (W - b) = s ∧ v % 2 ^ t = r)
        = ((range (2 ^ (W - t))).filter (fun u => u / 2 ^ (W - t - b) = s)).image
            (fun u => u * 2 ^ t + r) := by
      ext v
      simp only [mem_filter, mem_range, mem_image]
      constructor
      · rintro ⟨hv, hq, hr'⟩
        refine ⟨v / 2 ^ t, ⟨(Nat.div_lt_iff_lt_mul ht0).mpr (by rw [hpowW]; exact hv), ?_⟩, ?_⟩
        · rw [Nat.div_div_eq_div_mul, hpowM]; exact hq
        · conv_rhs => rw [← Nat.mod_add_div v (2 ^ t)]
          rw [hr']; ring
      · rintro ⟨u, ⟨hu, hq⟩, rfl⟩
        have hb1 : (u * 2 ^ t + r) / 2 ^ t = u := by
          rw [add_comm, Nat.add_mul_div_right _ _ ht0, Nat.div_eq_of_lt hr, zero_add]
        have h1 : (u + 1) * 2 ^ t ≤ 2 ^ W := by
          calc (u + 1) * 2 ^ t ≤ 2 ^ (W - t) * 2 ^ t := Nat.mul_le_mul_right _ hu
            _ = 2 ^ W := hpowW
        have h2 : (u + 1) * 2 ^ t = u * 2 ^ t + 2 ^ t := by ring
        refine ⟨by linarith, ?_, ?_⟩
        · rw [← hpowM, ← Nat.div_div_eq_div_mul, hb1]; exact hq
        · rw [add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hr]
    rw [hset,
      Finset.card_image_of_injective _
        (fun a b h => Nat.eq_of_mul_eq_mul_right ht0 (Nat.add_right_cancel h))]
    have hcard := RadixDescent.trunc_fiber_card (W := W - t) (b := b) (s := s) (by omega) hs
    rw [hcard]
    congr 1
    omega
  -- transport along the fold bijection c ↦ (c·PHI).val, as in `home_balanced`
  rw [← hvcard]
  apply Finset.card_bij (fun c _ => (c * (PHI : ZMod (2 ^ W))).val)
  · intro c hc
    rw [mem_filter] at hc ⊢
    exact ⟨mem_range.mpr (ZMod.val_lt _), hc.2⟩
  · intro c₁ _ c₂ _ heq
    exact RadixDescent.fold_injective PHI (ZMod.val_injective _ heq)
  · intro v hv
    rw [mem_filter, mem_range] at hv
    refine ⟨(v : ZMod (2 ^ W)) * (↑PHI⁻¹ : ZMod (2 ^ W)), ?_, ?_⟩
    · rw [mem_filter]
      refine ⟨mem_univ _, ?_⟩
      show ((v : ZMod (2 ^ W)) * (↑PHI⁻¹) * (PHI : ZMod (2 ^ W))).val / 2 ^ (W - b) = s
          ∧ ((v : ZMod (2 ^ W)) * (↑PHI⁻¹) * (PHI : ZMod (2 ^ W))).val % 2 ^ t = r
      rw [mul_assoc, ← Units.val_mul, inv_mul_cancel, Units.val_one, mul_one,
          ZMod.val_natCast_of_lt hv.1]
      exact hv.2
    · show ((v : ZMod (2 ^ W)) * (↑PHI⁻¹) * (PHI : ZMod (2 ^ W))).val = v
      rw [mul_assoc, ← Units.val_mul, inv_mul_cancel, Units.val_one, mul_one,
          ZMod.val_natCast_of_lt hv.1]

-- ═══════════════════════════════════════════════════════════════════
-- THE HEADLINE
-- ═══════════════════════════════════════════════════════════════════

/-- **The group probe, forced (headline).** SwissTable's empirically-found lookup is, part by
    part, a theorem:

    1. **the glance** — winnowing `w` lanes at once is the OR-face reduce
       (`SimtSelect.present_iff_movemask`, schedule-free), and it may run on a sloppy filter:
       no false negatives + exact confirm = exact (`winnow_exact`);
    2. **the stop** — under first-fit placement and monotone occupancy, a probe stopping at the
       first non-full group never misses a present key (`stop_not_before_placement`); one
       deletion voids the licence (`deletion_breaks_the_stop`) — hence DELETED ≠ EMPTY, the
       ternary control decision, forced;
    3. **the tag** — the coarse flaw must be a window disjoint from the address: a top window is
       home-determined and blind at the home group (`top_window_is_home_determined`); the low
       window has exact false-positive mass `2^{−t}` globally (`low_window_balanced`) and within
       every home fiber (`home_and_tag_jointly_balanced`) — the width `t` is the `F = D + λR`
       rate dial, exactly priced, where SwissTable's 7 is a byte minus a bit.

    The two-flaw readout is the Null cell's (`golden_control_is_the_first_flaw`); this file is
    its group-granular control flow. What SwissTable found by trial and error is here derived —
    and corrected: the tag reads the residual's low end, not a fragment of the address it would
    only repeat. -/
theorem group_probe_forced {W t b : ℕ} (htb : t + b ≤ W)
    (PHI : (ZMod (2 ^ W))ˣ) {s r : ℕ} (hs : s < 2 ^ b) (hr : r < 2 ^ t) :
    (∀ {w : ℕ} {σ : Type} (stored : Fin w → σ) (q : σ) (cand : Fin w → Bool),
        (∀ i, stored i = q → cand i = true) →
        ((∃ i, cand i = true ∧ stored i = q) ↔ (∃ i, stored i = q)))
      ∧ (∀ {G : Type} (chain : ℕ → G) (fullAtInsert fullNow : G → Prop),
          (∀ g, fullAtInsert g → fullNow g) →
          ∀ j, (∀ i < j, fullAtInsert (chain i)) →
          ∀ s', ¬ fullNow (chain s') → j ≤ s')
      ∧ (univ.filter (fun c : ZMod (2 ^ W) =>
            RadixDescent.homeSlot b PHI c = s ∧ tagWindow t PHI c = r)).card
          = 2 ^ (W - b - t) :=
  ⟨fun stored q cand hnfn => winnow_exact stored q cand hnfn,
   fun chain fAI fN hmono j hff s' hstop =>
     stop_not_before_placement chain fAI fN hmono j hff s' hstop,
   home_and_tag_jointly_balanced htb PHI hs hr⟩

-- ═══════════════════════════════════════════════════════════════════
-- THE CONTROL CELL — one byte = the Null flag + the coarse flaw, disjoint by construction
-- ═══════════════════════════════════════════════════════════════════
-- The shipped control byte is `EMPTY = 0x80` (flag bit set, residual zero) and a full lane's
-- 7-bit tag (flag bit clear). Three engineering claims ride on this encoding and are proved
-- here: the sentinel can never collide with a tag, the sign-bit readout (`_mm_movemask_epi8`
-- with NO compare) reads emptiness exactly, and `t = 7` is the byte's own maximum — the false-
-- positive mass `2^{−t}` (`low_window_balanced`) is minimized, not tuned.

/-- The empty-lane sentinel: the one byte with the flag bit set and zero residual, `2^t`. -/
def sentinelByte (t : ℕ) : ℕ := 2 ^ t

/-- **The sentinel is not a tag.** Every tag is `< 2^t` (`tagWindow_lt`), the sentinel is `2^t`:
    no full lane can ever read as empty, and no empty lane can ever match a tag compare. The
    false-stop and false-candidate classes are closed by the encoding, not by a check. -/
theorem sentinel_never_a_tag {W t : ℕ} (PHI : (ZMod (2 ^ W))ˣ) (c : ZMod (2 ^ W)) :
    tagWindow t PHI c ≠ sentinelByte t :=
  Nat.ne_of_lt (tagWindow_lt PHI c)

/-- **The flag bit reads emptiness exactly (the one-op empty mask).** Bit `t` of the sentinel is
    set; bit `t` of every tag is clear. So the sign-bit mask over a group of control bytes IS the
    empty mask — one `movemask`, no compare. The byte is the Null cell in eight bits: bit `t` the
    Being/Non-Being flag, bits `0..t−1` the coarse flaw, read by two disjoint projections. -/
theorem flag_bit_reads_emptiness {t : ℕ} :
    (sentinelByte t).testBit t = true ∧ ∀ s < 2 ^ t, s.testBit t = false :=
  ⟨Nat.testBit_two_pow_self, fun _ hs => Nat.testBit_eq_false_of_lt hs⟩

/-- **`t = B − 1` is the byte's maximum, hence the minimum false-positive mass.** A `B`-bit
    control cell spends one bit on the Null flag, so the tag width is at most `B − 1`; among all
    admissible widths the fiber `2^(W−t)` (`low_window_balanced`) is smallest at `t = B − 1`.
    SwissTable's 7 is not an empirical constant: it is `8 − 1`. -/
theorem tag_width_is_maximal {W B : ℕ} :
    ∀ t ≤ B - 1, 2 ^ (W - (B - 1)) ≤ 2 ^ (W - t) :=
  fun _ ht => Nat.pow_le_pow_right (by norm_num) (by omega)

-- ═══════════════════════════════════════════════════════════════════
-- THE IN-BAND SENTINEL — the slot's own Null value, and what reserving it costs, exactly
-- ═══════════════════════════════════════════════════════════════════
-- The slot word must also represent Non-Being in-band (`slots[i].0 == EMPTY ⟺ empty`, the
-- liveness test Drop/Clone/grow read). Reserving `M−1` (EMPTY) and `M−2` (the regen tombstone)
-- forces live frequencies through `min c (M−3)` — one `cmp`+`cmov`, no branch. The clamp's whole
-- distortion is counted here: identity below the top, a single 3-point fiber at the top.

/-- The branchless sentinel clamp: `min c (M−3)`, dodging EMPTY `= M−1` and the tombstone `M−2`. -/
def clamp (M c : ℕ) : ℕ := min c (M - 3)

/-- The clamp never produces either reserved sentinel — a clamped frequency is always live. -/
theorem clamp_avoids_sentinels {M : ℕ} (hM : 3 ≤ M) (c : ℕ) :
    clamp M c ≠ M - 1 ∧ clamp M c ≠ M - 2 := by
  have h : clamp M c ≤ M - 3 := min_le_right _ _
  omega

/-- **The clamp is the identity below the top point.** Distinct frequencies below `M−3` stay
    distinct: the clamp adds no collision anywhere the fold's own mass lives. -/
theorem clamp_injective_below {M c c' : ℕ} (hc : c < M - 3) (hc' : c' < M - 3)
    (h : clamp M c = clamp M c') : c = c' := by
  rwa [clamp, clamp, min_eq_left (Nat.le_of_lt hc), min_eq_left (Nat.le_of_lt hc')] at h

/-- **The whole distortion is one 3-point fiber.** Exactly `{M−3, M−2, M−1}` land on `M−3`;
    every other fiber is a singleton (`clamp_injective_below`). For `M = 2^64` the added
    collision mass is `2/2^64` — the same order as the fold's own, and it buys the in-band
    Null readout for free. -/
theorem clamp_top_fiber {M : ℕ} (hM : 3 ≤ M) :
    ((Finset.range M).filter (fun c => clamp M c = M - 3)).card = 3 := by
  have hset : (Finset.range M).filter (fun c => clamp M c = M - 3)
      = Finset.Ico (M - 3) M := by
    ext c
    simp only [Finset.mem_filter, Finset.mem_range, Finset.mem_Ico, clamp, min_eq_right_iff]
    omega
  rw [hset, Nat.card_Ico]
  omega

-- ═══════════════════════════════════════════════════════════════════
-- THE LOAD INVERSION — a glance disqualifies a group, so probe work is occupancy over w
-- ═══════════════════════════════════════════════════════════════════
-- The old direct-slot probe paid one read per occupied slot crossed, so a SPARSE table was the
-- calibration. The glance pays one read per GROUP crossed — and every crossed group is full,
-- `w` occupied slots. The occupancy required per unit of probe work is amplified `w`-fold;
-- density stopped costing probe steps and started buying cache footprint. Dense won by theorem,
-- and the measurement (sparse 57/21 ns vs dense 48/11.5 ns at 4M) only confirmed it.

/-- A passed (full) group carries exactly `w` occupied slots — the glance's price, itemized. -/
theorem glance_pays_w_slots {G : Type} [DecidableEq G] (occ : G → ℕ) {w : ℕ}
    (S : Finset G) (hfull : ∀ g ∈ S, occ g = w) :
    ∑ g ∈ S, occ g = S.card * w := by
  rw [Finset.sum_congr rfl hfull, Finset.sum_const, smul_eq_mul]

/-- **The load inversion.** At total occupancy `∑ occ`, the distinct full groups number at most
    `⌊∑ occ / w⌋`: to make a probe cross `s` groups an adversary (or plain load) must supply
    `s·w` occupied slots where the slot probe needed `s`. Probe cost is paid per group, not per
    slot — the reason `with_capacity` went dense. -/
theorem full_groups_bounded_by_occupancy {G : Type} [Fintype G] [DecidableEq G]
    (occ : G → ℕ) {w : ℕ} (hw : 0 < w) (S : Finset G) (hfull : ∀ g ∈ S, occ g = w) :
    S.card ≤ (∑ g, occ g) / w := by
  rw [Nat.le_div_iff_mul_le hw]
  calc S.card * w = ∑ g ∈ S, occ g := (glance_pays_w_slots occ S hfull).symm
    _ ≤ ∑ g, occ g := Finset.sum_le_sum_of_subset (Finset.subset_univ S)

-- ═══════════════════════════════════════════════════════════════════
-- THE SHIPPED DESCENT — truncated digit walk + terminal sweep, closed honestly
-- ═══════════════════════════════════════════════════════════════════
-- `chain_separates_within_radix` needs `W = b·D` exactly; the shipped group window
-- `b = gbits = bits−4` does not divide 64 in general (the 4M table: `b = 19`, `F = ⌊64/19⌋ = 3`,
-- leaving `r = 7` bits unconsumed). The honest closure is a DICHOTOMY: two distinct folds either
-- separate within the `F` digit steps, or they agree on the whole consumed prefix — landing in
-- the same pile, whose size is exactly `2^r` (`pile_card`) and which the tag resolves outright
-- when `r ≤ t` (`pile_resolved_by_tag` — the 4M table has `r = 7 = t`: the walk and the tag
-- jointly consume the entire word). Proving this sequence also caught a shipped bug:
-- `zero_offset_duplicates` (the sweep's first step re-glanced the last digit's group).

/-- The `j`-th top-down window of the fold's consumed prefix: bits `[W−b(j+1), W−bj)` of `p` —
    exactly `(p >> (64 − gbits·(j+1))) & gmask` in the shipped `descend_group`. -/
def topDigit (b F W p j : ℕ) : ℕ :=
  RadixDescent.digit b (F - 1 - j) (p / 2 ^ (W - b * F))

/-- **The descent dichotomy (closure of the shipped `descend_group`).** Two distinct folds
    either differ at some digit step `j < F` — the walk separates them, flood immunity as before
    — or they agree on the entire consumed top `b·F` bits and differ only in the residual low
    `W − b·F`: the pile, exactly counted by `pile_card` and resolved by `pile_resolved_by_tag`
    or, always, by the exact confirm. No third case; no appeal to an inapplicable hypothesis. -/
theorem group_descent_dichotomy {b F W : ℕ} (hb : 0 < b) (hbF : b * F ≤ W)
    {p₁ p₂ : ℕ} (h1 : p₁ < 2 ^ W) (h2 : p₂ < 2 ^ W) (hne : p₁ ≠ p₂) :
    (∃ j < F, topDigit b F W p₁ j ≠ topDigit b F W p₂ j)
      ∨ (p₁ / 2 ^ (W - b * F) = p₂ / 2 ^ (W - b * F)
          ∧ p₁ % 2 ^ (W - b * F) ≠ p₂ % 2 ^ (W - b * F)) := by
  by_cases hq : p₁ / 2 ^ (W - b * F) = p₂ / 2 ^ (W - b * F)
  · refine Or.inr ⟨hq, fun hm => hne ?_⟩
    calc p₁ = 2 ^ (W - b * F) * (p₁ / 2 ^ (W - b * F)) + p₁ % 2 ^ (W - b * F) :=
          (Nat.div_add_mod _ _).symm
      _ = 2 ^ (W - b * F) * (p₂ / 2 ^ (W - b * F)) + p₂ % 2 ^ (W - b * F) := by rw [hq, hm]
      _ = p₂ := Nat.div_add_mod _ _
  · left
    have hd : 0 < 2 ^ (W - b * F) := by positivity
    have hq1 : p₁ / 2 ^ (W - b * F) < 2 ^ (b * F) := by
      rw [Nat.div_lt_iff_lt_mul hd, ← pow_add]
      have hWe : b * F + (W - b * F) = W := by omega
      rw [hWe]; exact h1
    have hq2 : p₂ / 2 ^ (W - b * F) < 2 ^ (b * F) := by
      rw [Nat.div_lt_iff_lt_mul hd, ← pow_add]
      have hWe : b * F + (W - b * F) = W := by omega
      rw [hWe]; exact h2
    obtain ⟨i, hiF, hnei⟩ := RadixDescent.digits_separate hb hq hq1 hq2
    refine ⟨F - 1 - i, by omega, ?_⟩
    unfold topDigit
    have hidx : F - 1 - (F - 1 - i) = i := by omega
    rw [hidx]
    exact hnei

/-- **The pile, exactly counted.** Folds agreeing on the consumed top `W − r` bits form classes
    of exactly `2^r` (here `r = W − b·F`, the residual the truncated walk never reads). For the
    shipped 4M table, `2^7 = 128` folds per class — bounded by the word, not by `n`; no chain
    grows with the table. -/
theorem pile_card {W r : ℕ} (hr : r ≤ W) {q : ℕ} (hq : q < 2 ^ (W - r)) :
    ((Finset.range (2 ^ W)).filter (fun p => p / 2 ^ r = q)).card = 2 ^ r := by
  have hd : 0 < 2 ^ r := by positivity
  have hset : (Finset.range (2 ^ W)).filter (fun p => p / 2 ^ r = q)
      = Finset.Ico (q * 2 ^ r) (q * 2 ^ r + 2 ^ r) := by
    ext c
    simp only [Finset.mem_filter, Finset.mem_range, Finset.mem_Ico]
    constructor
    · rintro ⟨_, hc⟩
      subst hc
      refine ⟨Nat.div_mul_le_self c (2 ^ r), ?_⟩
      calc c = 2 ^ r * (c / 2 ^ r) + c % 2 ^ r := (Nat.div_add_mod c (2 ^ r)).symm
        _ < 2 ^ r * (c / 2 ^ r) + 2 ^ r := Nat.add_lt_add_left (Nat.mod_lt c hd) _
        _ = c / 2 ^ r * 2 ^ r + 2 ^ r := by ring
    · rintro ⟨hlo, hhi⟩
      have hdiv : c / 2 ^ r = q :=
        Nat.div_eq_of_lt_le hlo (by calc c < q * 2 ^ r + 2 ^ r := hhi
                                      _ = (q + 1) * 2 ^ r := by ring)
      refine ⟨?_, hdiv⟩
      calc c < q * 2 ^ r + 2 ^ r := hhi
        _ = (q + 1) * 2 ^ r := by ring
        _ ≤ 2 ^ (W - r) * 2 ^ r := Nat.mul_le_mul_right _ (by omega)
        _ = 2 ^ W := by rw [← pow_add]; congr 1; omega
  rw [hset, Nat.card_Ico]
  omega

/-- **The tag resolves the pile (when the word is jointly consumed).** Same-pile folds differ
    only in the low `r` bits; when `r ≤ t` those bits are inside the tag window, so distinct
    pile members have distinct tags and the winnow separates them at the FIRST glance. The
    shipped 4M table has `r = 7 = t` exactly: descent digits + tag = the whole 64-bit word,
    nothing unread. (Tables where `r > t` fall back to the exact confirm — still correct by
    `winnow_exact`, just not glance-resolved.) -/
theorem pile_resolved_by_tag {t r : ℕ} (hrt : r ≤ t) {p₁ p₂ : ℕ}
    (hq : p₁ / 2 ^ r = p₂ / 2 ^ r) (htag : p₁ % 2 ^ t = p₂ % 2 ^ t) : p₁ = p₂ := by
  have hm : p₁ % 2 ^ r = p₂ % 2 ^ r := by
    rw [← Nat.mod_mod_of_dvd p₁ (pow_dvd_pow 2 hrt), ← Nat.mod_mod_of_dvd p₂ (pow_dvd_pow 2 hrt),
        htag]
  calc p₁ = 2 ^ r * (p₁ / 2 ^ r) + p₁ % 2 ^ r := (Nat.div_add_mod _ _).symm
    _ = 2 ^ r * (p₂ / 2 ^ r) + p₂ % 2 ^ r := by rw [hq, hm]
    _ = p₂ := Nat.div_add_mod _ _

/-- **The duplicate glance (the bug this file caught).** The pre-audit sweep offset was `j − F`,
    whose first value is 0: step `F` re-read step `F−1`'s group, `(base + 0) % 2^b = base` since
    every digit is already `< 2^b` (`digit_lt`). One wasted glance on every deep overflow. The
    fix is the `+1`; `sweep_period_no_repeat` is the licence that offsets `< 2^b` never repeat. -/
theorem zero_offset_duplicates {b F W p : ℕ} (hb : 0 < b) :
    (topDigit b F W p (F - 1) + 0) % 2 ^ b = topDigit b F W p (F - 1) := by
  rw [Nat.add_zero]
  exact Nat.mod_eq_of_lt (RadixDescent.digit_lt _ _ _ hb)

/-- **The sweep never repeats within a period.** Distinct offsets below the modulus land on
    distinct groups — a translated window is injective. With the `+1` fix the sweep's offsets
    are `1..2^b` shifted to `0..2^b−1` off `base+1`: every glance in a period is a new group. -/
theorem sweep_period_no_repeat {m base x y : ℕ} (hx : x < m) (hy : y < m)
    (h : (base + x) % m = (base + y) % m) : x = y := by
  have hc : x ≡ y [MOD m] := Nat.ModEq.add_left_cancel' base h
  simpa [Nat.ModEq, Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hy] using hc

-- ═══════════════════════════════════════════════════════════════════
-- THE FUSED CELL — the payload is a projection of the confirm's own cell
-- ═══════════════════════════════════════════════════════════════════
-- The out-of-cache hit win came from fusing `(frequency, value)` into one slot. The claim under
-- it: with the fused layout the payload is a FUNCTION of the cell the exact confirm already
-- loaded (one address per hit); with split arrays it is not a function of the confirm cell — a
-- second, independent load is information-theoretically required, not merely slower.

/-- **Fused: one read suffices.** The payload is a projection (`Prod.snd`) of the confirm's own
    cell — the depth-2 readout (`SpinorReadout.resolve₂`) ends at the cell it confirmed on. -/
theorem fused_payload_from_one_cell {σ V : Type} :
    ∃ read : σ × V → V, ∀ {n : ℕ} (cells : Fin n → σ × V) (i : Fin n),
      read (cells i) = (cells i).2 :=
  ⟨Prod.snd, fun _ _ => rfl⟩

/-- **Split: one read cannot suffice.** No reader of the confirm cell alone can emit the value:
    two tables agreeing on every coordinate but differing in a value defeat any such function.
    The second cache line of the split layout is forced, and it is exactly the line the fused
    layout deletes — the measured 33 → 30 ns at 4M. -/
theorem split_payload_needs_second_cell :
    ¬ ∃ read : Bool → Bool, ∀ (coords vals : Fin 1 → Bool) (i : Fin 1),
        read (coords i) = vals i := by
  rintro ⟨read, hread⟩
  exact Bool.noConfusion
    ((hread (fun _ => true) (fun _ => true) 0).symm.trans
      (hread (fun _ => true) (fun _ => false) 0))

end GroupProbe
end Sanguine
