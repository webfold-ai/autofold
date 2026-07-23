import Std.Data.HashMap

/-!
# Collapse core — `Seed`, the canonical-key primitive (pure)

The discrete face of the one collapse: a space is collapsed by a canonical key `key : α → κ`;
two items are equal iff their keys agree (`seedEq_correct`, the parity). The NATIVE primitive the
execution path uses for every floor/codec (CIC terms, levels, model weights). The Mathlib-backed
streaming law (the fold face, `foldKey` over a commutative monoid) lives in `Substrate.Collapse`
and re-imports this.

No `axiom`, no `sorry`, no `assume`. Only theorems.
-/

namespace Sanguine.Collapse

-- ═══════════════════════════════════════════════════════════════════
-- THE PRIMITIVE — `Seed`, one structure for every collapsible space
-- ═══════════════════════════════════════════════════════════════════

/-- **`Seed α κ` — the canonical key of a space.** `key x` is the representative (the
    floor / the `0`) of `x`'s equivalence class; two items are equivalent iff their keys
    agree. This is the ONLY per-space datum — everything below is generic over it. -/
structure Seed (α : Type) (κ : Type) where
  key : α → κ

variable {α κ : Type}

/-- **Equality via the seed** — identity on keys. The expensive operation reduced to the
    free one (the `==` short-circuit; the identity collapse, zero work). -/
def Seed.seedEq [BEq κ] (S : Seed α κ) (a b : α) : Bool := S.key a == S.key b

/-- **Soundness, stated once, general.** If the key is a *canonical* representative of the
    equivalence `R` (same key ⟺ related), then `seedEq` decides `R` exactly — the
    optimization is transparent, never wrong. To collapse a space you supply `key` and
    discharge `hcanon`; this theorem hands you correctness for free. (Kernel
    identity-class: `R = (· = ·)`, trivially canonical. Level class: `R = SemEq`,
    `levelDefEq` sound always (`levelDefEq_sound`) and complete — hence canonical — on the
    atom fragment (`levelDefEq_complete_atoms`; imax-over-param the open residue). Weight
    class: `R = weight-equivalence`.) -/
theorem Seed.seedEq_correct [BEq κ] [LawfulBEq κ] (S : Seed α κ) (R : α → α → Prop)
    (hcanon : ∀ a b, (S.key a = S.key b) ↔ R a b) (a b : α) :
    S.seedEq a b = true ↔ R a b := by
  simp only [Seed.seedEq, beq_iff_eq]; exact hcanon a b

/-- **The collapse, batched.** Map every item to its class key (= compute the floor once
    per class, since equal keys collapse in the `HashMap`) and report
    `(occurrences, distinctSeeds)`. The factor `occurrences / distinctSeeds` is how far `N`
    projects onto the seed — the `O(seed)`-vs-`O(N)` ratio the collapse buys. -/
def Seed.measure [BEq κ] [Hashable κ] [Repr κ] (S : Seed α κ) (xs : List α) : Nat × Nat :=
  let seeds := xs.foldl (fun (m : Std.HashMap κ Unit) x => m.insert (S.key x) ()) ∅
  (xs.length, seeds.size)


end Sanguine.Collapse
