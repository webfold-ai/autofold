/-
 * HashTrinity / Op -- the 12-op metal ISA, ported from `song/Song/ISA.lean` verbatim (same
 * constructors, same `binOp` semantics) so this package can ground boostfold's per-node ops in it
 * without a cross-repo Lake dependency (`song` and this package are separate Lake roots; the
 * algebra is small and self-contained, so it is vendored here rather than import-coupled, the same
 * choice this package already made for `Song/Foundation.lean`/`Song/Table.lean`).
 *
 * The compute alphabet is ONE trinity {throne, select, accum} -- the same {B, NB, B/U} as the data
 * merges -- each face opening to its own sub-trinity (3 core + 1 doorway). 3 x 4 = 12 ops, depth-2.
 * `song` proves two renderers off this SAME algebra: `Metal.Isa` (x86/ARM64/RISC-V native bytes,
 * `Op.lowerOn`) and `SimtIsa` (SPIR-V words, `Op.lowerOnSimt`) -- one algebra, two `fromTerm`
 * targets, never a backend fork. `BoostOps.lean` expresses boostfold's split test as `tCmp` and its
 * leaf/statistic accumulate as `aAdd`, over this same alphabet: the same two ops, a different fold.
 *
 * Pure Lean core, no Mathlib.
 -/

namespace HashTrinity.Op

/-- The three compute faces -- the trinity, same as the merges (`merge_is_the_only_freedom`). -/
inductive Face | throne | select | accum
deriving DecidableEq, BEq, Repr

/-- The 12 metal ops: each face's sub-trinity (3 core + 1 doorway). Verbatim from
    `song/Song/ISA.lean` -- same constructors, same order, same doorway assignment. -/
inductive Op
  | tMax | tMin | tUnit | tCmp     -- throne (B):  extremum / unit / compare(doorway)
  | sXor | sAnd | sOr  | sNot      -- select (NB): bit ops / complement(doorway)
  | aAdd | aMul | aDiv | aShift    -- accum (B/U): arithmetic / place(doorway)
deriving DecidableEq, BEq, Repr

def Op.all : List Op :=
  [.tMax, .tMin, .tUnit, .tCmp, .sXor, .sAnd, .sOr, .sNot, .aAdd, .aMul, .aDiv, .aShift]

def Op.face : Op → Face
  | .tMax | .tMin | .tUnit | .tCmp => .throne
  | .sXor | .sAnd | .sOr  | .sNot  => .select
  | .aAdd | .aMul | .aDiv | .aShift => .accum

def Op.isDoorway : Op → Bool
  | .tCmp | .sNot | .aShift => true
  | _ => false

/-- Twelve ops, split 4/4/4 across the three faces, three doorways -- the same closed compute
    alphabet `song`'s `isa_is_twelve` proves, restated here so this package cites its own copy. -/
theorem isa_is_twelve :
    Op.all.length = 12
    ∧ (Op.all.filter (fun o => o.face == .throne)).length = 4
    ∧ (Op.all.filter (fun o => o.face == .select)).length = 4
    ∧ (Op.all.filter (fun o => o.face == .accum)).length = 4
    ∧ (Op.all.filter (fun o => o.isDoorway)).length = 3 := by decide

/-- Each op's meaning is a Foundation binary operation over `Int` (the throne + accum faces;
    matches `song/Song/ISA.lean`'s `Op.binOp` verbatim). -/
def Op.binOp : Op → Int → Int → Int
  | .tMax => max          | .tMin => min
  | .tUnit => fun a _ => a | .tCmp => fun a b => if a < b then 1 else 0
  | .aAdd => (· + ·)      | .aMul => (· * ·)
  | .aDiv => (· / ·)      | .aShift => fun a n => a * 2 ^ n.toNat
  | .sXor => fun a _ => a | .sAnd => fun a _ => a
  | .sOr  => fun a _ => a | .sNot => fun a _ => a

theorem accum_is_count_merge (a b : Int) : Op.aAdd.binOp a b = a + b := rfl
theorem throne_is_cmp_predicate (a b : Int) :
    Op.tCmp.binOp a b = (if a < b then 1 else 0) := rfl
theorem throne_is_max_merge (a b : Int) : Op.tMax.binOp a b = max a b := rfl

end HashTrinity.Op
