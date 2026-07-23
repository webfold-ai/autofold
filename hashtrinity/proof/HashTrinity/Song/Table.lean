/-
 * Song / Table -- the table and its four merges.
 *
 * Table K V = K → V: a table is a function from keys to values. One operation, put (insert with a
 * merge). The merge is the only parameter, and there are exactly four (keep/set/count/link), so
 * there is no second container and no fifth verb.
 *
 *   keep   Bool        once-in-stays-in (||)    -- membership, dedup, reachability
 *   set    V           last write wins          -- lookup, environments, caches
 *   count  monoid      combine (+, ++, max)     -- counts, histograms, sums
 *   link   List        link keys (++)           -- adjacency, graphs, joins
 *
 * Pure Lean core: no Mathlib, no Batteries.
 -/

import HashTrinity.Song.Foundation

namespace Song

/-- A table from keys `K` to values `V` -- just a function. -/
abbrev Table (K V : Type) := K → V

/-- Read a key. -/
def get {K V : Type} (m : Table K V) (k : K) : V := m k

/-- The one update: merge `v` into key `k` with `f`, leaving other keys untouched. -/
def put {K V : Type} [DecidableEq K] (f : V → V → V) (k : K) (v : V) (m : Table K V) : Table K V :=
  fun x => if x = k then f v (m x) else m x

@[simp] theorem get_put_self {K V : Type} [DecidableEq K] (f : V → V → V) (k : K) (v : V)
    (m : Table K V) : get (put f k v m) k = f v (m k) := by simp [get, put]

@[simp] theorem get_put_ne {K V : Type} [DecidableEq K] (f : V → V → V) (k x : K) (v : V)
    (m : Table K V) (h : x ≠ k) : get (put f k v m) x = get m x := by simp [get, put, h]

/-- The merge is the only freedom: `put` depends on `f` only pointwise. -/
theorem merge_is_the_only_freedom {K V : Type} [DecidableEq K] {f g : V → V → V}
    (h : ∀ a b, f a b = g a b) (k : K) (v : V) (m : Table K V) :
    put f k v m = put g k v m := by
  funext x; by_cases hx : x = k <;> simp [put, hx, h]

/- The four merges. -/

/-- keep -- membership: once in, stays in. -/
def keep : Bool → Bool → Bool := (· || ·)
/-- set -- last write wins. -/
def set {V : Type} : V → V → V := fun new _ => new
/-- count -- a monoid combine (default +; pass `max`/`++` to `put` for the other monoids). -/
def count : Nat → Nat → Nat := (· + ·)
/-- link -- append keys (the graph edge). -/
def link {V : Type} : List V → List V → List V := (· ++ ·)

/-- The four verbs as a closed tag: there is no fifth. -/
inductive Merge where
  | keep | set | count | link

theorem only_four_merges (m : Merge) :
    m = .keep ∨ m = .set ∨ m = .count ∨ m = .link := by
  cases m <;> simp

/-- The merge IS the Foundation fold (the hashmap face grounded). Merging a stream of values into
    one key under a merge `f` is `Term.state f` over the (left) spine -- the homogeneous merge-fold is
    the one Foundation fold (`state_spine`), op = the merge. The table BUILD (`run`) is the recursion
    face over this (`Data.hashmap_built_by_recursion`: `run` is a `foldl`). -/
theorem merge_is_state_fold {V : Type} (f : V → V → V) (b u : V) (vs : List V) :
    vs.foldl f (f b u) = Term.state f (spine (.K b u) vs) := by
  rw [state_spine, Term.state_K]

/-- Run a program: fold the statements into the empty table under one merge. The only execution
    mechanism -- a left fold of `put`, no interpreter loop. -/
def run {K V : Type} [DecidableEq K] (f : V → V → V) (d : V) (stmts : List (K × V)) : Table K V :=
  stmts.foldl (fun m kv => put f kv.1 kv.2 m) (fun _ => d)

/- The four merges run real programs. -/

-- count: word frequencies. "the" appears twice.
#guard (get (run count 0 [("the", 1), ("cat", 1), ("the", 1)]) "the" == 2)
-- set: last write wins.
#guard (get (run (set) 0 [("x", 1), ("x", 2)]) "x" == 2)
-- keep: membership is idempotent.
#guard (get (run keep false [("a", true), ("a", true)]) "a" == true)
-- count with max: running max (the same merge, a different monoid).
#guard (get (run Nat.max 0 [("m", 3), ("m", 7), ("m", 4)]) "m" == 7)
-- link: edges accumulate per source (newest first, f v old).
#guard (get (run link [] [("a", ["b"]), ("a", ["c"])]) "a" == ["c", "b"])

end Song
