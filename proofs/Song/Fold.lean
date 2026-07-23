import Song.Table
import Song.Foundation

/-
 * Song / Fold -- the read: one recursor, three faces.
 *
 * fold is the recursor (foldr, the eliminator -- no Y, one pass, O(n)). It reads the accumulator
 * that count built: the hashmap path builds the table once by streaming and reads it here, never
 * re-scanning (the streaming law). The algebra (op) is the only freedom -- exactly as the merge is
 * for Table -- and there are three reads, the {0, +1, −1} of the fold:
 *
 *   solve  (0,  B)    the value at a coordinate (a lookup; on a table this is get, O(1))
 *   loop   (+1, B/U)  the value folds itself (the recursor); affine loops are their closed form
 *   select (−1, NB)   the floor: argmax over the accumulator
 *
 * The depth-2 coupled loop (the spinor collapse, cover∘sweep over a Web) is fold composed with
 * Web.sweep; the depth-1 recursor lives here.
 *
 * Pure Lean core.
 -/

namespace Song

/-- The one recursor: foldr, the eliminator. The algebra (op, init) is the only freedom. -/
def fold {α β : Type} (op : α → β → β) (init : β) (xs : List α) : β := xs.foldr op init

/-- **The recursor IS `Foundation.state` (the recursion face grounded).** A homogeneous fold is
    `Term.state` over the right spine (`state_rspine`): `fold op (op b u) xs = state op (rspine xs
    (K b u))`. The recursion face of the data trinity is the one Foundation fold; `fold` is `List.foldr`,
    which `state_rspine` makes an instance of `Term.state`. -/
theorem fold_is_state {α : Type} (op : α → α → α) (b u : α) (xs : List α) :
    fold op (op b u) xs = Term.state op (rspine xs (.K b u)) := by
  rw [state_rspine]; rfl

/-- The algebra is the only freedom: fold depends on op only pointwise (cf.
    Table.merge_is_the_only_freedom). The three faces differ in op alone. -/
theorem algebra_is_the_only_freedom {α β : Type} {f g : α → β → β}
    (h : ∀ a b, f a b = g a b) (init : β) (xs : List α) : fold f init xs = fold g init xs := by
  induction xs with
  | nil => rfl
  | cons a t ih => show f a (fold f init t) = g a (fold g init t); rw [ih, h]

/- The three faces -- one fold, three algebras. -/

/-- solve (0, B): the value at a coordinate. One fold with the projection algebra (first match
    wins). On the streaming-built table this is `get`, O(1). -/
def solve {K V : Type} [DecidableEq K] [Inhabited V] (key : K) (entries : List (K × V)) : V :=
  fold (fun kv acc => if kv.1 = key then kv.2 else acc) default entries

/-- loop (+1, B/U): the value folds itself -- the structural recursor (the eliminator, no Y). -/
inductive Expr where
  | num : Int → Expr
  | add : Expr → Expr → Expr
  | mul : Expr → Expr → Expr

def eval : Expr → Int
  | .num n     => n
  | .add a b   => eval a + eval b
  | .mul a b   => eval a * eval b

/-- loop, closed form: an affine loop is its closed form -- computed in O(1), never iterated.
    1 + … + n = n(n+1)/2. -/
def sumTo (n : Nat) : Nat := n * (n + 1) / 2

/-- select (−1, NB): the floor -- argmax over the accumulator. One fold with the max algebra. -/
def select {K : Type} (entries : List (K × Nat)) : Nat :=
  fold (fun kv acc => Nat.max kv.2 acc) 0 entries

/- The three faces run. -/

-- solve: read the value at "b".
#guard (solve "b" [("a", 1), ("b", 2), ("c", 3)] == 2)
-- loop (recursor): the value folds itself. 2 + 3*4 = 14.
#guard (eval (.add (.num 2) (.mul (.num 3) (.num 4))) == 14)
-- loop (closed form = recursor): the loop never run. 0+1+…+100 = 5050.
#guard (sumTo 100 == 5050)
#guard (fold (· + ·) 0 (List.range 101) == 5050)
#guard (fold (· + ·) 0 (List.range 101) == sumTo 100)
-- select: the floor (peak count).
#guard (select [("a", 3), ("b", 7), ("c", 4)] == 7)

end Song
