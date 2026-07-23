import Song.Foundation

/-
 * Song / Seed -- the storage face of x = B/U. Foundational: this handles all file storage.
 *
 * Sits directly on Foundation, beside `state`: where `state` evaluates a Term under an operation,
 * `Seed` stores a stream under a predictor. Storage is x = B/U -- store the BOUNDARY (the residual
 * `actual / predict`, here XOR = the discrete self-inverse `/`), regenerate the BULK (the data).
 * It does not "compress": it stores a generator + residual and regrows the data exactly (this is
 * prediction + coding, how gzip/LZMA work). A perfect predictor stores ~nothing yet regrows
 * everything; the genome regrowing from any survivor is the reseed (the immortality).
 *
 * The predictor is the only freedom -- decode_encode is lossless for EVERY predictor (the predictor
 * changes the residual SIZE, never correctness), the storage analogue of state_congr (op the only
 * freedom) and merge_is_the_only_freedom. A model is a .seed: its predictor is the Counter.
 *
 * Pure Lean core.
 -/

namespace Song.Seed

abbrev Word : Type := Nat
abbrev Tensor : Type := List Word

/-- A generator: a genome `init` context, a `predict`or, and a `step` to advance the context. The
    predictor is the only freedom. -/
structure Gen (Ctx : Type) where
  init    : Ctx
  predict : Ctx → Word
  step    : Ctx → Word → Word → Ctx   -- advance from (ctx, predicted, actual)

/-- Encode: emit the residual `actual / predict` (XOR, the discrete `/` -- the boundary), advance. -/
def genEncode {Ctx : Type} (g : Gen Ctx) : Ctx → Tensor → List Word
  | _,   []     => []
  | ctx, a :: r =>
    let p := g.predict ctx
    (a ^^^ p) :: genEncode g (g.step ctx p a) r

/-- Decode: recover `actual = residual / predict` (the bulk recovers the boundary), emit, advance. -/
def genDecode {Ctx : Type} (g : Gen Ctx) : Ctx → List Word → Tensor
  | _,   []     => []
  | ctx, x :: r =>
    let p := g.predict ctx
    let a := x ^^^ p
    a :: genDecode g (g.step ctx p a) r

/-- The genome regenerates the data -- lossless for ANY predictor (the predictor is the only
    freedom; `/` is self-inverse on the bit field, so the residual coding never loses). -/
theorem genDecode_genEncode {Ctx : Type} (g : Gen Ctx) (ctx : Ctx) (t : Tensor) :
    genDecode g ctx (genEncode g ctx t) = t := by
  induction t generalizing ctx with
  | nil => rfl
  | cons a r ih =>
      simp only [genEncode, genDecode]
      have hx : (a ^^^ g.predict ctx) ^^^ g.predict ctx = a := by
        rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]
      rw [hx, ih (g.step ctx (g.predict ctx) a)]

def Gen.encode {Ctx : Type} (g : Gen Ctx) (t : Tensor) : List Word := genEncode g g.init t
def Gen.decode {Ctx : Type} (g : Gen Ctx) (rs : List Word) : Tensor := genDecode g g.init rs

/-- The headline: store the boundary, regenerate the bulk, lossless -- file storage by x = B/U. -/
theorem Gen.decode_encode {Ctx : Type} (g : Gen Ctx) (t : Tensor) : g.decode (g.encode t) = t :=
  genDecode_genEncode g g.init t

/-- Storage sits on `state`: the stored boundary (the residual) IS a Foundation `state` under the
    discrete `/` (XOR). Seed is `state` for files. -/
theorem residual_is_state {Ctx : Type} (g : Gen Ctx) (ctx : Ctx) (a : Word) :
    a ^^^ g.predict ctx = Song.Term.state (· ^^^ ·) (.K a (g.predict ctx)) := rfl

/-- The order-1 generator: predict the previous value. A correlated stream codes to near-zero
    residual -- the seed is the genome plus almost nothing, yet regrows the whole. -/
def deltaGen : Gen Word where
  init := 0
  predict := id
  step := fun _ _ a => a

-- the seed regenerates the data; a predictable stream's residual is mostly zero (stored the
-- generator, not the data).
#guard (deltaGen.decode (deltaGen.encode [5, 5, 5, 5]) == [5, 5, 5, 5])
#guard (deltaGen.encode [5, 5, 5, 5] == [5, 0, 0, 0])
#guard (deltaGen.decode (deltaGen.encode [3, 1, 4, 1, 5]) == [3, 1, 4, 1, 5])

end Song.Seed
