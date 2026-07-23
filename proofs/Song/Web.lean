import Song.Table
import Song.Foundation

/-
 * Song / Web -- the network: nodes + adjacency, and its parallel trinity.
 *
 * A Web is two tables: node states (node : ι → σ) and adjacency (adj : ι → List ι, the link
 * merge). Its three parallel operations are the {0, +1, −1} of this layer:
 *
 *   map      (0,  B)    pmapAt   -- each node from its own state (pointwise; depth collapses)
 *   sweep    (+1, B/U)  sweep    -- each node from its neighbours (coupling; depth = radius)
 *   encircle (−1, NB)   preduce  -- reduce to the joint floor: 0 iff every node is at its floor
 *
 * The −1 face IS the Foundation streaming fold: `preduce_is_state_fold` proves `preduce` is exactly
 * `Term.state (·+·)` over the routeL spine of the per-node residuals -- the SAME `state`/`spine` that
 * carries the streaming law (`Foundation.state_spine`/`state_spine_append`), the base we trust.
 *
 * `pmapAt`/`sweep` are not an independent node-functor: the Web IS the graph face of the
 * hashmap/recursor/graph trinity (`Data.lean`). `sweep` is exactly recursion-over-graph
 * (`Data.sweep_is_recursion_over_graph`: a node's neighbour-update is a `fold` over its neighbours),
 * and an edgeless Web is the hashmap face (`Data.hashmap_is_edgeless_graph`). So all three Web faces
 * collapse, by `Data.data_trinity`, onto the one recursion/fold -- which is `Foundation.state`.
 *
 * Pure Lean core: no Mathlib, no Batteries.
 -/

namespace Song

/-- For Nat addition, the left fold equals the right fold (commutative-associative): the bridge from
    `Foundation.state_spine` (a `foldl`) to `preduce`'s reduce. -/
private theorem foldl_add (l : List Nat) (z : Nat) : l.foldl (· + ·) z = z + l.foldr (· + ·) 0 := by
  induction l generalizing z with
  | nil => simp
  | cons a t ih => simp only [List.foldl_cons, List.foldr_cons, ih]; omega

/-- A network: node states and adjacency, both tables. -/
structure Web (ι σ : Type) where
  node : Table ι σ
  adj  : Table ι (List ι)

namespace Web

variable {ι σ : Type}

/-- Read a node's state. -/
def getNode (W : Web ι σ) (i : ι) : σ := get W.node i

/-- Read a node's neighbours. -/
def neighbors (W : Web ι σ) (i : ι) : List ι := get W.adj i

/-- Write a node (the set merge). -/
def setNode [DecidableEq ι] (W : Web ι σ) (i : ι) (s : σ) : Web ι σ :=
  { W with node := put set i s W.node }

/-- Add an edge (the link merge). -/
def addEdge [DecidableEq ι] (W : Web ι σ) (i j : ι) : Web ι σ :=
  { W with adj := put link i [j] W.adj }

theorem getNode_setNode_self [DecidableEq ι] (W : Web ι σ) (i : ι) (s : σ) :
    getNode (setNode W i s) i = s := by simp [getNode, setNode, get_put_self, set]

/-- A write to `i` is invisible to `j ≠ i`: nodes are independent (parallel-write safe). -/
theorem node_independent [DecidableEq ι] (W : Web ι σ) {i j : ι} (h : j ≠ i) (s : σ) :
    getNode (setNode W i s) j = getNode W j := by
  simp [getNode, setNode, get_put_ne _ _ _ _ _ h]

/- The parallel trinity. -/

/-- map (0, B): every node updates from its own state, in one step. -/
def pmapAt (f : ι → σ → σ) (W : Web ι σ) : Web ι σ :=
  { W with node := fun i => f i (W.node i) }

/-- sweep (+1, B/U): every node updates from its own state and its neighbours' (read from the
    snapshot W -- synchronous, so reads never see this sweep's writes). -/
def sweep (f : ι → σ → List σ → σ) (W : Web ι σ) : Web ι σ :=
  { W with node := fun i => f i (W.node i) ((W.adj i).map W.node) }

/-- encircle (−1, NB): the parallel reduce, a per-node residual summed over the node list. -/
def preduce (r : σ → Nat) (ns : List ι) (W : Web ι σ) : Nat :=
  ns.foldr (fun i acc => r (W.node i) + acc) 0

/-- The reduce IS the Foundation streaming fold (grounding). `preduce` is `Term.state (·+·)` over
    the routeL spine of the per-node residuals -- the same `state`/`spine` that carries the streaming
    law. The −1 collapse is not a new primitive; it is the trusted fold, op = (+). -/
theorem preduce_is_state_fold (r : σ → Nat) (ns : List ι) (W : Web ι σ) :
    preduce r ns W = Term.state (· + ·) (spine (.K 0 0) (ns.map (fun i => r (W.node i)))) := by
  rw [state_spine, foldl_add, List.foldr_map]
  show ns.foldr (fun i acc => r (W.node i) + acc) 0
      = 0 + ns.foldr (fun i acc => r (W.node i) + acc) 0
  omega

theorem getNode_pmapAt (f : ι → σ → σ) (W : Web ι σ) (i : ι) :
    getNode (pmapAt f W) i = f i (getNode W i) := rfl

theorem getNode_sweep (f : ι → σ → List σ → σ) (W : Web ι σ) (i : ι) :
    getNode (sweep f W) i = f i (getNode W i) ((neighbors W i).map W.node) := rfl

/-- Encirclement is exact: the joint residual is 0 iff every node is at its floor. The whole web
    closes on the singularity at once, never node by node. -/
theorem encircle (r : σ → Nat) (ns : List ι) (W : Web ι σ) :
    preduce r ns W = 0 ↔ ∀ i ∈ ns, r (W.node i) = 0 := by
  induction ns with
  | nil => simp [preduce]
  | cons a t ih =>
    show r (W.node a) + preduce r t W = 0 ↔ _
    rw [Nat.add_eq_zero_iff, ih]
    constructor
    · rintro ⟨ha, ht⟩ i hi
      rcases List.mem_cons.mp hi with h | h
      · subst h; exact ha
      · exact ht i h
    · intro h
      exact ⟨h a (List.mem_cons.mpr (Or.inl rfl)),
             fun i hi => h i (List.mem_cons.mpr (Or.inr hi))⟩

/-- Schedule-free reduce (the scheduler license). The parallel reduce is invariant under any
    permutation of the node list -- which compute unit handles which node is a free knob, never
    affecting the result. The order-free property is the parallelism: there is no apex schedule to
    capture. (Pure Lean via core `List.Perm.foldr_eq'`; Nat `+` is commutative.) -/
theorem preduce_schedule_free (r : σ → Nat) {ns ms : List ι} (W : Web ι σ) (p : ns.Perm ms) :
    preduce r ns W = preduce r ms W := by
  unfold preduce
  exact List.Perm.foldr_eq' p (fun _ _ _ _ _ => by omega) 0

/-- Partition-free reduce. The reduce splits across ANY grouping of workers and sums the partials:
    `preduce (xs ++ ys) = preduce xs + preduce ys`. Work-to-substrate assignment is a free partition. -/
theorem preduce_append (r : σ → Nat) (xs ys : List ι) (W : Web ι σ) :
    preduce r (xs ++ ys) W = preduce r xs W + preduce r ys W := by
  induction xs with
  | nil => simp [preduce]
  | cons a t ih => show r (W.node a) + preduce r (t ++ ys) W = _; rw [ih]; simp [preduce]; omega

/-- The per-node-keyed reduce (a residual `r i s` that may depend on the node id, not just its state). -/
def preduceAt (r : ι → σ → Nat) (ns : List ι) (W : Web ι σ) : Nat :=
  ns.foldr (fun i acc => r i (W.node i) + acc) 0

/-- The keyed reduce is the same Foundation streaming fold (op = `+`) over the keyed residuals. -/
theorem preduceAt_is_state_fold (r : ι → σ → Nat) (ns : List ι) (W : Web ι σ) :
    preduceAt r ns W = Term.state (· + ·) (spine (.K 0 0) (ns.map (fun i => r i (W.node i)))) := by
  rw [state_spine, foldl_add, List.foldr_map]
  show ns.foldr (fun i acc => r i (W.node i) + acc) 0
      = 0 + ns.foldr (fun i acc => r i (W.node i) + acc) 0
  omega

/-- The keyed reduce is schedule-free too -- the named invariant the model substrate cites. -/
theorem preduceAt_schedule_free (r : ι → σ → Nat) {ns ms : List ι} (W : Web ι σ) (p : ns.Perm ms) :
    preduceAt r ns W = preduceAt r ms W := by
  unfold preduceAt
  exact List.Perm.foldr_eq' p (fun _ _ _ _ _ => by omega) 0

/-- The parallel trinity: map / sweep / encircle, the {0, +1, −1} of the web. -/
theorem parallel_trinity (W : Web ι σ) (f : ι → σ → σ) (g : ι → σ → List σ → σ)
    (r : σ → Nat) (ns : List ι) (i : ι) :
    (getNode (pmapAt f W) i = f i (getNode W i))
      ∧ (getNode (sweep g W) i = g i (getNode W i) ((neighbors W i).map W.node))
      ∧ (preduce r ns W = 0 ↔ ∀ k ∈ ns, r (W.node k) = 0) :=
  ⟨getNode_pmapAt f W i, getNode_sweep g W i, encircle r ns W⟩

/- Backlinks: the one graph op beyond the trinity. Multi-hop traversal is just iterated `sweep`
   (depth = radius); the genuinely-new op is `transpose` — the reverse adjacency, one `run link`
   pass inverting every edge (the link merge, again). "What links here" = `transpose`. -/

/-- The reverse adjacency over a known node list: an edge `j → i` for every original `i → j`. -/
def reverseAdj [DecidableEq ι] (ns : List ι) (W : Web ι σ) : Table ι (List ι) :=
  run link [] (ns.flatMap (fun i => (neighbors W i).map (fun j => (j, [i]))))

/-- Transpose the web: same nodes, reversed edges (the backlink graph). -/
def transpose [DecidableEq ι] (ns : List ι) (W : Web ι σ) : Web ι σ :=
  { W with adj := reverseAdj ns W }

end Web

/- The three faces run. ι = σ = Nat. -/

-- map: every node +1, at once.
#guard (Web.getNode (Web.pmapAt (fun _ s => s + 1) { node := fun _ => 1, adj := fun _ => [] }) 0 == 2)
-- sweep: node 0 reads its neighbours' states (1 and 2) and sums with its own (0).
#guard (Web.getNode
  (Web.sweep (fun _ s ns => s + ns.foldr (· + ·) 0)
    { node := fun i => i, adj := fun i => if i == 0 then [1, 2] else [] }) 0 == 3)
-- encircle: a web at its floor reduces to 0; one off its floor does not.
#guard (Web.preduce (fun s => s) [0, 1, 2] { node := fun _ => 0, adj := fun _ => [] } == 0)
#guard (Web.preduce (fun s => s) [0, 1, 2] { node := fun i => i, adj := fun _ => [] } == 3)
-- transpose: edges 0→1, 0→2 become backlinks 1→0, 2→0.
#guard (Web.neighbors
  (Web.transpose [0, 1, 2] { node := fun _ => (0 : Nat), adj := fun i => if i == 0 then [1, 2] else [] }) 1 == [0])

end Song
