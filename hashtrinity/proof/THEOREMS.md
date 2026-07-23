# Theorem → API map

Every guarantee the crate advertises maps to a named theorem in this corpus, or is marked
**external** (proven in sanguine but not shipped here — see the last section). The corpus builds
green on its own (`lake build`, 3335 jobs) with zero `sorry` and zero `axiom`.

Corpus files (`proof/HashTrinity/`): `RadixDescent.lean`, `FoldDepth.lean`, `GroupProbe.lean`,
`Core.lean` (= sanguine `HashTrinityCore.lean`), `Song/Foundation.lean`, `Song/Table.lean`
(the last two vendored Mathlib-free from the `song` package).

## Load-bearing — the claims that justify the structure

| Theorem (`proof/HashTrinity/…`) | Backs (crate API) | Claim |
|---|---|---|
| `RadixDescent.fold_injective` (RadixDescent.lean:53) | `fold_bytes`, `Coord::coord`, home slot | `k ↦ k·PHI` is injective (PHI a unit ⇒ no zero divisor); the address determines the key. |
| `RadixDescent.chain_separates_within_radix` (RadixDescent.lean:130) | `Table::get` probe chain; `tests/hashdos.rs` | Two distinct keys separate within `D = ⌈W/b⌉` digit steps ⇒ no crafted full collision ⇒ HashDOS is *absent*, not merely hard. |
| `RadixDescent.linear_prefix_chain_separates` (RadixDescent.lean:165) | the deployed probe (`home`, linear prefix, then digits) | The shipped probe geometry (`seqLin`) still separates distinct keys — the prefix is an injective translation, the digits after it are the proven walk re-indexed. |
| `RadixDescent.home_balanced` (RadixDescent.lean:260) | sparse-key home `(c·PHI) >> (W−b)` | Home is exactly `2^(W−b)`-to-one — no hot slot, load is the only knob. |
| `RadixDescent.birthday_bound` / `per_pair_collision_prob` (RadixDescent.lean:473 / :431) | FreqMap 2⁻⁶⁴ false-positive tradeoff | Per-pair coordinate collision probability = `2^-W`; the FreqMap non-member false-positive bound. |
| `Core.merge_is_the_only_freedom` (Core.lean:48) | `keep`/`set`/`count`/`link`; `Face`; `insert_with` | One mutator (`insertWith`), one parameter (the merge `f`); a container has no other freedom. |
| `Core.get_insertWith_self` / `get_insertWith_ne` (Core.lean:38 / :41) | `Table::put`/`get` semantics | Insert-then-read returns the merged value; other keys untouched. `tests/lean_parity.rs` mirrors both. |
| `Song.Table.only_four_merges` (Song/Table.lean:57) | the four faces Set/Map/Count/Graph | `{∨, replace, +, ++}` are the only four merges — nothing else is a container verb. |
| `Song.Table.run` + `Song.Table.merge_is_state_fold` (Song/Table.lean:71 / :65) | `FoldExt` collectors (`count_by`/`index_by`/`group_by`/`set_by`); build path | Build is a left fold of `put`, one `op` per symbol, never re-scanning — the streaming law. `tests/lean_parity.rs` mirrors the `#guard`s. |
| `GroupProbe.winnow_exact` (GroupProbe.lean:56) | `FreqLine` SIMD group probe (`src/lib.rs` ~:1433) | A broadcast-compare over a 16-lane group finds the match exactly (movemask + confirm). |
| `GroupProbe.group_descent_dichotomy` (GroupProbe.lean:433) | group-probe stop condition | Within a group either the tag resolves the key or the descent continues — no third case. |
| `GroupProbe.tag_width_is_maximal` (GroupProbe.lean:344) | the 1-byte control tag | The 7-bit tag + flag is the maximal width that leaves the sentinels distinguishable. |
| `GroupProbe.clamp_avoids_sentinels` / `sentinel_never_a_tag` (GroupProbe.lean:360 / :328) | `freq()` clamp `c.min(EMPTY-2)` | The stored coordinate is clamped below the empty/deleted sentinels ⇒ a real key never reads as empty. |
| `FoldDepth.fold_is_lossy` (FoldDepth.lean:222) | why a single fold can't be schedule-free | A `2^(w+1) → 2^w` fold is not injective — the depth is forced, motivating the two-sheet/synthesis structure. |
| `FoldDepth.golden128_fold_forced` (FoldDepth.lean:505) | the golden-128 fold in `fold_bytes` | The balanced 128-bit fold is forced by the exploit-resistance + balance requirements. |
| `FoldDepth.synthesis_fold_forced` / `synth_breaks_the_exploit` (FoldDepth.lean:632 / :612) | the shipped synthesis fold (`fold_bytes`) | The synthesis fold (two independent folded multiplies, shallower serial depth) breaks the multiples attack; `parallel_split_is_shallower` (:589). |

## Supporting — used inside the proofs above, not cited directly by the API

`RadixDescent`: `digit`/`addr`/`digit_testBit`/`bits_separate`/`digits_separate`, `plen_mono`,
`homeSlot_lt`, `expected_load`/`expected_occupied_slots`, `tag_false_positive_rate`,
`per_pair_double_collision_prob`. `FoldDepth`: `xorHalves_balanced`, `fold128_balanced`,
`mulUnit_bijective`, `stacked_fold_forced`, the interleave/deinterleave lemmas.
`GroupProbe`: `home_and_tag_jointly_balanced`, `group_probe_forced`, `pile_resolved_by_tag`,
`fused_payload_from_one_cell`, `full_groups_bounded_by_occupancy`.
`Song.Foundation`: `state`/`state_congr`/`state_spine*` (the fold algebra `Song.Table` stands on).

## External — cited by the crate, proven in sanguine, NOT shipped in this corpus

These back performance-flavoured or codec claims that sit outside the structural/security cone.
They are proven in `~/Workspace/sanguine/proof`, but pulling them in would drag a much larger
dependency cone (Web/NullCell/Translation) for claims that are secondary to the crate's thesis.
`scripts/check-theorems.sh` allowlists these module prefixes.

| Citation | Sanguine source | Backs |
|---|---|---|
| `Train.ridgeHead_unique`, `Train.drag_posDef`, `Train.gram_stack`, `Train.streaming_law` | `release/paper1/Train.lean` | `foldtrain` — `FoldTrainer::solve` is the unique ridge head; the drag `U+λI` is SPD (Cholesky never fails); `fold`/`merge` are order-free (Gram is a monoid morphism); `unfold` is exact removal (commutative-group fold). Paper 1's training result, ported to `src/foldtrain.rs`. |
| `TernaryDP4A.ternary_dot_two_mask`, `sgn_fixes_ternary`, `dot_plane_sum`, `balanced_ternary_lossless`, `residual_bound`, `ternary_transport_floor` | `Closures/Engineering/TernaryDP4A.lean` | `gptq` — the ternary dot is multiply-free (`Σ₊ − Σ₋`); round-to-trit is exact on trits; a code decomposes into place-valued balanced-trit planes whose dots recombine losslessly (Path B ≡ Path A); the dropped residual is bounded; the ¼ transport floor. The post-hoc 4-bit→3-trit quantizer in `src/gptq.rs`. |
| `InstructionEnergy.transport_is_majority` | `Closures/Engineering/InstructionEnergy.lean` | `gptq` — the multiply-free ternary compute win is realized on multiplier-poor / energy-bound substrates (the DP4A GPU still multiplies; there the win is transport density). |
| `Web.node_independent`, `Web.preduceAt_schedule_free`, `Web.encircle*`, `Web.getNode` | `Substrate/Algebra/Web/Web.lean` | `Table::encircle`, `get_each` memory-level parallelism, `fuse` schedule-freedom |
| `SharedFold.interleave_exact`, `prefix_fold_memo`, `chain_hash_identifies`, `memo_key_closure` | `Closures/Engineering/SharedFold.lean` | `FreqMap::count_par` two-level GROUP BY (interleaved folds, disjoint buckets, no merge); prefix-share soundness; the `Gen` ctx as content address |
| `CoordinateReadout.exact_read_is_read`, `readout_beats_compare_by_construction`, `footprint_mono` | `Closures/Engineering/CoordinateReadout.lean` | `get_exact` skipping the key-compare on the coordinate path |
| `EncryptionProjection.injective_iff_decryptor_exists` | `Substrate/Algebra/Security/EncryptionProjection.lean` | "the address is the key" for dense coordinate keys |
| `SangClone.compressOk`, `SangClone.induce` | `Runtime/SangClone.lean` | the `codec`/`compress` feature (non-default) |
| `SequenceFraming.sequence_framing_drops_the_flags` (`unframe_frame`/`frame_unframe` bijection, `flags_from_framing`, `framing_symbol_identity`) | `Closures/Engineering/SequenceFraming.lean` | the seq face's flagless ⟨litlen, matchlen, offCode⟩ format: flags = the litlens in unary, zero information, exactly nLits−1 fewer symbols than the LZMA flag chain |
| `SharedFold.kway_stream_decode_exact` (+ `chunks_flatten`) | `Closures/Engineering/SharedFold.lean` | `tans4`: k coder states in ONE interleaved decode loop, exact under any schedule — the multi-stream ILP licence |
| `FinderRecall.finder_recall_is_the_capacity` (`anchor_retained_iff`, `tableFold_row_length_le`, `retention_window`) | `Closures/Engineering/FinderRecall.lean` | the finder dials DERIVED: retention window = rows×lanes under balance; turbo G=1 vs RowFinder G=16; hash-input width keys the retained population (the 2×2 measurement) |
| `CoordinateReadout` applicability boundary (note, 2026-07-10) | `Closures/Engineering/CoordinateReadout.lean` | why turbo's cell fingerprint gates REJECTS only — the match length is source-derived, lce-on-accept is mandatory; the stored-coordinate confirm bought nothing (measured) |

`SpinorReadout.resolve₂` / `concrete_spinor_depth_two` (cited in `tests/lean_parity.rs`,
`src/lib.rs`) has **no current Lean source** — a retired module. The citation is decorative and
is softened to a plain description of the depth-2 readout rather than a theorem reference.
