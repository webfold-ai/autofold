# hashtrinity — the masquerade surface

Every masquerade below is the *same* `Table` (crate root) wearing a different API shape — never a
second data structure. "Masquerade" means: the public types/functions match the real crate's
names and call sites closely enough that existing code ports with an import swap, backed by
`hashtrinity`'s own token-keyed/coordinate-keyed table instead of the crate it replaces. Each
cluster is feature-gated so a consumer who wants only one pulls in only that surface.

| feature | gates | replaces | module |
|---|---|---|---|
| `error` | `hashtrinity_derive` (macro only) | `thiserror` + `anyhow` | `src/error.rs` + `Error` derive |
| `derive` | `hashtrinity_derive`, implies `codec` | `serde_derive` (structural half) | `hashtrinity_derive::{Collapse, Term}` |
| `proc-macro` | — | `proc-macro2` + `syn` + `quote` | `src/proc_masq.rs` |
| `bitflags` | — | `bitflags` | `src/bitflags.rs` |
| `hex` | — | `hex` | `src/hex.rs` |
| `base64` | — | `base64` | `src/base64.rs` |
| `itertools` | — | `itertools` (~110 of ~150 methods) | `src/itertools.rs` |
| `reactor` | — (safe model + `MockDriver`) | `mio` (registration/demux model) | `src/reactor.rs` |
| `reactor-epoll` | `reactor` | `mio` (real epoll backend) | `src/reactor.rs::epoll_driver` |
| `reactor-iouring` | `reactor` | `io-uring`/`tokio-uring` | `src/reactor.rs::iouring_driver` |
| `runtime` | `reactor-epoll` | `tokio` (current-thread core) | `src/runtime.rs` |
| `codec` | — | `serde`/`serde_json`, `rkyv`, `abomonation`, `prost` (wire compat) | `src/codec/{syntax,proto,web,mod}.rs` |
| `compress` | — | `flate2`/gzip -9 (structured data) | `src/codec/cm.rs` |
| `syntax` | `codec` | (JSON/BAML/TOON/POML surface layer) | `src/codec/syntax.rs` |

**Zero non-optional runtime dependencies, full stop — not "zero except a bridge."** The only
optional dependency at all is `hashtrinity_derive` itself (an in-workspace proc-macro crate,
`derive`/`error` features) — which itself also has an empty `[dependencies]` (see the
`proc-macro2`/`syn`/`quote` section below). No feature reaches out to the crate it replaces, even
optionally: this REPLACES the target crates, it doesn't interoperate with them.

## `thiserror` + `anyhow` → `src/error.rs`, `#[derive(Error)]`

One flat root satisfies both real crates' surface at once: `Error` resolves to
`hashtrinity_derive::Error` (the macro) or `hashtrinity::error::Error` (the type) by namespace, so
`use hashtrinity::Error;` and `#[derive(Error)]` / `-> Result<T, Error>` both just work.

| real crate API | hashtrinity | status |
|---|---|---|
| `anyhow::Error` (boxed dyn + context chain) | `error::Error` | ✓ (`error.rs:20`) |
| `anyhow::Result<T>` | `error::Result<T, E = Error>` | ✓ (`error.rs:61`) |
| `.context("...")?` / `.with_context(...)?` | `error::Context<T>` trait | ✓ (`error.rs:67`) |
| `err.source()` chain walk | `Error::root_cause()` | ✓ — deliberately not `std::error::Error` itself, see below |
| `#[derive(thiserror::Error)]` | `#[derive(hashtrinity::Error)]` | ✓ |
| `#[error("{0} at {1}")]` | same attribute syntax | ✓ |
| `#[from]` | same | ✓ |
| `#[source]` | same | ✓ |

**Deliberate deviation, not a gap:** `error::Error` does not implement `std::error::Error`. Neither
does real `anyhow::Error`, for the same reason — a blanket `impl<E: std::error::Error> From<E> for
Error` collides with core's reflexive `impl<T> From<T> for T` once `Error` implements
`std::error::Error` itself. Matches upstream behavior exactly rather than diverging from it.

Proven end-to-end: `tests/error_masquerade.rs`.

## `proc-macro2` + `syn` + `quote` → `src/proc_masq.rs` — REPLACED, no bridge

| real crate | hashtrinity `proc_masq` | status |
|---|---|---|
| `TokenStream` (ordered vec) | `TokenStream` (`Vec<TokenTree>` — a sequence doesn't need a hash table under it) | ✓ |
| `TokenTree` enum | `TokenTree` enum | ✓ |
| `Ident`, `Literal`, `Punct` | same names | ✓ |
| `Group` (delimited subtree) | same | ✓ |
| `Span` | `Span` (`usize` + caller data) | ✓ |
| `Delimiter` / `Spacing` | same | ✓ |
| `syn::parse::Parse` | `FromTokens` trait | ✓ — `Fields`/`DeriveInput` parsing genuinely walks nested field lists (named AND unnamed) |
| `syn::DeriveInput` | `DeriveInput` (data/ident/attrs/generics) | ✓ |
| `syn::Fields` / `Field` | same names | ✓ |
| `syn::Attribute` | same, plus `single_string_arg()`/`Literal::string_value()` for `#[error("...")]`-shaped args | ✓ |
| `quote::ToTokens` | `ToTokens` trait | ✓ |
| `quote::quote!` | `quote_tokens!` — REAL `#var` interpolation (not a stub) | ✓ |
| `quote!`'s `#(...)* ` repetition | no equivalent syntax — callers pre-join with `concat_tokens`/`join_comma`/`each_comma` and interpolate the result | ✓ (different surface, same effect — see the module doc) |
| `syn::parse_macro_input!` | `parse_input!` | ✓ |
| `proc_macro2::Ident::new` / `Literal::*` / `Punct::new` / `Group::new` | same signatures | ✓ |
| **`syn`'s full AST** (`ItemFn`, `ItemImpl`, expressions, …) | `DeriveInput` only | **−, not built** |

**No conversion bridge, by design — this replaces the crate, it doesn't interoperate with it.**
`hashtrinity`'s own `[dependencies]` has no `proc-macro2` entry at all; a consumer writing their
own proc-macro against `proc_masq` talks to the real, compiler-native `proc_macro` directly (the
same move `hashtrinity_derive` makes internally, see below) — proc-macro2 is a convenience for
crates that AREN'T proc-macro crates themselves, which was never this crate's use case.

**`hashtrinity_derive` self-hosts on this exact file — it does not depend on `hashtrinity`.**
Cargo rejects that edge as a cycle (`hashtrinity` already optionally depends on
`hashtrinity_derive`; verified empirically as a hard `cyclic package dependency` error). Instead
`hashtrinity_derive/src/lib.rs` shares `../src/proc_masq.rs` verbatim via `#[path]` — same source,
compiled independently by each crate, no dependency edge at all — and supplies its own small
`proc_macro`-native bridge module (`pm_bridge`) for the ONE thing a `proc-macro = true` crate
needs that the shared file doesn't provide by default: converting the compiler's real
`proc_macro::TokenStream` at the derive functions' boundary. `hashtrinity_derive`'s own
`Cargo.toml` has an empty `[dependencies]` too — confirmed via `cargo tree`, not assumed.

A `proc-macro = true` crate also cannot use `#[macro_export]` at all (a second hard compile error,
verified) — so `quote_tokens!`/`quote_tokens_impl!`/`parse_input!` are `#[cfg_attr(...,
macro_export)]`, toggled off via a private `_procmasq_no_export` feature that `hashtrinity_derive`
enables by default and `hashtrinity` never does.

**Bugs this surfaced (real ones, not hypothetical) — the file had never been exercised by a real
caller before `hashtrinity_derive` started using it:**
- `Fields::from_tokens` always returned an empty field list, regardless of input.
- `quote_tokens!` had no `#var` interpolation and hit the macro recursion limit on two plain
  tokens (`quote_tokens!{ struct Foo }`).
- A struct field's separator colon directly against an absolute path (`#cid: ::hashtrinity::…` —
  no whitespace exists in a token model to separate them) produced three ungrouped colons; naive
  pairwise adjacency glued the first two into a spurious `::`, and rustc read "expected `:`,
  found `::`" at the field separator. Fixed with run-length-aware colon grouping in
  `fixup_spacing` (a same-character run pairs up from the end; an odd leftover is always the
  first token, since a lone separator always precedes a path, never the reverse).
- Lifetimes (`'static`) had their `Joint` spacing overwritten by the general adjacent-punct rule;
  raw-string doc-comment literals (`r"..."`) were misclassified as identifiers (their first
  character `r` is alphabetic, and the classifier didn't check for `"` first).
- An unnamed (tuple) field whose type is itself a path (`io::Error`) was misparsed as a field
  named `io` with type `:Error` — the "is this a name" check needs to look TWO tokens ahead
  (a single `:` vs. the start of `::`), not one.

Proven: `tests/term_derive.rs` + `tests/error_masquerade.rs` (round-trips through
`#[derive(Term)]`/`#[derive(Error)]`, including the `#[from] io::Error` shape), `proc_masq.rs`'s
own unit tests (`token_stream_push_and_get`, `cursor_advances`, `to_tokens_round_trip`,
`derive_input_parse_struct_with_fields`, `quote_tokens_interpolation_and_groups`,
`quote_tokens_join_helpers_and_compound_ops`, `triple_colon_separator_then_absolute_path`), and —
the real proof, since none of the above proves the GENERATED code is right, only that it parses —
three independent downstream consumers: `cerealize`'s dedicated 8-case `Collapse` derive suite
(nested structs, enums, `Vec<T>` columns, recursive `Vec<struct>`), `opsfold`, and `sangorm`, all
rebuilt clean against the self-hosted `hashtrinity_derive` with zero regressions.

## `mio` + `io_uring`/`tokio-uring` → `src/reactor.rs`

The collapse: readiness (mio) and completion (io_uring) are one token-keyed demux over one
`Table`, differing only in *when* the token comes back.

| real crate | hashtrinity `reactor` | status |
|---|---|---|
| `mio::Poll` | `Reactor<D: Driver>` | ✓ (`reactor.rs:232`) |
| `mio::Token` | `Token(pub usize)` | ✓ (`reactor.rs:64`) |
| `mio::Interest` | `Interest` (bitset: readable/writable) | ✓ (`reactor.rs:69`) |
| `mio::Events` | `Events` | ✓ (`reactor.rs:148`) |
| `poll.registry().register/reregister/deregister` | `Reactor::{register,reregister,deregister}` | ✓ |
| a real epoll backend | `EpollDriver` (feature `reactor-epoll`) | ✓ — own inline `syscall` (x86_64), no libc |
| `io_uring::IoUring` | `IoUringDriver` (feature `reactor-iouring`) | ✓ (`reactor.rs:1177`) |
| SQE/CQE submit-read/write | `submit_read` / `submit_write` / `take_buffer` | ✓ |
| `IORING_OP_POLL_ADD` multishot + provided buffer rings | `register_recv_ring` / `submit_recv_multishot` / `recv_multishot_take` | ✓ — closes the small-chunk gap arXiv 2512.04859 named (measured, `examples/recv_multishot_bench.rs`) |
| `IORING_SETUP_SQPOLL` | `IoUringDriver::new_sqpoll` | ✓ (`reactor.rs:1484`) |
| a no-op/test backend | `MockDriver` | ✓ — zero-dep, zero-`unsafe`, zero-syscall (`reactor.rs:279`) |

**The one cut (Axiom XI):** the real backends issue their own syscalls via one inline-`asm!`
`syscall` instruction (linux/x86_64 only — other targets hit `compile_error!`,
`reactor.rs:386`). No libc, no C shim, no `build.rs`, no `liburing`. All `unsafe` is confined to
the `sys` submodules behind safe wrappers; the reactor core (registration model + `MockDriver`)
has none.

Proven: `tests/hashdos.rs`-adjacent reactor unit tests (`#[cfg(all(test, feature =
"reactor-epoll"))]`, `reactor.rs:640`), `examples/recv_multishot_bench.rs` (real TCP loopback,
measured against the paper's identified gap).

## `tokio` (core) → `src/runtime.rs`

| real crate | hashtrinity `runtime` | status |
|---|---|---|
| `tokio::runtime::Runtime::block_on` | `block_on<F: Future>(fut: F) -> F::Output` | ✓ single-task (`runtime.rs:65`) |
| `tokio::io::unix::AsyncFd` | `Async<T: AsFd>` | ✓ (`runtime.rs:123`) |
| `.readable()` / `.writable()` | `Async::readable()` / `Async::writable()` | ✓ |
| the wake registry (internal) | one more `Table<usize, Waker>` — same primitive as the reactor's token table | ✓ |
| **multi-task `spawn`, timers, `select!`** | not built | **−, "next rung" per `runtime.rs`'s own doc** |
| **hyper / axum** | not built | **−, named "next" in `runtime.rs`'s own architecture diagram** |

Zero `unsafe` in this module — everything unsafe lives one layer down, in the reactor's syscall
cut.

## `serde` / `serde_json` / `rkyv` / `abomonation` / `prost` (wire compat) → `src/codec/*`

The serialization field's three axes (predictor / layout / entropy coder) collapsed to one
operation, `code(predict(ctx), value)`. No single real crate covers all three — the size kings
(e.g. `compactly`) have no zero-copy layout, the speed kings (`rkyv`/`abomonation`) have no
predictor or entropy coder.

| real crate / role | hashtrinity | module | status |
|---|---|---|---|
| `serde`/`serde_derive` (derive the trait impl) | `#[derive(Term)]`, `#[derive(Collapse)]` | `hashtrinity_derive` | ✓ — "the serde-derive analog", `lib.rs:102` |
| `serde_json` (parse/render) | `render_surface`/`parse_surface`/`translate` over `Surface::Json` | `codec::syntax` | ✓ |
| (no direct real-crate analog — extra surfaces) | `Surface::{Baml, Toon, Poml}` | `codec::syntax` | ✓ — same `SyntaxTerm`, different applicative |
| `rkyv` / `abomonation` (zero-copy view) | `Wire<T: Pod>`, `Ragged`, `Sections` | `codec::web` | ✓ — no per-element walk; `Web.getNode` coordinate read |
| `prost` (protobuf wire format) | `encode`/`decode` against a `ProtoSchema` parsed from real `.proto` text | `codec::proto` | ✓ — byte-exact vs real Go (gogo-proto) `Marshal()` output, nested messages included (`proto.rs` doc, `tests::matches_real_k8s_wire_bytes{,_nested_message}`) |
| `bincode`/`bitcode`/`compactly` (compact binary) | `bitpack_i64`/`encode_i64`/`decode_i64` | `codec::mod` | ✓ — the columnar integer path, benchmarked vs `pco` (`examples/codec_shootout.rs`) |
| — | `Term<A>`/`Token<A>`/`universal_lift` — the format-agnostic lift underneath all of the above | `codec::mod` | ✓ (ports `TermCore.lean`/`UniverseSyntaxSerialisation.lean`, round-trip proven) |

**`Wire`/`Ragged`/`Sections` unsafe:** confined to `codec/web.rs`, documented per Axiom XI (the
byte↔value cast IS the cut); `codec/cm.rs` and the rest of `codec/` are `#![deny(unsafe_op_in_unsafe_fn)]`.

## `flate2`/gzip -9 → `src/codec/cm.rs`

A zero-dep context-mixing byte coder (α = the bit, order-k Kneser–Ney backoff + SSE/APM stages +
a 2-symbol rANS), ported from `proof/Runtime/SangClone.lean`'s proven `compressOk`/`decompressOk`.
Measured on Lean source: r5 ≈ 1.93 bits/byte, past gzip -9 (module doc, `codec/mod.rs:1`).
`compress`/`decompress` (`codec/cm.rs:351`,`:364`) are lossless by construction — encode and
decode build the identical predictive model from identical coordinate-addressed state.

## `bitflags` → `src/bitflags.rs`

`bitflags!` itself is a plain declarative macro in the real crate (not a proc-macro), so this
masquerade needs none of `proc_masq`'s machinery — it's a single `macro_rules!` generating a
newtype over an integer, named consts, and the full set-algebra API.

| real crate | hashtrinity `bitflags` | status |
|---|---|---|
| `bitflags! { struct F: u32 { const A = 1; ... } }` | same macro syntax | ✓ |
| `empty`/`all`/`bits`/`from_bits[_truncate\|_retain]`/`from_name` | same names | ✓ |
| `is_empty`/`is_all`/`intersects`/`contains` | same names | ✓ |
| `insert`/`remove`/`toggle`/`set` | same names | ✓ |
| `intersection`/`union`/`difference`/`symmetric_difference`/`complement` | same names | ✓ |
| `BitOr`/`BitAnd`/`BitXor`/`Sub`/`Not` (+ `*Assign`) | same operators, same semantics | ✓ |
| `Extend`/`FromIterator`/`IntoIterator` | same | ✓ |
| `iter()`/`iter_names()` | same names, same declaration-order precedence for overlapping multi-bit flags | ✓ |
| `Debug`/`Display` (`"A | B | 0x4"`) | same format | ✓ (see the deliberate deviation below) |
| the `Flags`/`Bits` traits (generic code over any flags type) | same names, same default-method shape | ✓ |
| signed integer storage | unsigned only (`u8`..`u128`, `usize`) | **−, not built** (real but rare — flags are unsigned bit patterns in practice) |
| `arbitrary`/`bytemuck` integrations | not built | **−** |
| `const _ = !0;` compatibility-mask syntax | not built | **−** |
| `serde` feature (`"A \| B"` human-readable string) | `AsTerm` analog (`feature = "syntax"`, hashtrinity's own serde-derive analog) instead of bridging to real `serde` | ✓ — different serialization system, same string format |

**A deliberate, verified deviation in `Debug`'s exact output — not an oversight.** The real crate
splits its generated type into an internal/public layer specifically so the CALLER's own
`#[derive(Debug)]` (real usage always supplies one — confirmed directly against the real crate:
`bitflags::bitflags!` with `#[derive(Debug, ...)]` on a set of `A | C` prints `Flags(A | C)`, the
outer tuple-struct format wrapping the hidden inner type's own baked-in `"A | C"`) composes with
the crate's own formatting. Replicating that split just to reproduce the `Outer(...)` wrapping
would double every type this macro generates for a cosmetic difference, so `Debug`/`Display` are
baked in directly here instead — giving the bare `"A | C"` (no type-name wrapping). The real
crate's own test suite's exact derive list (`#[derive(Debug, Clone, Copy, PartialEq, Eq,
PartialOrd, Ord, Hash)]`, `bitflags/src/tests/iter.rs`) does NOT port verbatim as a result: `Debug`
must be dropped from it here (baked in already; re-deriving it is `E0119`), while
`Clone`/`Copy`/`PartialEq`/`Eq`/`PartialOrd`/`Ord`/`Hash` all still need to be supplied by the
caller exactly as with the real crate (none are baked in — baking in ANY trait a caller might also
derive is `E0119`, verified both ways during development).

Proven: `tests/bitflags.rs` (16 cases — empty/all, contains/intersects, the four set-algebra ops
and their operator-overload equivalents, `from_bits` exact vs. truncate vs. retain, `from_name`,
the `Debug`/`Display` format including the declaration-order precedence rule for overlapping
multi-bit flags, `iter`/`iter_names`, `Extend`/`FromIterator` round-trip, `Ord`, and the `AsTerm`
round-trip under `feature = "syntax"`).

## `hex` → `src/hex.rs`

| real crate | hashtrinity `hex` | status |
|---|---|---|
| `encode`/`encode_upper` | same names | ✓ |
| `decode` | same name | ✓ |
| `encode_to_slice[_upper]` / `decode_to_slice` / `decode_in_slice` | same names | ✓ |
| `ToHex` / `FromHex` traits | same names, same blanket impls | ✓ |
| `FromHexError` (`InvalidHexCharacter`/`OddLength`/`InvalidStringLength`) | same variants, same `Display` text | ✓ |
| `#![no_std]` + `alloc`/`std` feature split | not applicable — `hashtrinity` is never `no_std` | ✓ (nothing to port; everything is always available) |
| `serde` feature (`#[serde(with = "hex")]`, a per-FIELD annotation) | `to_term`/`from_term` free functions (`feature = "syntax"`) — a per-TYPE-shaped round-trip, not a field annotation | **≈, different shape, named** |

Proven: `tests/hex.rs` — every case is checked against the real crate's OWN committed test vectors
(`rust-hex/src/lib.rs`'s `#[cfg(test)] mod test`, cloned for reference during development), not
just internal round-trips: `encode("foobar") == "666f6f626172"`, `decode("123") ==
Err(OddLength)`, `Vec::from_hex("66ag") == Err(InvalidHexCharacter { c: 'g', index: 3 })`, the
exact `FromHexError::Display` strings, etc.

## `base64` → `src/base64.rs`

Built from a measured need, not a hypothetical one: grepping every project that imports
`hashtrinity` (not just this workspace) for base64 usage turned up five independent
reimplementations — `base64::Engine` (the real crate) as a direct dependency in
`galvanize-k8s/kubeconfig.rs` (`STANDARD`) and `sang-codspeed/main.rs` (`URL_SAFE_NO_PAD`), plus
three hand-rolled decode/encode functions (`saga/helm.rs`, `saga/cozystack-provider/account.rs` —
near-identical decode-only copies — and `galvanize-template/filters.rs`'s standalone encode-only
`b64encode`). Exactly the multiple-independent-reimplementation pattern a masquerade exists to
close.

| real crate | hashtrinity `base64` | status |
|---|---|---|
| `Engine` trait (`encode`/`decode`) | same trait, same method names | ✓ |
| `GeneralPurpose` engine type | same name | ✓ |
| `engine::general_purpose::{STANDARD, STANDARD_NO_PAD, URL_SAFE, URL_SAFE_NO_PAD}` | same module path, same four presets | ✓ — covers both concrete usages found (`STANDARD`, `URL_SAFE_NO_PAD`) |
| `DecodeError` (`InvalidByte`/`InvalidLength`/`InvalidLastSymbol`/`InvalidPadding`) | same variants | ✓ for valid-input decoding and reject-malformed-input; **≈** for the exact variant on a few malformed-padding shapes (named below) |
| custom `Alphabet`/`GeneralPurposeConfig` builder | not built | **−** (nothing found needs a non-standard alphabet) |
| `encode_slice`/`decode_slice` (no-alloc, caller-owned buffer) | not built | **−** |

**Verified against the real crate directly** (a scratch crate depending on real `base64 = "0.22"`,
run side by side during development, not assumed from memory): every RFC 4648 test vector and
every concrete usage shape found round-trips identically. One honest, narrow gap: the specific
`DecodeError` variant for a malformed-padding input like `"Zm9v="` (a complete 4-symbol group plus
one stray trailing `=` — not a valid padding position) differs from the real crate's (`InvalidLength`
here vs. `InvalidByte` there) — real `base64` validates padding placement incrementally per
4-byte group; this validates by stripping trailing `=` first, and the two structurally disagree
only on inputs shaped like this one. Malformed input is never silently accepted either way, and
neither caller found (`galvanize-k8s`, `sang-codspeed`) matches on the specific variant — both
just `format!("{e}")` it.

Proven: `tests/base64.rs` (RFC 4648 canonical vectors for all four presets, the URL-safe alphabet
actually exercising `-`/`_` vs `+`/`/`, the two concrete consumer usage shapes verbatim, and the
malformed-input-is-always-rejected guarantee).

## `itertools` → `src/itertools.rs`

The `Itertools` trait (extends every `Iterator`) plus its supporting types — `Either`,
`EitherOrBoth`, `Position`, `MinMaxResult`, `ExactlyOneError`, `AllEqualValueError`, `FoldWhile`,
`GroupingMap`. ~110 of the real trait's ~150 methods are implemented (every one with well-defined,
stable-since-1.0 semantics); the module doc frames the whole surface as one of three shapes — NB
(absence: `unique`/`dedup`/`duplicates`/`positions`), B (pass-through: `map_into`/`update`), or B/U
(the merge: `merge`/`kmerge`/`zip_longest`/`chunk_by`/`into_group_map`/`counts` — literally
[`crate::FoldExt`]'s `count_by`/`group_by` wearing `HashMap`'s API instead of `Table`'s).

**Covered** (grouped by shape, not exhaustively listed — see the module's own doc comments for
every signature): the full `sorted*`/`k_smallest*`/`k_largest*`/`minmax*`/`position_*` families;
`counts`/`counts_by`/`into_group_map`/`into_group_map_by`/`into_grouping_map`/`into_grouping_map_by`;
`unique`/`unique_by`/`duplicates`/`duplicates_by`/`dedup`/`dedup_by`/`dedup_with_count`/
`dedup_by_with_count`; `all_equal`/`all_equal_value`/`all_unique`/`exactly_one`/`at_most_one`;
`chunk_by`/`group_by` (consecutive-run grouping — genuinely distinct from `into_group_map`, which
groups by key ANYWHERE in the stream; verified against the real crate directly, since conflating
the two would be a real bug, not a style choice); `tuple_windows`/`tuples` (2..=4-tuples);
`chunks`; `merge`/`merge_by`/`merge_join_by`/`kmerge`/`kmerge_by`; `interleave`/
`interleave_shortest`; `zip_longest`/`zip_eq`; `intersperse`/`intersperse_with`/`pad_using`;
`take_while_inclusive`/`take_while_ref`/`batching`/`coalesce`; `cartesian_product`/
`multi_cartesian_product`/`combinations`/`combinations_with_replacement`/`permutations`/`powerset`;
`with_position`/`positions`; `partition_map`/`partition_result`; `fold_while`/`fold1`/`tree_reduce`/
`tree_fold1`; `process_results`/`fold_ok`/`fold_options`/`filter_ok`/`filter_map_ok`/`map_ok`/
`flatten_ok`; `join`/`concat`/`collect_vec`/`collect_tuple`/`next_tuple`; `product1`/`sum1`;
`map_into`/`update`; `contains`/`find_or_first`/`find_or_last`/`find_position`; `dropping`/
`dropping_back`/`tail`; `multiunzip` (2..=6-tuples).

**Verified against the real crate directly** (a scratch crate depending on real `itertools =
"0.13"`, run side by side during development) for every ordering-sensitive case: `merge_join_by`'s
exact `EitherOrBoth` sequence, `kmerge` across multiple heads, `interleave`/`interleave_shortest`'s
exact alternation-and-stop behavior, `chunk_by`'s consecutive-only grouping, `duplicates`'
exactly-the-second-sighting rule, `dedup_with_count`, `pad_using`'s index continuation, `coalesce`,
and — the one real bug this caught — **`permutations`'s iteration order**: an early draft grouped
by combination first then permuted within each (`[1,2],[2,1],[1,3],[3,1],...]`), but the real crate
interleaves differently (`[1,2],[1,3],[2,1],[2,3],[3,1],[3,2]]` — pure lexicographic order of the
resulting sequences). Fixed by walking every full permutation of `0..n` in lex order and
deduplicating consecutive equal k-prefixes instead of generating per-combination.

**Deliberately simplified, named in the module doc:** `chunks`/`chunk_by` collect each
run/window eagerly into a `Vec` rather than the real crate's lazy shared-buffer `IntoChunks`/
`Chunk` and `GroupBy`/`Group` pair; `take_while_ref` clones ahead (needs `Self: Clone`) rather than
using a zero-copy `&mut Peekable`; `tuples`' trailing partial chunk is dropped rather than
recoverable via `.into_buffer()`; `ExactlyOneError` is a plain `Vec` capture, not itself a resumable
`Iterator`.

**Honest gaps — not built:** the `_with_hasher` parameterized-hasher variants (one hasher story
throughout, not pluggable); `array_combinations`/`array_combinations_with_replacement`/
`tuple_combinations`; `array_windows`/`circular_tuple_windows`/`circular_array_windows`;
`peeking_take_while`; `get`/`try_len`/`try_collect`/`next_array`/`collect_array`; `set_from`/
`strip_prefix`/`strip_prefix_by`; `RcIter`/`rciter`; `PeekNth`/`MultiPeek`/`Tee` in full generality;
the free-standing functions/macros (`izip!`/`iproduct!`, `repeat_n`, `iterate`, `diff`/
`assert_equal`).

Proven: `tests/itertools.rs` (31 cases spanning every group above, several asserting the exact
real-crate output verbatim rather than just internal consistency).

## `#[derive(Collapse)]` / `#[derive(Term)]` — the `serde_derive` structural analog

`hashtrinity_derive` generates, per struct: a columnar record table + zero-copy `TView`
(`Collapse`), and a `SyntaxTerm` round-trip (`Term`) — scalars, nested `Pod` structs, `String` →
`Ragged`, `Vec<U>` → `Sections`-of-sub-buffers via `CollapseElem` (nesting recurses to any depth),
enums → tag `Wire<u8>` + payload `Ragged`. `TView::get(i)` is the borrowed-record analog of
`#[serde(borrow)]`; the owned `to_vec()`-style reconstruction is the `deserialize`-to-`Vec<T>`
analog.

Proven: `tests/term_derive.rs`.

## The competitor scorecard — dev-dependencies, never a runtime dep, measured honestly

These sit in `[dev-dependencies]` (`Cargo.toml:24-40`) purely as comparison opponents — no feature
of `hashtrinity` replaces them, and none is a runtime dependency of the shipped crate. The core
table's opponents (`hashbrown`, `foldhash`, `rayon`, `bloomfilter`) have a full committed
scorecard in `BENCHMARK.md`, rerun in full for that document (~500 process launches); it is a
**mixed, not a clean-sweep** result, and names its own losses:

| opponent | role | verdict (per `BENCHMARK.md`) |
|---|---|---|
| `hashbrown` (keyed, as shipped) | the designed-face comparison | **`FreqMap` wins**: build −46…−49%, get-hit −15…−26%, RAM −32%, miss at parity |
| `hashbrown` (`Table`, exact/keyed face) | same opponent, the key-returning face | **wins** point-hits −14…−26%; **honestly loses** miss path +129…+189% (named as the accepted cut, not hidden — `GroupProbe` remedy is shelved, not shipped) |
| `foldhash` (hashbrown's default hasher) | HashDOS comparison | **wins**: `foldhash`'s `FixedState` blows up 48× under 12k adversarial keys; `Table` 1.3×, `CoordMap` 1.0× (`examples/redteam.rs`) |
| `hashbrown` fed our own fold as an identity hash (`hbid`, the steelman) | "is the *architecture* or the *implementation* what wins?" | **behind by 25–35%** on point ops — the architecture (route by fold, keep no key) is vindicated even in the opponent's own body, but `FreqLine`'s current implementation constants trail SwissTable's at identical shape (`GroupProbe` proves the shape equal; the gap is unclosed constant-factor work) |
| `rayon`-parallel hashbrown (`par_iter`/`par_values`) | bulk-read/reduce steelman | **beats** hashtrinity's own threaded `get_all` by ~2.5×, and beats `encircle` in-cache; hashtrinity only ties it at 4M-scale reduce (0.72 vs 0.67 ns/entry, inside noise) at ~70% of its CPU |
| `bloomfilter` (fp 10⁻⁹) | keyless-dedup steelman | **`FreqMap` wins** speed (55.0 vs 245.5 ns/item, 4.5× faster) and is exact-count-capable (Bloom isn't); Bloom is 5–20× smaller RAM and has a tighter false-positive rate — a real tradeoff, not a strict loss |
| `HashSet<u64>` over hashtrinity's own fold (a keyless steelman with no adversarial bound) | dedup | **beats `FreqMap` by 11%** — named as a real loss, not folded into the win column |

The codec-side opponents (`pco`, `fsst-rs`, `itoa`, `ryu`) have **no committed scorecard** —
they're runnable, not written up. Their own doc comments deliberately avoid a "beat" framing:
`examples/codec_shootout.rs` runs `encode_i64`/`bitpack_i64` against `pco::standalone` on
identical TPC-H-shaped integer columns (byte-exact round-trip asserted) but reports ratio/MB/s
side by side without declaring a winner; `examples/fsst_strings.rs` states outright "different
tradeoffs, both reported honestly" (FSST keeps per-string random access, `compress` gets a
stronger global model); `benches/vs_dtoa.rs`'s own doc says the comparison isn't even the same
output (bytes vs. decimal ASCII text) and that `dtoa`/`ryu` are "a small constant faster than std
here but still per-value decimal" — i.e. a real, not-fully-closed gap on their home turf.
`criterion` is the measurement harness itself, not a competitor.

**In short:** `hashtrinity` beats `hashbrown`+`foldhash` decisively on the faces it was built for
(opaque keyless ops, coordinate keys, HashDOS), loses two named races outright (`Table`'s miss
path vs. hashbrown, `FreqMap` vs. its own fold in a plain `HashSet<u64>`), sits behind on
implementation constants in one (`hbid`), and has not yet run the codec-side comparisons
(`pco`/`fsst-rs`/`itoa`/`ryu`) to a committed verdict at all.

## Honest gaps — named, not hidden

- **`base64`'s exact `DecodeError` variant can differ from the real crate's on a few
  malformed-padding shapes** — see the `base64` section above; valid-input decoding and
  reject-malformed-input are both verified, the specific error classification for pathological
  input isn't chased to full parity (no caller found needs it — both match on success/failure and
  `Display` text only). Its custom-alphabet builder and `encode_slice`/`decode_slice` aren't built.
- **`syn`'s full AST is not built.** `proc_masq::DeriveInput` covers what a derive macro needs
  (fields, generics, attrs); `ItemFn`/`ItemImpl`/expression parsing/etc. are not implemented.
- **`tokio` is masqueraded at its core only.** Multi-task `spawn`, timers, and `select!` are not
  built (`runtime.rs`'s own doc names this the next rung); `hyper`/`axum` are explicitly "next" in
  the same file's architecture diagram, not started.
- **`bitflags`'s signed-integer storage, `arbitrary`/`bytemuck` integrations, and `const _ = !0;`
  compatibility-mask syntax are not built** — see the `bitflags` section above for what's real vs.
  what's a deliberate, verified deviation (the `Debug` output's exact string).
- **`hex`'s `serde` feature is a different SHAPE, not a missing one** — real `#[serde(with =
  "hex")]` is a per-field annotation on someone else's derive; `hex::to_term`/`from_term` (under
  `feature = "syntax"`) are free functions a caller applies themselves, since hashtrinity's own
  `AsTerm` serde-analog operates per-type, not per-field.
