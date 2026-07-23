//! hashtrinity — a `K → V` table where the key is its own address.
//!
//! Not a wrapper over `std::HashMap`. One flat power-of-two array, one insert, and four merge
//! functions that pick what kind of table you get. No random seed, so the layout is deterministic.
//!
//! ## Feature flags
//!
//! | Feature | Deps | What it adds |
//! |---------|------|-------------|
//! | `codec` | — | Zero-copy wire format ([`codec::web`]), universal Term, integer column codec |
//! | `compress` | — | Context-mixing entropy coder ([`codec::cm`]) — subsumes gzip -9 |
//! | `syntax` | — | Collapsed syntax AST ([`codec::syntax`]) — JSON/BAML/CSV/TOON/POML/YAML surfaces |
//! | `derive` | hashtrinity_derive | `#[derive(Collapse)]` proc-macro for columnar zero-copy serialization |
//!
//! # One structure, four merges
//!
//! [`Table::insert_with`] is the only mutator: it merges the new value with whatever was already
//! there. The merge function is the *only* difference between a set, a map, a counter, and a graph:
//!
//! | table | methods                     | merge      | absent reads as |
//! |-------|-----------------------------|------------|-----------------|
//! | Set   | [`Table::mark`]/`has`       | `\|\|`     | `false`         |
//! | Map   | [`Table::put`]/`get`        | last write | `None`          |
//! | Count | [`Table::add`]/`count`      | `+`        | `0`             |
//! | Graph | [`Table::push`]/`neighbors` | append     | `[]`            |
//!
//! An absent key reads as the merge's identity, not a sentinel. Commutative merges (Set, Count) are
//! order-free, so their tables can be split across threads and recombined ([`Table::fuse`]); the
//! directional merges (Map, Graph) cannot.
//!
//! [`Table`] keeps the key (exact). Two keyless variants trade that for speed and footprint:
//! [`CoordMap`] for coordinate keys (the address regenerates the key), and [`FreqMap`] for opaque
//! keys it routes by fold (`2⁻⁶⁴` false-positive on non-members) — dedup / count / index.
//!
//! # Why it's fast
//!
//! The key is its own address when it can be. An integer key smaller than the array indexes directly
//! — no hash, no collision, one probe. Larger or byte keys fold to a 64-bit coordinate via `k·PHI`
//! (Fibonacci hashing) and take the top `bits` as the home slot; a collision re-addresses by the next
//! window of `k·PHI`. Multiply-by-odd is a bijection on 2⁶⁴, so distinct keys always separate within
//! `⌈64/bits⌉` steps — there is no key that can force a long probe chain, so HashDOS is impossible by
//! construction, not merely unlikely (`tests/hashdos.rs` is the red team). No SipHash tax.
//!
//! # Which face, and when — see `FACES.md`
//!
//! Two choices, every time: the **keystore** and the **face**. **Bulk work is parallel by default.**
//!
//! **Map (the trinity `x = B/U`), by what you need from a key:**
//!
//! | map | face | when | confirm |
//! |-----|------|------|---------|
//! | [`FreqMap`] | **NB** | join / count / dedup / cache / index — the analytical work | trusts the fold (`2^-64` false-positive) — the group probe |
//! | [`CoordMap`] | **B** | dense *coordinate* keys you must resolve EXACTLY, worst-probe-1 | the address round-trips (regenerates the key) |
//! | [`Table`] `Stored` | **B/U** | opaque keys you must resolve exactly OR read back | stores + compares the key |
//!
//! Default to **`FreqMap`** for the analytical faces (GROUP BY, JOIN, DISTINCT, counters): it is the
//! proven group-probe engine (`GroupProbe.lean` — uniform fold, 16-wide tag glance miss filter, bounded
//! terminal sweep), and `2^-64` is "never" on those workloads. Reach for `CoordMap`/`Table` only when a
//! `2^-64` false positive is unacceptable or you must recover the key.
//!
//! **Operation shape** (on any of them):
//!
//! | you have          | you want                | face |
//! |-------------------|-------------------------|------|
//! | one key           | its value               | [`get`](Table::get) / [`FreqMap::get`] |
//! | a stream of keys  | each value (materialize)| [`get_all`](Table::get_all) (threaded) |
//! | a stream of keys  | each value (visit)      | [`get_each`](Table::get_each) (pipelined) |
//! | a stream of keys  | one aggregate           | [`get_reduce`](Table::get_reduce) (threaded, fused) |
//! | the whole table   | one aggregate / argmin  | [`encircle`](Table::encircle) / [`encircle_floor`](Table::encircle_floor) |
//! | a stream of rows  | a per-key table (GROUP BY) | [`FreqMap::count_par`] (two-level parallel, group probe) |
//! | one row at a time | update a key            | [`add`](Table::add) / [`FreqMap::add`] |
//!
//! **Anti-patterns** (each produced a false "we lose"): `get_all(keys)…sum()` (materialize-then-fold) —
//! use [`get_reduce`](Table::get_reduce); a serial `for k { add(k,1) }` (or the [`FoldExt`] builders) as a *bulk* GROUP BY —
//! use [`FreqMap::count_par`]; `CoordMap` for a miss-heavy join — use [`FreqMap`] (its uniform fold has
//! no identity-home block); benchmarking any bulk pass single-threaded. If you're about to report a loss,
//! you have probably picked the wrong face — check the parallel group-probe one first. Full map: `FACES.md`.
//!
//! ```
//! use hashtrinity::FoldExt;
//! let freq = ["a", "b", "a"].iter().copied().count_by(|w| w);
//! assert_eq!(freq.count(&"a"), 2);
//! ```

#![warn(missing_docs)]
#![warn(clippy::pedantic)]
// The truncating/wrapping casts are the mechanism, not a bug: a fold *is* a `u64`→slot truncation and
// the coordinate math wraps mod 2⁶⁴ on purpose. The doc/style lints below are noise for this crate.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::must_use_candidate,
    clippy::doc_markdown,
    clippy::module_name_repetitions,
    clippy::missing_panics_doc,
    clippy::missing_errors_doc,
    clippy::similar_names,
    clippy::unreadable_literal,
    clippy::items_after_statements,
    clippy::too_many_lines,
    clippy::inline_always,
    clippy::wildcard_imports,
    clippy::many_single_char_names,
    clippy::cast_ptr_alignment
)]

use std::mem::MaybeUninit;

// codec is a secondary, non-default feature (the folded-in cerealize surface); its own doc pass is
// deferred, so the crate-wide missing_docs lint is relaxed for it rather than warn on internals.
#[cfg(feature = "codec")]
#[allow(missing_docs)]
pub mod codec;

/// `#[derive(Collapse)]` — hashtrinity's columnar (de)serialization, re-exported so consumers write
/// `use hashtrinity::Collapse;` without naming the proc-macro crate.
#[cfg(feature = "derive")]
pub use hashtrinity_derive::Collapse;

/// `#[derive(Term)]` — struct <-> `SyntaxTerm` (JSON/BAML/CSV/TOON/POML/YAML), the serde-derive analog for
/// the universal term (`codec::syntax`). Re-exported the same way `Collapse` is.
#[cfg(feature = "derive")]
pub use hashtrinity_derive::Term;

/// The `thiserror`/`anyhow` masquerade — zero-dependency replacements for both, sharing one flat
/// root: `Error` here is the **type** (anyhow's boxed dynamic error + context chain, [`error`]),
/// `Error` from `hashtrinity_derive` below is the **derive macro** (thiserror's `#[error("...")]`
/// subset). Different namespaces (macro vs. type), same identifier, zero conflict — see
/// [`error`]'s module doc for why a single crate can masquerade as both at once.
#[cfg(feature = "error")]
pub mod error;
#[cfg(feature = "error")]
pub use error::{Context, Error, Result};

/// `#[derive(Error)]` — the `thiserror` masquerade (`#[error("...")]`/`#[from]`/`#[source]`,
/// same attribute syntax). Available under either `derive` (bundled with `Collapse`/`Term`) or
/// `error` (bundled with the `anyhow` masquerade above) — same underlying macro either way.
#[cfg(any(feature = "derive", feature = "error"))]
pub use hashtrinity_derive::Error;

/// The `bitflags` masquerade — `bitflags!` generates the same public API as the real crate.
/// Zero dependencies; see the module doc for what's ported.
#[cfg(feature = "bitflags")]
#[allow(missing_docs)]
pub mod bitflags;

/// The `hex` masquerade — encode/decode hex strings, the same public API as the real crate.
/// Zero dependencies; see the module doc for what's ported.
#[cfg(feature = "hex")]
#[allow(missing_docs)]
pub mod hex;

/// The `base64` masquerade — the same `Engine` API as the real crate. Zero dependencies; see the
/// module doc for what's ported.
#[cfg(feature = "base64")]
#[allow(missing_docs)]
pub mod base64;

/// The `itertools` masquerade — the `Itertools` trait extending every `Iterator`, plus its
/// supporting types. Zero dependencies; see the module doc for what's ported.
#[cfg(feature = "itertools")]
#[allow(missing_docs)]
pub mod itertools;

/// The `validator` masquerade — `#[derive(Validate)]` + `#[validate(...)]` field attributes.
/// Zero dependencies; see the module doc for what's ported.
#[cfg(feature = "validate")]
pub mod validate;

/// `#[derive(Validate)]` — the `validator` masquerade, re-exported so consumers write
/// `use hashtrinity::Validate;` without naming the proc-macro crate. The real `validator` crate's
/// own `Validate` is BOTH a derive macro and the trait it implements, one name, one import; this
/// re-exports both under the same identifier the same way `Error` already does above (macro
/// namespace vs. type namespace, zero conflict) — a caller writing `use hashtrinity::Validate;`
/// gets the derive AND `.validate()` from one line, matching the real crate's ergonomics exactly.
#[cfg(feature = "validate")]
pub use hashtrinity_derive::Validate;
#[cfg(feature = "validate")]
pub use validate::{Validate, ValidationError, ValidationErrors};

/// The `utoipa` masquerade — `#[derive(ToSchema)]`/`#[derive(IntoParams)]`/
/// `#[utoipa::path(...)]`/`#[derive(OpenApi)]`, built on `codec::syntax`'s existing
/// `SyntaxTerm`/`render_surface` (no new type system). Zero dependencies; see the module doc.
#[cfg(feature = "openapi")]
pub mod openapi;

/// `#[derive(ToSchema)]`/`#[derive(IntoParams)]` — re-exported so consumers write
/// `use hashtrinity::{ToSchema, IntoParams};` without naming the proc-macro crate. Each name is
/// BOTH the derive macro and the trait it implements, same identifier from two different paths,
/// zero conflict (macro namespace vs. type namespace — the same trick `Validate` uses above).
#[cfg(feature = "openapi")]
pub use hashtrinity_derive::{IntoParams, ToSchema};
#[cfg(feature = "openapi")]
pub use openapi::{IntoParams, ToSchema};

// proc-macro/reactor/runtime are secondary, non-default features; their own doc/style pass is
// deferred, same precedent as codec above.
#[cfg(feature = "proc-macro")]
#[allow(
    missing_docs,
    clippy::pedantic,
    clippy::should_implement_trait,
    clippy::redundant_closure
)]
pub mod proc_masq;

#[cfg(feature = "reactor")]
#[allow(missing_docs, clippy::pedantic, clippy::should_implement_trait)]
pub mod reactor;

#[cfg(feature = "runtime")]
#[allow(missing_docs, clippy::pedantic)]
pub mod runtime;

pub mod seed;
pub use seed::{CoordSeed, PHI_INV};

// The ML primitives (emit·carrier·fold — simt/simt_nn/gpu, gptq/seal, foldtrain/foldnet/ridgefold/
// finetune/countlm) and the serving surface were carved out of this core into the `modelfold` and
// `servefold` crates. hashtrinity is the K→V Table and its faces, nothing model-specific.

mod par;

/// Golden ratio · 2⁶⁴ — the Fibonacci-hashing multiplier. Odd, so `c ↦ c·PHI` is a bijection on 2⁶⁴
/// and loses nothing: splitting `c·PHI` into (top `bits` = home slot | low bits = residual) is
/// reversible. Public so the [`seed`] codec can store just the residual and regrow the coordinate.
pub const PHI: u64 = 0x9E37_79B9_7F4A_7C15;

// ── Coord: the key's 64-bit address. ─────────────────────────────────────────────────────────

/// A key's 64-bit address. Integers are their own coordinate (a direct, collision-free index);
/// byte/opaque keys fold to one. This is the only thing the table needs to place a key.
pub trait Coord {
    /// This key's 64-bit address.
    fn coord(&self) -> u64;
}

macro_rules! int_coord {
    ($($t:ty),*) => {$( impl Coord for $t {
        #[inline] fn coord(&self) -> u64 { *self as u64 } // an integer is already its own address
    } )*};
}
int_coord!(u8, u16, u32, u64, usize, i8, i16, i32, i64, isize);

/// Keys whose coordinate *is* their identity — integers, where `from_coord(k.coord()) == k`. If the
/// address round-trips to the key, the key never has to be stored: it regenerates from the slot it
/// sits in ([`Regen`]). Opaque keys (`str`/`String`) fold lossily and have no inverse, so their key
/// must be kept ([`Stored`]). Storing a key that could regenerate is wasted space and a wasted write.
pub trait CoordInv: Coord + Sized {
    /// `from_coord(k.coord()) == k` for every `k`.
    fn from_coord(c: u64) -> Self;
}
macro_rules! int_coord_inv {
    ($($t:ty),*) => {$( impl CoordInv for $t {
        #[inline] fn from_coord(c: u64) -> Self { c as Self } // two's complement makes `as u64` round-trip
    } )*};
}
int_coord_inv!(u8, u16, u32, u64, usize, i8, i16, i32, i64, isize);

// ── KeyStore: how a key's identity is held, or regenerated. ────────────────────────────────────

/// How a table holds each key's identity. Opaque keys are stored ([`Stored`]); coordinate keys
/// regenerate from the address and store nothing ([`Regen`]). `Key<'a>` is a borrow when stored, an
/// owned key when regenerated.
pub trait KeyStore<K: Coord>: Sized {
    /// True when keys regenerate from the address ([`Regen`]) instead of being stored ([`Stored`]).
    /// Selects key *storage* only — never the read algorithm (there is one probe). `get_exact`
    /// uses it to skip the redundant key compare (`CoordinateReadout.exact_read_is_read`).
    const REGEN: bool = false;
    /// The key as read back — `&K` when stored, `K` (regenerated) when not.
    type Key<'a>
    where
        Self: 'a,
        K: 'a;
    /// Allocate a store for `n` slots.
    fn alloc(n: usize) -> Self;
    /// Record slot `i`'s key (Stored: keep it; Regen: a no-op — the address carries it).
    fn set(&mut self, i: usize, k: K);
    /// The key at slot `i` — borrowed if stored, regenerated from `coord` if not.
    fn key(&self, i: usize, coord: u64) -> Self::Key<'_>;
    /// Whether slot `i` holds key `q` (an exact compare; trivially true on the Regen path).
    fn matches(&self, i: usize, coord: u64, q: &K) -> bool;
    /// Move slot `i`'s key into slot `j` of `dst` (used while growing).
    fn migrate(&mut self, i: usize, dst: &mut Self, j: usize);
    /// Move slot `i`'s key out (Stored: take it; Regen: regenerate it).
    fn take_key(&mut self, i: usize, coord: u64) -> K;
    /// Clone the LIVE keys (`is_live(coords[i])` — excludes `EMPTY` and a removed slot's `TOMB`)
    /// into a fresh store. Liveness is the caller's coordinate line — the store carries no
    /// discriminant of its own (see [`Stored`]).
    #[must_use]
    fn clone_live(&self, coords: &[u64]) -> Self
    where
        K: Clone;
    /// Drop the LIVE keys. Called by `Table`'s `Drop`; a no-op when `K` has no destructor or
    /// nothing is stored.
    fn drop_live(&mut self, coords: &[u64]);
}

/// Stores each key in a bare `MaybeUninit<K>` slot — for opaque keys whose fold has no inverse.
///
/// No `Option`, no per-slot clearing: the key store rides the SAME invariant as the value array —
/// **`keys[i]` is initialized iff `coords[i]` is live** (neither `EMPTY` nor a tombstone) — so
/// allocation writes nothing
/// (`OpaqueBuildDecomposition.slot_tax_exact`: per-slot clearing is a named, removable build
/// cost; this is the move that removed the `Option<V>` discriminant, applied to `K`). Liveness
/// lives in the coordinate line, so `clone_live`/`drop_live` take it from the caller.
///
/// One documented tradeoff: if a user merge `f` panics inside `insert_with`, the slot's coord is
/// blanked for the duration (so the VALUE cannot double-drop) and the stored key is skipped by
/// `drop_live` — the key LEAKS on that panic path. Memory-safe, never UB; the price of carrying
/// no discriminant.
pub struct Stored<K>(Box<[MaybeUninit<K>]>);

impl<K> std::fmt::Debug for Stored<K> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Stored({} slots)", self.0.len())
    }
}

impl<K: Coord + Eq> KeyStore<K> for Stored<K> {
    type Key<'a>
        = &'a K
    where
        K: 'a;
    #[inline]
    fn alloc(n: usize) -> Self {
        // like `vals`: reserve, never initialize — no per-slot write at build time
        Stored(
            std::iter::repeat_with(MaybeUninit::uninit)
                .take(n)
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        )
    }
    #[inline]
    fn set(&mut self, i: usize, k: K) {
        // only ever called on a previously-EMPTY slot — nothing to drop
        unsafe { *self.0.get_unchecked_mut(i) = MaybeUninit::new(k) };
    }
    #[inline]
    fn key(&self, i: usize, _coord: u64) -> &K {
        // SAFETY: only called on an occupied slot — the invariant says initialized.
        unsafe { self.0.get_unchecked(i).assume_init_ref() }
    }
    #[inline]
    fn matches(&self, i: usize, _coord: u64, q: &K) -> bool {
        // SAFETY: only called on an occupied slot (after a successful probe).
        unsafe { self.0.get_unchecked(i).assume_init_ref() == q }
    }
    #[inline]
    fn migrate(&mut self, i: usize, dst: &mut Self, j: usize) {
        // SAFETY: src occupied ⇒ initialized; the caller blanks src's coord, so src's Drop skips it.
        unsafe {
            *dst.0.get_unchecked_mut(j) =
                MaybeUninit::new(self.0.get_unchecked(i).assume_init_read());
        };
    }
    #[inline]
    fn take_key(&mut self, i: usize, _coord: u64) -> K {
        // SAFETY: occupied ⇒ initialized; the caller blanks the coord, so Drop skips it.
        unsafe { self.0.get_unchecked_mut(i).assume_init_read() }
    }
    fn clone_live(&self, coords: &[u64]) -> Self
    where
        K: Clone,
    {
        let mut out = <Self as KeyStore<K>>::alloc(coords.len());
        for (i, c) in coords.iter().enumerate() {
            if is_live(*c) {
                // SAFETY: live coord ⇒ this slot's key initialized (a tombstone's key was already
                // taken by `remove` and must NOT be read again); writing an uninit slot.
                unsafe {
                    *out.0.get_unchecked_mut(i) =
                        MaybeUninit::new(self.0.get_unchecked(i).assume_init_ref().clone());
                };
            }
        }
        out
    }
    fn drop_live(&mut self, coords: &[u64]) {
        if std::mem::needs_drop::<K>() {
            for (i, c) in coords.iter().enumerate() {
                if is_live(*c) {
                    // SAFETY: the invariant — live coord ⇒ key initialized, dropped once. A
                    // tombstone's key was already moved out by `remove`; dropping it again here
                    // would be a double-drop, so it must be excluded (not just != EMPTY).
                    unsafe { self.0.get_unchecked_mut(i).assume_init_drop() };
                }
            }
        }
    }
}

/// Stores nothing: the key is `from_coord` of the slot's coordinate. For integer keys the address
/// *is* the key, so build writes one array instead of two and the table is smaller.
#[derive(Clone, Debug, Default)]
pub struct Regen<K>(std::marker::PhantomData<K>);

impl<K: CoordInv + Eq> KeyStore<K> for Regen<K> {
    const REGEN: bool = true; // coordinate keys: the address round-trips, nothing stored
    type Key<'a>
        = K
    where
        K: 'a;
    #[inline]
    fn alloc(_n: usize) -> Self {
        Regen(std::marker::PhantomData)
    }
    #[inline]
    fn set(&mut self, _i: usize, _k: K) {} // the address is the key — nothing to store
    #[inline]
    fn key(&self, _i: usize, coord: u64) -> K {
        K::from_coord(coord)
    }
    #[inline]
    fn matches(&self, _i: usize, coord: u64, q: &K) -> bool {
        K::from_coord(coord) == *q
    }
    #[inline]
    fn migrate(&mut self, _i: usize, _dst: &mut Self, _j: usize) {} // regenerated in the new table
    #[inline]
    fn take_key(&mut self, _i: usize, coord: u64) -> K {
        K::from_coord(coord)
    }
    #[inline]
    fn clone_live(&self, _coords: &[u64]) -> Self
    where
        K: Clone,
    {
        Regen(std::marker::PhantomData) // nothing stored, nothing to clone
    }
    #[inline]
    fn drop_live(&mut self, _coords: &[u64]) {} // nothing stored, nothing to drop
}
impl Coord for u128 {
    #[inline]
    fn coord(&self) -> u64 {
        (*self as u64) ^ ((*self >> 64) as u64)
    }
}
impl Coord for i128 {
    #[inline]
    fn coord(&self) -> u64 {
        (*self as u128).coord()
    }
}
impl Coord for char {
    #[inline]
    fn coord(&self) -> u64 {
        *self as u64 // a codepoint is already an address
    }
}
impl Coord for bool {
    #[inline]
    fn coord(&self) -> u64 {
        *self as u64
    }
}

/// The 128-bit golden constant's low half — odd, so the pair `(PHI, PHI_HI)` is a unit mod `2^128`
/// (`FoldDepth.mulUnit_bijective`). The second seed of the folded multiply.
const PHI_HI: u64 = 0xF39C_C060_5CED_C835;

/// **The folded multiply — one boundary, a counted `2^64`-to-one fiber
/// (`FoldDepth.xorHalves_balanced`).** `hi ⊕ lo` of the full 64×64→128 product: ONE `mulx`, consuming 128 bits
/// of input where the `wrapping_mul(PHI)` chain consumed 64. The `hi ⊕ lo` reduction is EXACTLY
/// `2^64`-to-one — a COUNTED balance (proven), not a hoped-for ARX distribution — and the full-width
/// multiply admits no closed-form collision family (`golden128_breaks_the_exploit`). This is
/// foldhash's core, here the proven-balanced boundary x = B/U always pointed at.
#[inline]
fn folded_mul(a: u64, b: u64) -> u64 {
    let wide = (a as u128).wrapping_mul(b as u128);
    (wide as u64) ^ ((wide >> 64) as u64)
}

/// Fold bytes to a coordinate — for keys that aren't already addresses.
///
/// **The golden-128 fold (`FoldDepth.golden128_fold_forced`).** The residual was one serial
/// multiply of gap; the two-sheet fold could not beat the m=3 floor (`three_words_tie`) because it
/// stayed at 8 bytes per `·PHI` with a rotate/xor/branch around each. This folds 16 bytes per
/// `folded_mul` — twice the input per multiply, and each `folded_mul` is a single `mulx` with none
/// of that scaffolding. A ≤16-byte key is ONE folded multiply; the benchmark's 17–24-byte key is
/// two; both far fewer instructions than the striped chain. Each `folded_mul` is the proven
/// counted-`2^64`-fiber boundary (`xorHalves_balanced`); keys ≤ 15 bytes pack injectively and
/// separate EXACTLY (`pack_injective` — the `2^-64` tradeoff is a long-key statement only).
/// Measured: all six FreqMap-vs-hashbrown quadrants win, the in-cache-miss residual (once +28%,
/// last +9%) now −3%. Everything proven downstream of the u64 (routing, descent, hashdos) untouched.
#[inline]
fn fold_bytes(b: &[u8]) -> u64 {
    let len = b.len();
    let seed = PHI ^ (len as u64).wrapping_mul(PHI_HI); // length differentiates, folded in below
    if len >= 8 {
        return if len <= 16 {
            // two overlapping words, ONE folded multiply (16 bytes → 64 bits, was 2 muls striped).
            let a = u64::from_le_bytes(b[..8].try_into().unwrap());
            let c = u64::from_le_bytes(b[len - 8..].try_into().unwrap()); // overlap, no copy
            folded_mul(a ^ seed, c ^ PHI_HI)
        } else if len <= 24 {
            // three words, TWO folded multiplies run INDEPENDENTLY (`FoldDepth.synthFold`): `s0`
            // reads the head, `s1` reads the tail, neither reads the other's output — serial multiply
            // depth 1 not 2 (`parallel_split_is_shallower`), which fills the multiply port instead of
            // stalling on the chain (throughput, the FreqMap workload). They join by the two-sheet's
            // asymmetric rotate-xor (zero multiplies, `combine2_order_sensitive` — deferred into the
            // probe's `·PHI`). Security is unchanged: every word still passes a multiply, so the
            // `(a⊕k,mid⊕k,c⊕k)` family that collides a linear recombine dies at each sheet's
            // `folded_mul`, and the single join stays safe to leave multiply-free
            // (`synth_breaks_the_exploit`).
            let a = u64::from_le_bytes(b[..8].try_into().unwrap());
            let mid = u64::from_le_bytes(b[8..16].try_into().unwrap());
            let c = u64::from_le_bytes(b[len - 8..].try_into().unwrap());
            let s0 = folded_mul(a ^ seed, mid ^ PHI_HI);
            let s1 = folded_mul(c ^ seed, mid ^ PHI_HI);
            s0.rotate_left(5) ^ s1
        } else {
            // > 24 bytes: nonlinear 16-byte-block accumulator (half the per-word chain's depth,
            // every word through a multiply, NO linear family).
            let mut acc = seed;
            let mut s = b;
            while s.len() > 16 {
                let x = u64::from_le_bytes(s[..8].try_into().unwrap());
                let y = u64::from_le_bytes(s[8..16].try_into().unwrap());
                acc = folded_mul(acc ^ x, y ^ PHI_HI);
                s = &s[16..];
            }
            let x = u64::from_le_bytes(b[len - 16..len - 8].try_into().unwrap()); // overlap tail
            let y = u64::from_le_bytes(b[len - 8..].try_into().unwrap());
            folded_mul(acc ^ x, y ^ PHI_HI)
        };
    }
    // short keys (< 8 bytes): pack overlapping reads, light mix; the probe supplies the multiply.
    let raw = if len >= 4 {
        let lo = u32::from_le_bytes(b[..4].try_into().unwrap()) as u64;
        let hi = u32::from_le_bytes(b[len - 4..].try_into().unwrap()) as u64;
        (lo << 32) | hi
    } else if len > 0 {
        (b[0] as u64) | ((b[len / 2] as u64) << 16) | ((b[len - 1] as u64) << 32)
    } else {
        0
    };
    let x = raw ^ seed;
    x ^ (x >> 32)
}

impl Coord for str {
    #[inline]
    fn coord(&self) -> u64 {
        fold_bytes(self.as_bytes())
    }
}
impl Coord for String {
    #[inline]
    fn coord(&self) -> u64 {
        fold_bytes(self.as_bytes())
    }
}
impl Coord for [u8] {
    #[inline]
    fn coord(&self) -> u64 {
        fold_bytes(self)
    }
}
impl<T: Coord + ?Sized> Coord for &T {
    #[inline]
    fn coord(&self) -> u64 {
        (**self).coord()
    }
}
impl<A: Coord, B: Coord> Coord for (A, B) {
    #[inline]
    fn coord(&self) -> u64 {
        self.0.coord().wrapping_mul(PHI) ^ self.1.coord()
    }
}
impl<A: Coord, B: Coord, C: Coord> Coord for (A, B, C) {
    #[inline]
    fn coord(&self) -> u64 {
        (self.0.coord().wrapping_mul(PHI) ^ self.1.coord()).wrapping_mul(PHI) ^ self.2.coord()
    }
}

// ── The table: coordinates + values + (for opaque keys) a tag line and a key store. ────────────

/// The empty-slot marker. A live coordinate never equals it: [`Table::coord_of`] maps the one
/// colliding value aside, so `coord == EMPTY` unambiguously means "empty".
const EMPTY: u64 = u64::MAX;

/// Linear-prefix width of the probe ([`Table::descend`]): 8 `u64` coordinates = one 64-byte cache
/// line. The collision walk's first `LINEAR_G` steps are contiguous (`home + j`), so a miss or short
/// chain touches one coordinate line instead of one scattered line per radix step
/// (`RadixDescent.linear_prefix_chain_separates`).
const LINEAR_G: u32 = 8;

/// Deleted-slot marker (a tombstone), distinct from `EMPTY`. A removed slot's coordinate is set to
/// `TOMB`: it is neither a live coordinate (`coord_of` nudges those away) nor `EMPTY`, so every probe
/// walks *through* it (chains stay intact — see `probe`) while a resize reclaims it. Its value is
/// uninitialized, exactly like an `EMPTY` slot — the liveness invariant below excludes it. There is
/// no tag line for a tombstone to mark (see [`Table`]'s doc): the coordinate alone carries it.
const TOMB: u64 = EMPTY - 1;

/// A slot holds an initialized value iff its coordinate is neither `EMPTY` nor `TOMB`. This is the one
/// invariant every `unsafe` value read rests on; with deletions it replaces the old `!= EMPTY` test.
#[inline]
fn is_live(c: u64) -> bool {
    c != EMPTY && c != TOMB
}

/// `K -> V`. The slot's coordinate is the identity, the filter, and the occupancy flag at once:
/// `coord == wanted` is a hit (no key deref, no string compare) and `coord == EMPTY` is empty.
/// Values live in a parallel array so a probe can scan a tight coordinate line without dragging
/// payloads through cache; the key (when stored) lives in a third array, off the hot path.
///
/// No `Option` anywhere — the coordinate already says whether the slot is live, so each slot is
/// 8 bytes of coordinate, and value/key are touched only after a match. `Drop`/`Clone` walk the
/// live slots by hand. All the `unsafe` rests on ONE invariant, upheld at every write:
/// **`vals[i]` (and, for `Stored`, `keys[i]`) is initialized iff `coords[i]` is live**
/// ([`is_live`] — neither `EMPTY` nor a [`remove`](Self::remove)d slot's `TOMB` tombstone).
///
/// There is no tag line. The lossy 7-bit tag (SwissTable h2) is argued against by construction
/// (`CoordinateReadout.readout_beats_compare_by_construction`: a non-injective fingerprint cannot
/// confirm a hit; the full coordinate can, at zero key accesses) and its one measured win — the
/// opaque-key miss stream — is not a workload the framework runs. The probe is the pure radix
/// descent; its first two steps are the spinor readout (see [`Table::get`]).
pub struct Table<K, V, KS = Stored<K>>
where
    K: Coord,
    KS: KeyStore<K>,
{
    coords: Box<[u64]>, // identity + occupancy; coord == EMPTY ⇒ empty, value uninit
    vals: Box<[MaybeUninit<V>]>, // payloads; initialized exactly where coords[i] != EMPTY
    keys: KS,           // the identity store — a vector (Stored) or nothing (Regen)
    bits: u32,
    len: usize,   // live entries (excludes tombstones)
    tombs: usize, // deleted-but-not-yet-reclaimed slots; cleared on resize
    _k: std::marker::PhantomData<K>,
}

/// Values AND stored keys are `MaybeUninit`, so drop exactly the live ones (`coord != EMPTY`).
/// No-op for types without destructors, the common integer case.
impl<K: Coord, V, KS: KeyStore<K>> Drop for Table<K, V, KS> {
    fn drop(&mut self) {
        if std::mem::needs_drop::<V>() {
            for (c, v) in self.coords.iter().zip(self.vals.iter_mut()) {
                if is_live(*c) {
                    // SAFETY: the invariant — live coord ⇒ value initialized.
                    unsafe { v.assume_init_drop() };
                }
            }
        }
        // the key store rides the same invariant; internally gated on needs_drop::<K>
        let coords = std::mem::take(&mut self.coords);
        self.keys.drop_live(&coords);
    }
}

/// Copy live values and keys through `Clone`, leave empty slots uninitialized.
impl<K: Coord + Clone, V: Clone, KS: KeyStore<K>> Clone for Table<K, V, KS> {
    fn clone(&self) -> Self {
        let coords = self.coords.clone();
        let vals = self
            .coords
            .iter()
            .zip(self.vals.iter())
            .map(|(c, v)| {
                if is_live(*c) {
                    // SAFETY: the invariant — live coord ⇒ value initialized.
                    MaybeUninit::new(unsafe { v.assume_init_ref() }.clone())
                } else {
                    MaybeUninit::uninit()
                }
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Table {
            keys: self.keys.clone_live(&self.coords),
            coords,
            vals,
            bits: self.bits,
            len: self.len,
            tombs: self.tombs,
            _k: std::marker::PhantomData,
        }
    }
}

/// Show the shape (bits/len/capacity), not the raw slots.
impl<K: Coord, V, KS: KeyStore<K>> std::fmt::Debug for Table<K, V, KS> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Table")
            .field("bits", &self.bits)
            .field("len", &self.len)
            .field("capacity", &self.coords.len())
            .finish_non_exhaustive()
    }
}

/// A table for coordinate keys ([`CoordInv`], integers): the key regenerates from the address, so no
/// key array. Builds a big map faster than hashbrown (no key writes) and uses less memory.
pub type CoordMap<K, V> = Table<K, V, Regen<K>>;

impl<K: Eq + Coord, V, KS: KeyStore<K>> Default for Table<K, V, KS> {
    fn default() -> Self {
        Self::with_bits(3)
    }
}

/// THE one sizing: the grow law (7/8 headroom) applied at construction — the next power of two
/// holding `cap` keys under the grow threshold. No extra doubling, no second load factor:
/// `LoadFactorFrontier` proves there is no magic load factor, and the measured frontier
/// (BENCHMARK.md §Discharged inequalities) showed the old `+1` doubling losing the 1M build AND
/// the 1M hit stream (footprint beats probe length out of cache, `CoordinateReadout.footprint_mono`)
/// while winning only sub-millisecond in-cache hits. One law, stated once, same for both key species.
#[inline]
fn bits_for(cap: usize) -> u32 {
    let need = cap.saturating_mul(8) / 7 + 1;
    (usize::BITS - need.max(8).next_power_of_two().leading_zeros() - 1).max(3)
}

/// Bits for a slot line of at least `slots` (the next power of two ≥ `slots`). Used by [`FreqMap`],
/// which sizes its oversize directly — the oversize is its own headroom, no extra grow factor.
#[inline]
fn bits_for_slots(slots: usize) -> u32 {
    (usize::BITS - slots.max(8).next_power_of_two().leading_zeros() - 1).max(3)
}

/// Constructors for the default (opaque-key) table — keys stored. Concrete `Stored` so `Table::new()`
/// is unambiguous; for coordinate keys use [`CoordMap`]'s constructors, which store no key.
impl<K: Eq + Coord, V> Table<K, V, Stored<K>> {
    /// An empty table (8 slots; grows as needed).
    pub fn new() -> Self {
        Self::with_bits(3) // 8 slots
    }

    /// An empty table presized to hold `cap` keys without growing.
    pub fn with_capacity(cap: usize) -> Self {
        Self::with_bits(bits_for(cap))
    }
}

/// Constructors for a [`CoordMap`] — coordinate keys, no key array (regenerated from the address).
impl<K: CoordInv + Eq, V> Table<K, V, Regen<K>> {
    /// An empty coordinate map. The key regenerates from the address — nothing but the coordinate stored.
    pub fn coordinate() -> Self {
        Self::with_bits(3)
    }
    /// A coordinate map sized for `cap` keys — the same one sizing as [`Table::with_capacity`].
    pub fn coordinate_with_capacity(cap: usize) -> Self {
        Self::with_bits(bits_for(cap))
    }
}

impl<K: Coord + Eq + Copy + Sync> FreqMap<K, i64> {
    /// **The parallel two-level GROUP BY count**, on the group-probe (NB) engine (`GroupProbe.lean`:
    /// uniform golden fold ⇒ no identity-home block, 16-wide tag glance ⇒ miss filter, bounded
    /// terminal sweep). Partition `keys` by home bucket (top bits of `k·PHI` — balanced, no hot
    /// bucket, `RadixDescent.home_balanced`), then aggregate each bucket into its own `FreqMap`
    /// across the pool. Buckets hold disjoint keys ⇒ **no merge**: a key is in exactly one returned
    /// map and `∑ maps[b].get(k)` is its count — the disjoint-fold case of
    /// `SharedFold.interleave_exact` (independent per-bucket folds, any schedule, exact).
    /// Below the crossover (small `n` / single core —
    /// `GatherCrossover`) it falls back to one serial aggregation. HashDOS-immune
    /// (`Security/AggregationBound`); `2^-64` fold-collision fp (the join/count use case).
    #[must_use]
    pub fn count_par(keys: &[K]) -> Vec<Self> {
        let pool = par::Pool::global();
        let w = pool.width();
        let n = keys.len();
        // Serial fallback below the crossover: one map, no partition cost.
        if w <= 1 || n < (1 << 15) {
            let mut m = Self::with_capacity(n);
            for &k in keys {
                m.add(&k, 1);
            }
            return vec![m];
        }
        const BBITS: u32 = 8; // 256 home buckets
        let b = 1usize << BBITS;
        let chunk = n.div_ceil(w);
        // Bucket = the TOP BBITS of the Fibonacci-spread coord (`c·PHI`) — `home_balanced` spread
        // (raw `coord()` is the identity for integers, top bits 0 ⇒ all in bucket 0; the `·PHI` fixes it).
        #[inline]
        fn home(c: u64) -> usize {
            (c.wrapping_mul(PHI) >> (64 - BBITS)) as usize
        }

        // Phase 1 — per-worker per-bucket histogram (row t = counts[t*b .. t*b+b]).
        let mut counts = vec![0u32; w * b];
        let cptr = par::SendPtr(counts.as_mut_ptr());
        pool.dispatch(w, |t| {
            let (lo, hi) = (t * chunk, ((t + 1) * chunk).min(n));
            let mut local = vec![0u32; b];
            for &k in &keys[lo..hi] {
                local[home(k.coord())] += 1;
            }
            for (j, &c) in local.iter().enumerate() {
                // SAFETY: task t owns row t (disjoint by t); barrier orders before the read below.
                unsafe { *cptr.add(t * b + j) = c };
            }
        });
        // Prefix sums (serial, w*b work): contiguous bucket ranges + each (worker,bucket) write offset.
        let mut bstart = vec![0usize; b + 1];
        for j in 0..b {
            let s: usize = (0..w).map(|t| counts[t * b + j] as usize).sum();
            bstart[j + 1] = bstart[j] + s;
        }
        let mut woff = vec![0usize; w * b];
        for j in 0..b {
            let mut acc = bstart[j];
            for t in 0..w {
                woff[t * b + j] = acc;
                acc += counts[t * b + j] as usize;
            }
        }

        // Phase 2 — parallel scatter into `routed`, grouped by bucket (disjoint offset ranges ⇒ no
        // contention). `K: Copy`, so writing uninitialised slots by pointer then `set_len` is sound.
        let mut routed: Vec<K> = Vec::with_capacity(n);
        let rptr = par::SendPtr(routed.as_mut_ptr());
        let woff_ref = &woff;
        pool.dispatch(w, |t| {
            let (lo, hi) = (t * chunk, ((t + 1) * chunk).min(n));
            let mut off: Vec<usize> = (0..b).map(|j| woff_ref[t * b + j]).collect();
            for &k in &keys[lo..hi] {
                let j = home(k.coord());
                // SAFETY: prefix-summed offsets are disjoint across (t,j); each slot written once.
                unsafe { *rptr.add(off[j]) = k };
                off[j] += 1;
            }
        });
        // SAFETY: every slot 0..n was written exactly once by phase 2 (Σ counts = n).
        unsafe { routed.set_len(n) };

        // Phase 3 — aggregate each bucket into its own group-probe map, in parallel (disjoint keys
        // ⇒ no merge; schedule-free, `Web.preduceAt_schedule_free`). Static bucket chunks per worker.
        let mut maps: Vec<Self> = (0..b).map(|_| Self::with_capacity(0)).collect();
        let mptr = par::SendPtr(maps.as_mut_ptr());
        let bstart_ref = &bstart;
        let routed_ref = &routed;
        let bchunk = b.div_ceil(w);
        pool.dispatch(w, |t| {
            for j in (t * bchunk)..((t + 1) * bchunk).min(b) {
                let (lo, hi) = (bstart_ref[j], bstart_ref[j + 1]);
                let mut m = Self::with_capacity(hi - lo);
                for &k in &routed_ref[lo..hi] {
                    m.add(&k, 1);
                }
                // SAFETY: task t owns bucket range [t*bchunk,..); disjoint j ⇒ disjoint maps[j].
                unsafe { *mptr.add(j) = m };
            }
        });
        maps
    }
}

impl<K: Eq + Coord, V, KS: KeyStore<K>> Table<K, V, KS> {
    fn with_bits(bits: u32) -> Self {
        let n = 1usize << bits;
        Table {
            coords: vec![EMPTY; n].into_boxed_slice(),
            vals: std::iter::repeat_with(MaybeUninit::uninit)
                .take(n)
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            keys: KS::alloc(n),
            bits,
            len: 0,
            tombs: 0,
            _k: std::marker::PhantomData,
        }
    }

    /// A key's coordinate, with the two reserved values (`EMPTY`, `TOMB`) nudged aside, so a live
    /// coordinate is never either sentinel. The nudge aliases the top of the range (`EMPTY`, `TOMB`,
    /// `TOMB-1` all fold to `TOMB-1`) — the same 2⁻⁶⁴ identity risk the coordinate already trusts, and
    /// unreachable for the small integer/opaque keys in practice.
    #[inline]
    fn coord_of(k: &K) -> u64 {
        let c = k.coord();
        if c == EMPTY || c == TOMB {
            TOMB - 1
        } else {
            c
        }
    }

    /// The home slot. A key that fits the array indexes directly (no hash); a larger key takes the
    /// top `bits` of `coord·PHI`.
    #[inline]
    fn home(&self, coord: u64) -> usize {
        let len = self.coords.len();
        if (coord as usize) < len {
            coord as usize
        } else {
            (coord.wrapping_mul(PHI) >> (64 - self.bits)) as usize
        }
    }

    /// The `j`-th probe slot for a collision — the shipped `seqLin` probe
    /// (`RadixDescent.linear_prefix_chain_separates`). Steps `1..LINEAR_G` are a **linear prefix**:
    /// `home + j`, contiguous slots that stay in the home cache line, so a miss (or a short chain)
    /// reads one 64-byte line of coordinates instead of one scattered line per radix step — the cache
    /// locality THE CUT gave up when it reverted to the pure scattered descent. Steps `≥ LINEAR_G`
    /// resume the MSB-first radix windows of `coord·PHI`, which break any linear cluster: distinct
    /// keys still separate within `LINEAR_G + D − 1` steps — a constant fixed by the word and the
    /// group width, never `n`, so flood immunity is preserved (the prefix is an injective translation
    /// mod `2^b`; the digits after it are the proven walk re-indexed). No tag line, no extra array —
    /// only the probe *order* changes.
    #[cold]
    fn descend(&self, coord: u64, j: u32) -> usize {
        let (bits, mask) = (self.bits, self.coords.len() - 1);
        if j < LINEAR_G {
            // seqLin, j < G: the home slot walked linearly, staying in the home cache line.
            return self.home(coord).wrapping_add(j as usize) & mask;
        }
        // seqLin, j ≥ G: fresh radix windows, digit index shifted past the prefix.
        let p = coord.wrapping_mul(PHI);
        let jj = j - LINEAR_G + 1; // radix step 1, 2, … (window 0 is home, already probed)
        let used = bits * (jj + 1);
        if used <= 64 {
            // A window of the first product `coord·PHI` — the proven radix digits
            // (`linear_prefix_chain_separates`, separation within D+G−1).
            (p >> (64 - used)) as usize & mask
        } else {
            // Past the first product's digits: the proven TERMINAL SWEEP (`GroupProbe.group_descent_dichotomy`
            // at slot granularity). `sweep_period_no_repeat`: the `+1` offset makes `1..2^bits` a
            // permutation of the slots, so a miss finds EMPTY within one period (guaranteed
            // termination); `zero_offset_duplicates` proves the `+1` is required (offset 0 re-glances
            // the last digit's slot). Base carries the low product bits (the mirror of `pile_card`'s
            // residual) where keys that collide every high window still differ. The dense-block scan is
            // routed away by construction: joins/counts/mixed keys go to the NB face (`FreqMap`), whose
            // uniform fold has no identity-home block; this B-face serves dense coordinate keys whose
            // misses hit EMPTY at their own slot and never reach here.
            let full = 64 / bits; // radix windows per product
            ((p >> (64 - bits * full)) as usize + (jj - full) as usize + 1) & mask
        }
    }

    /// Walk `coord`'s probe sequence; return its slot and whether it was found. Coordinate-only — the
    /// key is never touched. `descend` is `#[cold]`, keeping the collision walk off the hot path.
    ///
    /// Indexing is unchecked: `home`/`descend` both mask with `& (len - 1)` on a power-of-two array,
    /// so `i` is always in bounds by construction and the checks would be pure overhead.
    #[inline]
    fn probe(&self, coord: u64) -> (usize, bool) {
        let mut i = self.home(coord);
        let mut j = 0;
        loop {
            // SAFETY: i ∈ [0, len) — home() and descend() mask to the array.
            let sc = unsafe { *self.coords.get_unchecked(i) };
            if sc == coord {
                return (i, true); // hit — the address is the key
            }
            if sc == EMPTY {
                return (i, false); // empty — coord was never here, or the chain past it is empty
            }
            // occupied, non-matching: a live collision OR a tombstone (`TOMB`) — either way the
            // chain continues, so a removed slot never breaks reachability for keys probed past it.
            j += 1;
            // Safety net: the double-hashing tail visits every slot within `cap` steps (odd stride on a
            // 2^bits table), so a non-full table always terminates well under this. A blow-past is a
            // real regression (a broken descent), not adversarial cost — cheap vs the miss it guards.
            debug_assert!(
                (j as usize) <= self.coords.len() + 256,
                "PROBE NON-TERM: coord={coord:#x} bits={} home={} cap={} j={j}",
                self.bits,
                self.home(coord),
                self.coords.len()
            );
            i = self.descend(coord, j);
        }
    }

    /// Read one key. `None` = absent. ONE algorithm for both key stores: the home coordinate, then
    /// (on a collision) the `seqLin` walk — a linear prefix in the home cache line, then radix windows
    /// (`RadixDescent.linear_prefix_chain_separates`). The near-certain home hit reads one coordinate
    /// and its value; a chain or miss stays in the home line. `KS` selects only key *storage*
    /// (regenerated vs kept), never the algorithm.
    ///
    /// This trusts the 64-bit coordinate as identity (a 2⁻⁶⁴ chance of a wrong hit); see
    /// [`get_exact`](Self::get_exact) for the variant that also compares the key.
    #[inline]
    pub fn get(&self, k: &K) -> Option<&V> {
        self.get_coord(k)
    }

    /// The coordinate read: one coordinate at `home`, a predicted-taken compare, then the collision
    /// tail only on the rare miss.
    #[inline]
    fn get_coord(&self, k: &K) -> Option<&V> {
        let coord = Self::coord_of(k);
        let home = self.home(coord);
        // SAFETY: home ∈ [0, len). The near-certain home hit reads one coord and then one value.
        let sc = unsafe { *self.coords.get_unchecked(home) };
        if sc == coord {
            return Some(unsafe { self.vals.get_unchecked(home).assume_init_ref() });
        }
        if sc == EMPTY {
            return None;
        }
        self.get_coord_cold(coord)
    }

    /// Rare collision tail of [`get_coord`](Self::get_coord): the chain from step 1. The next reads
    /// are the linear prefix (`home + 1`, `home + 2`, …) — contiguous in the home cache line — then
    /// the radix windows; distinct keys separate within `LINEAR_G + D − 1` steps
    /// (`RadixDescent.linear_prefix_chain_separates`). A miss or short chain stays in one coordinate
    /// line, so the tail is a handful of L1 compares, not a scattered pointer-chase.
    #[cold]
    #[inline(never)]
    fn get_coord_cold(&self, coord: u64) -> Option<&V> {
        let mut j = 1;
        let mut i = self.descend(coord, j);
        loop {
            // SAFETY: i ∈ [0, len) — descend() masks to the array.
            let sc = unsafe { *self.coords.get_unchecked(i) };
            if sc == coord {
                // SAFETY: coord matched ⇒ value initialized.
                return Some(unsafe { self.vals.get_unchecked(i).assume_init_ref() });
            }
            if sc == EMPTY {
                return None;
            }
            j += 1;
            i = self.descend(coord, j);
        }
    }

    /// Resolve a stream of keys, software-pipelined. Compute each key's coordinate, prefetch its home
    /// line, and resolve the lookup `P` keys later — so each key's cache miss overlaps the probes of
    /// the keys ahead of it. A plain [`get`](Self::get) loop stalls on each miss with nothing else in
    /// flight; pipelining a stream lets the misses run concurrently (memory-level parallelism). For a
    /// lookup-all pass over a table larger than cache this is ~2× a `get` loop **and ~2× hashbrown**;
    /// a small (cache-resident) table falls back to the plain loop, so it never loses.
    ///
    /// `visit(key, value)` runs once per key in order; absence is `None`.
    #[inline]
    pub fn get_each<'a, F>(&'a self, keys: &'a [K], mut visit: F)
    where
        F: FnMut(&'a K, Option<&'a V>),
    {
        const P: usize = 16; // power of two ⇒ ring index is a mask, not a divide
        let n = keys.len();
        // Small / cache-resident: no miss to hide, so skip the pipeline.
        if n <= P || self.footprint_bytes() <= (1 << 19) {
            for k in keys {
                visit(k, self.get(k));
            }
            return;
        }
        let mut coords = [0u64; P];
        for (i, c) in coords.iter_mut().enumerate() {
            *c = Self::coord_of(&keys[i]);
            self.prefetch_coord(*c);
        }
        for i in 0..n {
            let c = coords[i & (P - 1)];
            let v = self.get_with_coord(c);
            visit(&keys[i], v);
            let j = i + P;
            if j < n {
                let cj = Self::coord_of(&keys[j]);
                coords[j & (P - 1)] = cj; // j ≡ i (mod P): the slot we just consumed
                self.prefetch_coord(cj);
            }
        }
    }

    /// Resolve a stream of keys across every core — the threaded version of
    /// [`get_each`](Self::get_each). Split the keys into one slice per core, resolve each on its own
    /// thread into a disjoint output slice; each lane still pipelines internally, so this stacks core
    /// parallelism on top of per-core memory-level parallelism. A read of one key can't affect
    /// another, so the split is safe, and `out[i] = get(keys[i])` with order preserved.
    ///
    /// Small/serial inputs just pipeline on this thread (spawn isn't worth it), so it never loses.
    pub fn get_all<'a>(&'a self, keys: &'a [K]) -> Vec<Option<&'a V>>
    where
        K: Sync,
        V: Sync,
        KS: Sync,
    {
        let n = keys.len();
        let mut out: Vec<Option<&'a V>> = vec![None; n];
        let pool = par::Pool::global();
        // Below ~a page of keys per executor the dispatch/partition cost dominates — pipeline serially.
        if pool.width() <= 1 || n < 1 << 15 {
            let mut w = out.iter_mut();
            self.get_each(keys, |_, v| {
                if let Some(slot) = w.next() {
                    *slot = v;
                }
            });
            return out;
        }
        // Static equal partition, self-balanced by the pool's task counter (the reduce is
        // schedule-free — `Web.preduceAt_schedule_free`). Each task runs the *pipelined* `get_each`
        // over its window, so core parallelism stacks on per-core memory-level parallelism. Measured
        // (examples/machine.rs, i9-14900KF): saturating DRAM (~66 GB/s) needs ~L·BW/line ≈ 100
        // outstanding misses; one miss per thread gives 32 (28% of ceiling, measured), while
        // threads × pipeline reaches ~95% of ceiling — deep per-thread MLP is required at every
        // thread count, and N×P does NOT over-saturate the controller (the fabric window is the
        // ceiling, `MemoryLevelParallelism.latency_hidden`, not a cliff). Per-core depth is capped
        // by the core's fill-buffer width (~14 P / ~9 E), which `get_each`'s P=16 already covers.
        let tasks = (pool.width() * 4).min(n);
        let chunk = n.div_ceil(tasks);
        // Disjoint output windows keyed by task index: task t writes out[t*chunk .. (t+1)*chunk].
        let out_ptr = par::SendPtr(out.as_mut_ptr());
        pool.dispatch(tasks, |t| {
            let start = t * chunk;
            if start >= n {
                return;
            }
            let end = (start + chunk).min(n);
            // SAFETY: task windows are disjoint (distinct `t` ⇒ distinct [start,end)), so no two tasks
            // touch the same `out` slot; the dispatch barrier joins before `out` is read/returned.
            let oc = unsafe { std::slice::from_raw_parts_mut(out_ptr.add(start), end - start) };
            let mut w = oc.iter_mut();
            self.get_each(&keys[start..end], |_, v| {
                if let Some(slot) = w.next() {
                    *slot = v;
                }
            });
        });
        out
    }

    /// Reduce a **stream of keys** in parallel: look each key up, `map` its result (`None` if absent),
    /// and `combine` across all cores — without materializing the per-key results. This is the fused
    /// face of [`get_all`](Self::get_all): where `get_all` writes an `N`-vector the caller then folds,
    /// `get_reduce` folds inline. Each worker runs the pipelined [`get_each`](Self::get_each) over its
    /// key-chunk into a local accumulator, and the partials combine. `combine` must be a commutative
    /// monoid with identity `id`, so the split is schedule-free (`Web.preduceAt_schedule_free`) — any
    /// task→core assignment and merge order give the same answer. The honest parallel-aggregate face:
    /// core parallelism over per-core memory-level parallelism, no `N`-alloc, no scatter-back.
    pub fn get_reduce<'a, M, Rf, C>(&'a self, keys: &'a [K], id: M, map: Rf, combine: C) -> M
    where
        M: Send + Sync + Clone,
        Rf: Fn(Option<&'a V>) -> M + Sync,
        C: Fn(M, M) -> M + Sync,
        K: Sync,
        V: Sync,
        KS: Sync,
    {
        let reduce_range = |start: usize, end: usize| -> M {
            let mut acc = id.clone();
            // pipelined lookups (get_each) folded into the local accumulator, in stream order.
            self.get_each(&keys[start..end], |_, v| {
                acc = combine(core::mem::replace(&mut acc, id.clone()), map(v));
            });
            acc
        };
        let n = keys.len();
        let pool = par::Pool::global();
        // Below a page of keys per executor the dispatch cost dominates — reduce serially (still
        // pipelined by get_each).
        if pool.width() <= 1 || n < 1 << 15 {
            return reduce_range(0, n);
        }
        // One partial per task; more tasks than executors so uneven work self-balances. Schedule-free,
        // so the assignment and merge order are free.
        let tasks = (pool.width() * 4).min(n);
        let chunk = n.div_ceil(tasks);
        let mut partials: Vec<M> = (0..tasks).map(|_| id.clone()).collect();
        let pptr = par::SendPtr(partials.as_mut_ptr());
        pool.dispatch(tasks, |t| {
            let start = t * chunk;
            if start >= n {
                return;
            }
            let end = (start + chunk).min(n);
            // SAFETY: task `t` writes only `partials[t]`; distinct tasks ⇒ disjoint slots, and the
            // dispatch barrier orders the write before the merge below.
            unsafe { *pptr.add(t) = reduce_range(start, end) };
        });
        partials.into_iter().fold(id, &combine)
    }

    /// Reduce the whole table in parallel: apply `residual` to every value and `combine` the results
    /// across all cores. Where [`get`](Self::get) reads one key and [`get_each`](Self::get_each) a
    /// stream, this reads the entire table — the aggregate a point-lookup map makes you write a serial
    /// loop for. `combine` must be a commutative monoid with identity `id`, so the split across cores
    /// gives the same answer regardless of how the work is partitioned.
    pub fn encircle<M, R, C>(&self, id: M, residual: R, combine: C) -> M
    where
        M: Send + Sync + Clone,
        R: Fn(&V) -> M + Sync,
        C: Fn(M, M) -> M + Sync,
        K: Sync,
        V: Sync,
        KS: Sync,
    {
        let fold_range = |start: usize, end: usize| -> M {
            let mut acc = id.clone();
            for i in start..end {
                if is_live(self.coords[i]) {
                    // SAFETY: live coord ⇒ value initialized.
                    acc = combine(
                        acc,
                        residual(unsafe { self.vals.get_unchecked(i).assume_init_ref() }),
                    );
                }
            }
            acc
        };
        let n = self.coords.len();
        let pool = par::Pool::global();
        if pool.width() <= 1 || n < 1 << 14 {
            return fold_range(0, n); // no core to spread onto — one pass
        }
        // One partial per task; more tasks than executors so uneven live-density self-balances. The
        // reduce is schedule-free (`Web.preduceAt_schedule_free`), so any task→executor assignment and
        // any merge order give the same answer.
        let tasks = (pool.width() * 4).min(n);
        let chunk = n.div_ceil(tasks);
        let mut partials: Vec<M> = (0..tasks).map(|_| id.clone()).collect();
        let pptr = par::SendPtr(partials.as_mut_ptr());
        pool.dispatch(tasks, |t| {
            let start = t * chunk;
            if start >= n {
                return;
            }
            let end = (start + chunk).min(n);
            // SAFETY: task `t` writes only `partials[t]`; distinct tasks ⇒ disjoint slots, and the
            // dispatch barrier orders the write before the merge below.
            unsafe { *pptr.add(t) = fold_range(start, end) };
        });
        partials.into_iter().fold(id, &combine)
    }

    /// Like [`encircle`](Self::encircle), but return *where* the minimum is: the entry with the
    /// smallest `residual`, and its key. Ties break toward the lower slot, so the result is
    /// deterministic. `None` for an empty table.
    pub fn encircle_floor<M, R>(&self, residual: R) -> Option<(KS::Key<'_>, &V)>
    where
        M: Ord + Copy + Send,
        R: Fn(&V) -> M + Sync,
        K: Sync,
        V: Sync,
        KS: Sync,
    {
        // argmin over one chunk: (residual, absolute slot), strict `<` so the lower slot wins ties.
        let range_argmin = |start: usize, end: usize| -> Option<(M, usize)> {
            let mut best: Option<(M, usize)> = None;
            for i in start..end {
                if is_live(self.coords[i]) {
                    // SAFETY: live coord ⇒ value initialized.
                    let m = residual(unsafe { self.vals.get_unchecked(i).assume_init_ref() });
                    if best.map_or(true, |(bm, _)| m < bm) {
                        best = Some((m, i));
                    }
                }
            }
            best
        };
        let n = self.coords.len();
        let pool = par::Pool::global();
        let floor = if pool.width() <= 1 || n < 1 << 14 {
            range_argmin(0, n)
        } else {
            let tasks = (pool.width() * 4).min(n);
            let chunk = n.div_ceil(tasks);
            let mut partials: Vec<Option<(M, usize)>> = vec![None; tasks];
            let pptr = par::SendPtr(partials.as_mut_ptr());
            pool.dispatch(tasks, |t| {
                let start = t * chunk;
                if start >= n {
                    return;
                }
                let end = (start + chunk).min(n);
                // SAFETY: task `t` writes only `partials[t]`; disjoint across tasks, barrier-ordered.
                unsafe { *pptr.add(t) = range_argmin(start, end) };
            });
            // combine partials: least residual, then least slot — deterministic (independent of the
            // task→executor assignment, since `min_by` over the disjoint ranges is order-free).
            partials
                .into_iter()
                .flatten()
                .min_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)))
        };
        // a returned slot is occupied ⇒ value initialized; the key is read/regenerated.
        floor.map(|(_, i)| {
            let c = self.coords[i];
            // SAFETY: the argmin ranged over occupied slots only ⇒ value initialized.
            (self.keys.key(i, c), unsafe {
                self.vals.get_unchecked(i).assume_init_ref()
            })
        })
    }

    /// Remove `k` and return its value, or `None` if absent. The bijection face — inverse of `put`.
    ///
    /// A removed slot becomes a **tombstone** (`TOMB`), not `EMPTY`: because the probe re-addresses by
    /// windows of `coord·PHI` (not a contiguous run), blanking a slot to `EMPTY` mid-chain would make
    /// every key that probed *past* it unreachable. A tombstone reads as occupied-but-non-matching, so
    /// chains stay intact; the next `resize` (triggered on live + tombstone occupancy) reclaims it.
    #[inline]
    pub fn remove(&mut self, k: &K) -> Option<V> {
        let coord = Self::coord_of(k);
        let (i, found) = self.probe(coord);
        if found {
            // SAFETY: found ⇒ value initialized. Read it out and drop the key, then tombstone the
            // slot: its value is now uninitialized, and `TOMB` (like `EMPTY`) fails the liveness test,
            // so `Drop`/`Clone`/iteration skip it — no double free, no chain break.
            let old = unsafe { self.vals.get_unchecked_mut(i).assume_init_read() };
            self.keys.take_key(i, coord);
            unsafe { *self.coords.get_unchecked_mut(i) = TOMB };
            self.len -= 1;
            self.tombs += 1;
            Some(old)
        } else {
            None
        }
    }

    /// The one mutator: set `k` to `f(new, old)`. An absent key has no old value, so you get
    /// `f(new, identity) = new`. Every table face is just this with a different `f`.
    #[inline]
    pub fn insert_with(&mut self, k: K, new: V, f: impl FnOnce(V, V) -> V) {
        // Occupancy that bounds the probe (live + tombstones, since probe walks through both) must stay
        // under the load limit — otherwise a churn workload could fill the table with tombstones and a
        // not-found probe would never reach an `EMPTY`. With no deletions `tombs == 0`, so this is the
        // original trigger unchanged.
        if (self.len + self.tombs + 1) * 8 >= self.coords.len() * 7 {
            // Genuinely full of live keys ⇒ grow; merely crowded by tombstones ⇒ same-size rebuild
            // clears them (reclaims the space without doubling).
            let new_bits = if (self.len + 1) * 8 >= self.coords.len() * 7 {
                self.bits + 1
            } else {
                self.bits
            };
            self.resize(new_bits);
        }
        let coord = Self::coord_of(&k);
        let (i, found) = self.probe(coord);
        // SAFETY: probe returns an in-bounds slot; coords, vals, and keys share the index space.
        if found {
            // SAFETY: found ⇒ value initialized. Read it out, then blank the coord: the slot is
            // logically empty for the duration of `f`, so if `f` panics the value is dropped once
            // (by the unwinding `old`) and `Drop` skips this slot — no double free.
            let old = unsafe { self.vals.get_unchecked_mut(i).assume_init_read() };
            unsafe { *self.coords.get_unchecked_mut(i) = EMPTY };
            unsafe { *self.vals.get_unchecked_mut(i) = MaybeUninit::new(f(new, old)) };
            unsafe { *self.coords.get_unchecked_mut(i) = coord }; // re-occupy — identity unchanged
        } else {
            unsafe { *self.coords.get_unchecked_mut(i) = coord };
            unsafe { *self.vals.get_unchecked_mut(i) = MaybeUninit::new(new) };
            self.keys.set(i, k); // Stored: write the key; Regen: no-op
            self.len += 1;
        }
    }

    /// Rebuild into a fresh table of `new_bits` slots, carrying only live entries — so tombstones
    /// vanish. `new_bits > bits` grows; `new_bits == bits` is an in-place compaction that reclaims
    /// tombstones without doubling. The old `grow` is `resize(bits + 1)` with no tombstones present.
    #[cold]
    fn resize(&mut self, new_bits: u32) {
        let mut bigger = Self::with_bits(new_bits);
        for i in 0..self.coords.len() {
            let c = self.coords[i];
            if is_live(c) {
                let (j, _) = bigger.probe(c); // re-place along the same probe sequence
                                              // SAFETY: live coord ⇒ value initialized; bigger.probe returns an in-bounds slot.
                                              // Move the value out and blank the source coord so the old table's Drop skips it.
                let v = unsafe { self.vals.get_unchecked_mut(i).assume_init_read() };
                self.coords[i] = EMPTY;
                unsafe { *bigger.coords.get_unchecked_mut(j) = c };
                unsafe { *bigger.vals.get_unchecked_mut(j) = MaybeUninit::new(v) };
                self.keys.migrate(i, &mut bigger.keys, j); // Stored: move the key; Regen: no-op
                bigger.len += 1;
            }
        }
        *self = bigger; // tombstones dropped: bigger.tombs == 0
    }

    /// The number of live keys.
    pub fn len(&self) -> usize {
        self.len
    }
    /// Whether the table holds no keys.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    #[inline]
    fn footprint_bytes(&self) -> usize {
        self.coords.len() * (std::mem::size_of::<u64>() + std::mem::size_of::<MaybeUninit<V>>())
    }
    /// Slot count (the power-of-two array length). `len / capacity` is the load factor.
    pub fn capacity(&self) -> usize {
        self.coords.len()
    }
    /// Iterate the live `(key, &value)` pairs in arbitrary order.
    pub fn iter(&self) -> impl Iterator<Item = (KS::Key<'_>, &V)> {
        self.coords.iter().enumerate().filter_map(|(i, c)| {
            if is_live(*c) {
                // SAFETY: live coord ⇒ value initialized.
                Some((self.keys.key(i, *c), unsafe {
                    self.vals.get_unchecked(i).assume_init_ref()
                }))
            } else {
                None
            }
        })
    }

    /// Bit-exact read — never returns a wrong value. Plain [`get`](Self::get) trusts the 64-bit
    /// coordinate as identity (a 2⁻⁶⁴ chance of a wrong hit); this also compares the stored key, so a
    /// coordinate collision returns `None` instead of someone else's value. Pay the key compare only
    /// when you need the guarantee.
    ///
    /// On the [`Regen`] path the compare is skipped: `from_coord` round-trips, so the coordinate
    /// confirm already IS the exact test (`CoordinateReadout.exact_read_is_read`) — except at the
    /// one injectivity defect, the `EMPTY`/`TOMB` nudge (`coord_of` folds a key whose coordinate is
    /// `EMPTY`, `TOMB`, or `TOMB − 1` onto `TOMB − 1`, where distinct keys can share the stored
    /// word); the compare stays for exactly that coordinate.
    #[inline]
    pub fn get_exact(&self, k: &K) -> Option<&V> {
        let coord = Self::coord_of(k);
        let (i, found) = self.probe(coord);
        if found && ((KS::REGEN && coord != TOMB - 1) || self.keys.matches(i, coord, k)) {
            // SAFETY: found ⇒ value initialized.
            return Some(unsafe { self.vals.get_unchecked(i).assume_init_ref() });
        }
        None
    }

    /// Worst-case probe length, in steps. Coordinate keys: **1** (address = key, nothing to flood).
    /// Folded keys: bounded by the radix depth `⌈64/bits⌉` — collisions descend fresh windows, so
    /// even a pinned home slot can't build an O(n) chain (`coord·PHI` is a bijection: distinct keys
    /// can't fully collide). Diagnostic — not part of the stable surface.
    #[doc(hidden)]
    pub fn longest_probe(&self) -> usize {
        let mut worst = 0;
        for (slot, sc) in self.coords.iter().enumerate() {
            if is_live(*sc) {
                let mut i = self.home(*sc);
                let mut j = 0u32;
                while i != slot {
                    j += 1;
                    i = self.descend(*sc, j);
                }
                worst = worst.max(j as usize + 1);
            }
        }
        worst
    }

    /// Prefetch (T0) the coordinate home line for the scalar pipeline. Issued for a key `P` steps
    /// ahead so its cache miss overlaps the probes already in flight.
    #[inline]
    fn prefetch_coord(&self, coord: u64) {
        let i = self.home(coord);
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
            _mm_prefetch(self.coords.as_ptr().add(i).cast::<i8>(), _MM_HINT_T0);
        }
        let _ = i;
    }

    /// The coordinate seed matched to this table's slot count (see the [`seed`] module). `seed.home(c)`
    /// is this table's own home slot and `seed.residual(c)` is the rest of `c·PHI` the slot doesn't
    /// carry — what a compact readout would store instead of the full coordinate. Diagnostic — not
    /// part of the stable surface.
    #[doc(hidden)]
    #[inline]
    pub fn coord_seed(&self) -> CoordSeed {
        CoordSeed::new(self.bits)
    }

    /// `get` from a pre-computed coordinate — the pipelined path computes the coordinate during
    /// prefetch and resolves it here.
    #[inline]
    fn get_with_coord(&self, coord: u64) -> Option<&V> {
        let (i, found) = self.probe(coord);
        if found {
            // SAFETY: probe returns an in-bounds slot; found ⇒ value initialized.
            Some(unsafe { self.vals.get_unchecked(i).assume_init_ref() })
        } else {
            None
        }
    }
}

/// Equal iff same entries, compared by coordinate — no key deref.
impl<K: Eq + Coord, V: PartialEq, KS: KeyStore<K>> PartialEq for Table<K, V, KS> {
    fn eq(&self, other: &Self) -> bool {
        self.len == other.len
            && self.coords.iter().enumerate().all(|(i, c)| {
                !is_live(*c) || {
                    let (j, found) = other.probe(*c);
                    // SAFETY: live coord ⇒ this value initialized; found ⇒ other's value initialized.
                    found
                        && unsafe { other.vals.get_unchecked(j).assume_init_ref() }
                            == unsafe { self.vals.get_unchecked(i).assume_init_ref() }
                }
            })
    }
}
impl<K: Eq + Coord, V: Eq, KS: KeyStore<K>> Eq for Table<K, V, KS> {}

// ── The four merges: set, map, count, graph. ───────────────────────────────────────────────────

/// Which merge a table uses.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Face {
    /// Set membership (`||`).
    Keep,
    /// Map: last write wins.
    Set,
    /// Counter: commutative combine (`+`).
    Count,
    /// Graph: append.
    Link,
}

/// Whether a merge is order-free.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Species {
    /// Commutative (Set, Count) — order-free, so tables can be split across threads and recombined.
    Being,
    /// Directional (Map, Graph) — order matters, not fusible.
    Null,
}

impl Face {
    /// Commutative (fusible) vs directional (not).
    pub const fn species(self) -> Species {
        match self {
            Face::Keep | Face::Count => Species::Being,
            Face::Set | Face::Link => Species::Null,
        }
    }
}

// The four merges. An absent key reads as the merge's identity: false / (none) / 0 / [].

/// Set membership: `new || old`. identity = `false`.
#[inline]
pub fn keep(new: bool, old: bool) -> bool {
    new || old
}
/// Map: last write wins. identity = none (the `Option`).
#[inline]
pub fn set<V>(new: V, _old: V) -> V {
    new
}
/// Counter: combine via the monoid. identity = `Monoid::identity()`.
#[inline]
pub fn count<V: Monoid>(new: V, old: V) -> V {
    new.combine(old)
}
/// Graph: prepend `new` to `old` (newest-first). identity = `[]`.
#[inline]
pub fn link<T>(mut new: Vec<T>, old: Vec<T>) -> Vec<T> {
    new.extend(old);
    new
}

/// A commutative monoid for the count face. Commutativity is what makes counting order-free and
/// fusible.
pub trait Monoid {
    /// The identity element (what an absent key reads as).
    fn identity() -> Self;
    /// Combine two values for the same key (commutative and associative).
    #[must_use]
    fn combine(self, other: Self) -> Self;
}

macro_rules! int_monoid {
    ($($t:ty),*) => {$(
        impl Monoid for $t {
            #[inline] fn identity() -> Self { 0 }
            #[inline] fn combine(self, other: Self) -> Self { self + other }
        }
    )*};
}
int_monoid!(i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize);

// ── The table faces. Each is one `insert_with` with a fixed merge; the reader returns the identity
//    on absence. ────────────────────────────────────────────────────────────────────────────────

/// Map: overwrite (last write wins). Read with `get`.
impl<K: Eq + Coord, V, KS: KeyStore<K>> Table<K, V, KS> {
    /// The map face's merge tag. (Named `FACE_SET`, not `FACE`, to avoid clashing with the per-`V` faces.)
    pub const FACE_SET: Face = Face::Set; // not `FACE`: would clash with the per-V faces below
    /// Insert or overwrite (last write wins).
    #[inline]
    pub fn put(&mut self, k: K, v: V) {
        self.insert_with(k, v, set);
    }
}

/// Set: membership. absent = `false`.
impl<K: Eq + Coord, KS: KeyStore<K>> Table<K, bool, KS> {
    /// The merge tag for the set face.
    pub const FACE: Face = Face::Keep;
    /// Mark `k` present.
    #[inline]
    pub fn mark(&mut self, k: K) {
        self.insert_with(k, true, keep);
    }
    /// Whether `k` is present.
    #[inline]
    pub fn has(&self, k: &K) -> bool {
        *self.get(k).unwrap_or(&false)
    }
}

/// Counter: `i64` (or any commutative monoid via `accumulate`). absent = `0`.
impl<K: Eq + Coord, KS: KeyStore<K>> Table<K, i64, KS> {
    /// The merge tag for the count face.
    pub const FACE: Face = Face::Count;
    /// Add `v` to `k`'s running total (starting from 0).
    #[inline]
    pub fn add(&mut self, k: K, v: i64) {
        let coord = Self::coord_of(&k);
        self.add_with_coord(coord, k, v);
    }

    /// [`add`](Self::add) with the coordinate precomputed — the pipelined build calls this so the
    /// `k·PHI` fold happens `P` keys ahead of the load it gates. `coord` is table-size-independent, so
    /// it stays valid across a resize (`probe` re-homes it), which keeps [`count_each`](Self::count_each)
    /// correct even if the batch grows the table.
    #[inline]
    fn add_with_coord(&mut self, coord: u64, k: K, v: i64) {
        if (self.len + self.tombs + 1) * 8 >= self.coords.len() * 7 {
            let new_bits = if (self.len + 1) * 8 >= self.coords.len() * 7 {
                self.bits + 1
            } else {
                self.bits
            };
            self.resize(new_bits);
        }
        let (i, found) = self.probe(coord);
        if found {
            // SAFETY: found ⇒ value initialized; i64 add in place — no move, no panic, no drop.
            *unsafe { self.vals.get_unchecked_mut(i).assume_init_mut() } += v; // entry().or_insert() += v
        } else {
            unsafe { *self.coords.get_unchecked_mut(i) = coord };
            unsafe { *self.vals.get_unchecked_mut(i) = MaybeUninit::new(v) };
            self.keys.set(i, k);
            self.len += 1;
        }
    }

    /// **The pipelined aggregation build** — `add(k, 1)` over a key stream with the same `P`-deep
    /// prefetch pipeline that makes [`get_each`](Self::get_each) win: the home line for key `i+P` is
    /// prefetched while key `i` is counted, so the per-key load-to-use miss (`optimal_depth_hides`,
    /// `MemoryLevelParallelism`) is hidden behind independent work instead of stalling. The reads are
    /// counted in program order, so duplicate keys (the same group) accumulate correctly — the prefetch
    /// only warms the cache line, it never reorders the read-modify-write. Falls back to the plain loop
    /// when there is no miss to hide (small or cache-resident table). Pre-size the table
    /// (`with_capacity`/`coordinate_with_capacity`) so a resize doesn't waste the in-flight prefetches.
    pub fn count_each(&mut self, keys: &[K])
    where
        K: Copy,
    {
        const P: usize = 16; // power of two ⇒ ring index is a mask
        let n = keys.len();
        if n <= P || self.footprint_bytes() <= (1 << 19) {
            for &k in keys {
                self.add(k, 1);
            }
            return;
        }
        let mut coords = [0u64; P];
        for (i, c) in coords.iter_mut().enumerate() {
            *c = Self::coord_of(&keys[i]);
            self.prefetch_coord(*c);
        }
        for i in 0..n {
            let c = coords[i & (P - 1)];
            self.add_with_coord(c, keys[i], 1);
            let j = i + P;
            if j < n {
                let cj = Self::coord_of(&keys[j]);
                coords[j & (P - 1)] = cj; // j ≡ i (mod P): the ring slot we just consumed
                self.prefetch_coord(cj);
            }
        }
    }
    /// `k`'s running total (0 if absent).
    #[inline]
    pub fn count(&self, k: &K) -> i64 {
        *self.get(k).unwrap_or(&0)
    }
}

impl<K: Eq + Coord, V: Monoid, KS: KeyStore<K>> Table<K, V, KS> {
    /// Fold `v` into `k`'s value under the monoid (the generic count face).
    #[inline]
    pub fn accumulate(&mut self, k: K, v: V) {
        self.insert_with(k, v, count);
    }
}

/// Graph: `push` appends in insertion order; `link` prepends (newest-first). absent = `[]`.
impl<K: Eq + Coord, T, KS: KeyStore<K>> Table<K, Vec<T>, KS> {
    /// The merge tag for the graph face.
    pub const FACE: Face = Face::Link;
    /// Append `t` to `k`'s adjacency list (insertion order).
    #[inline]
    pub fn push(&mut self, k: K, t: T) {
        self.insert_with(k, vec![t], |mut new, mut old| {
            old.append(&mut new);
            old
        });
    }
    /// Prepend `t` to `k`'s adjacency list (newest-first).
    #[inline]
    pub fn link(&mut self, k: K, t: T) {
        self.insert_with(k, vec![t], link);
    }
    /// `k`'s adjacency list (empty if absent).
    #[inline]
    pub fn neighbors(&self, k: &K) -> &[T] {
        self.get(k).map_or(&[], Vec::as_slice)
    }
}

// ── Loop replacement: collect an iterator straight into the right table. ───────────────────────

/// Build a `Table` from an iterator in one call — replaces the `for x { entry().or_insert() }` loop.
///
/// Each collector pre-sizes from the iterator's `size_hint`, so a sized source builds in one
/// allocation — no repeated `grow` (which, for byte keys, would re-fold every key each doubling).
pub trait FoldExt: Iterator + Sized {
    /// Count by key. Replaces `for x { *m.entry(k(x)).or_insert(0) += 1 }`.
    fn count_by<K: Eq + Coord>(self, mut key: impl FnMut(Self::Item) -> K) -> Table<K, i64> {
        let mut t = Table::with_capacity(self.size_hint().0);
        for x in self {
            t.add(key(x), 1);
        }
        t
    }
    /// Last value per key. Replaces `for x { let (k,v)=kv(x); m.insert(k,v); }`.
    fn index_by<K: Eq + Coord, V>(self, mut kv: impl FnMut(Self::Item) -> (K, V)) -> Table<K, V> {
        let mut t = Table::with_capacity(self.size_hint().0);
        for x in self {
            let (k, v) = kv(x);
            t.put(k, v);
        }
        t
    }
    /// Group values per key, insertion order. Replaces `entry(k).or_default().push(v)`.
    fn group_by<K: Eq + Coord, V>(
        self,
        mut kv: impl FnMut(Self::Item) -> (K, V),
    ) -> Table<K, Vec<V>> {
        let mut t = Table::with_capacity(self.size_hint().0);
        for x in self {
            let (k, v) = kv(x);
            t.push(k, v);
        }
        t
    }
    /// Membership set. Replaces a `HashSet` insert loop.
    fn set_by<K: Eq + Coord>(self, mut key: impl FnMut(Self::Item) -> K) -> Table<K, bool> {
        let mut t = Table::with_capacity(self.size_hint().0);
        for x in self {
            t.mark(key(x));
        }
        t
    }
    /// Arbitrary merge — the escape hatch when none of the four faces fit.
    fn fold_table<K: Eq + Coord, V>(
        self,
        mut kv: impl FnMut(Self::Item) -> (K, V),
        merge: impl Fn(V, V) -> V,
    ) -> Table<K, V> {
        let mut t = Table::with_capacity(self.size_hint().0);
        for x in self {
            let (k, v) = kv(x);
            t.insert_with(k, v, &merge);
        }
        t
    }
}

impl<I: Iterator> FoldExt for I {}

/// `iter.collect::<Table<_,_>>()` builds the map face.
impl<K: Eq + Coord, V> FromIterator<(K, V)> for Table<K, V> {
    fn from_iter<I: IntoIterator<Item = (K, V)>>(iter: I) -> Self {
        let iter = iter.into_iter();
        let mut t = Table::with_capacity(iter.size_hint().0);
        for (k, v) in iter {
            t.put(k, v);
        }
        t
    }
}

/// `iter.collect::<CoordMap<_,_>>()` builds the coordinate map face — same collector, the
/// Regen/no-stored-keys path (sized at the dense load, `home(c)=c` collision-free).
impl<K: CoordInv + Eq, V> FromIterator<(K, V)> for Table<K, V, Regen<K>> {
    fn from_iter<I: IntoIterator<Item = (K, V)>>(iter: I) -> Self {
        let iter = iter.into_iter();
        let mut t = Self::coordinate_with_capacity(iter.size_hint().0);
        for (k, v) in iter {
            t.put(k, v);
        }
        t
    }
}

// ── Total read and fusion. ─────────────────────────────────────────────────────────────────────

/// Total read: an absent key returns the monoid identity instead of `None`.
impl<K: Eq + Coord, V: Monoid + Clone, KS: KeyStore<K>> Table<K, V, KS> {
    /// `k`'s value, or the monoid identity if absent (a total read — never `None`).
    #[inline]
    pub fn fold(&self, k: &K) -> V {
        self.get(k).cloned().unwrap_or_else(V::identity)
    }
}

impl<K: Eq + Coord, V, KS: KeyStore<K>> Table<K, V, KS> {
    /// Fuse `other` into `self`: each key becomes `f(other, self)`. Only meaningful for a commutative
    /// merge (`keep`, `count`); `set` and `link` are directional, so the result would depend on the
    /// order the two tables were combined.
    pub fn fuse(&mut self, mut other: Table<K, V, KS>, mut f: impl FnMut(V, V) -> V) {
        for i in 0..other.coords.len() {
            let c = other.coords[i];
            if is_live(c) {
                // SAFETY: live coord ⇒ value initialized. Move it out and blank the source coord so
                // `other`'s Drop skips it (and any remaining slots still drop once if `f` panics).
                let v = unsafe { other.vals.get_unchecked_mut(i).assume_init_read() };
                other.coords[i] = EMPTY;
                let k = other.keys.take_key(i, c); // Stored: move; Regen: regenerate
                self.insert_with(k, v, &mut f);
            }
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════════════════════════
// THE NB FACE — the frequency map, on a control-filtered frequency line.
// ═══════════════════════════════════════════════════════════════════════════════════════════════

/// The frequency line: coords (frequencies) + values + a **packed byte control**, group probe.
///
/// The control is the first of the two flaw readings the Null cell forces on any lookup of opaque
/// data (sanguine `GoldenRouting.golden_control_is_the_first_flaw`, standing on
/// `NullReadout.one_flaw_is_blind`/`readout_injective`): a coarse reading computed from the query
/// itself, then an exact confirm against the stored residual (the Seed — the only bits that must
/// persist). Its group-granular control flow is `GroupProbe.lean` — SwissTable's three bare
/// assertions, proved:
///
/// * **the glance** — one `u64` ctrl word holds 8 byte lanes (a group of 8 slots, whose 8 coords
///   are exactly one 64-byte cache line); an exact SWAR haszero detector winnows all 8 at once,
///   and a filter is allowed to be winnowed sloppily because no-false-negatives + exact confirm =
///   exact (`GroupProbe.winnow_exact`);
/// * **the stop** — a probe halts at the first group holding an empty lane; sound because
///   placement is first-fit and occupancy is monotone — `FreqMap` never deletes
///   (`GroupProbe.stop_not_before_placement`; one deletion voids the licence,
///   `deletion_breaks_the_stop` — SwissTable's DELETED≠EMPTY tombstone, forced);
/// * **the tag** — each lane is `{0 = empty, else the fold's low byte, 0 remapped to 1}`. The tag
///   must be a window DISJOINT from the address windows: a top-window tag is a function of the
///   home address and rejects nothing exactly where the probe starts
///   (`GroupProbe.top_window_is_home_determined` — the bug the earlier top-bits band carried);
///   the low window has exact false-positive mass `2⁻ᵗ` globally and within every home fiber
///   (`low_window_balanced`, `home_and_tag_jointly_balanced`). Its width is the `F = D + λR` rate
///   dial, and a full byte is the point that MATCHES SwissTable's h2: the earlier 4-bit nibble
///   was measured slower on misses (its `2⁻⁴` false-positive mass forced a cold coord read on
///   ~1/3 of misses), the dial's distortion term made visible — the byte pays it down to `2⁻⁸`.
///
/// The **group sequence is the flood-immune PHI-descent** read at group granularity
/// (`GroupProbe.group_descent_dichotomy` — the closure: separate within the digit walk, or
/// share a pile of exactly `2^(64 mod gbits)` folds (`pile_card`), tag-resolved when the residual
/// fits the tag window (`pile_resolved_by_tag`); no mention of the tag in the walk itself): an
/// adversary who defeats the filter still meets the descent bound. The control can only shortcut,
/// never lengthen.
///
/// **The readout depth is a constant, not the word-length walk.** `probe`'s glance-then-confirm
/// is exactly `SpinorReadout.resolve₂` (proven in sanguine
/// `proof/Closures/Engineering/CoordinateReadout.lean`; retired from this crate's corpus — see
/// THEOREMS.md External): flaw one = the home group, flaw
/// two = the low-window `tag`, and the stored-coord confirm (`slots[i].0 == f`) fires ONLY when
/// both collide. So the readout is a **spinor — it resolves in depth ≤ 2, the double cover**
/// (`SpinorReadout.spinor_depth_two`), not the variable radix length `D = ⌈W/b⌉` that
/// `RadixDescent.chain_separates_within_radix` bounds the single-projection walk by. Three facts,
/// none assuming injectivity: the verdict is the exact membership test for every key
/// (`resolve₂_correct`); the confirm fires iff the two windows jointly collide
/// (`resolve₂_touch_iff_double_collision`), which is the top-`(t+b)` fiber — of exactly
/// `2^(W−t−b)` folds (`home_and_tag_jointly_balanced`; the adjacent-window twin is
/// `SpinorReadout.concrete_spinor_depth_two`'s `top_pair_fiber_card`); everywhere else the depth-2
/// coordinate read IS the whole lookup, no key touched (`resolve₂_no_touch_of_separated`). This is
/// the readout's proof — depth-2, exact, flood-bounded — superseding the older
/// "separate-within-`D+1`" sketch for the deployed descend.
struct FreqLine<V> {
    ctrl: Box<[u8]>, // one control byte per slot; group g = bytes 16g..16g+16, the
    // SSE register SwissTable scans. `ctrl[i] == EMPTY_CTRL (0x80)`
    // ⟺ slot i empty; a full slot's byte is its 7-bit tag.
    slots: Box<[(u64, MaybeUninit<V>)]>, // (frequency, value) fused — one cache line per confirm/hit;
    // `slots[i].0 == EMPTY` ⟺ empty (the in-band Null the
    // Drop/Clone/grow liveness test reads). The miss path never
    // reads it (the tag lives in `ctrl`); a hit reads one line:
    // the payload is a projection of the confirm's own cell
    // (`GroupProbe.fused_payload_from_one_cell`), where split
    // arrays FORCE a second load (`split_payload_needs_second_cell`).
    gshift: u32,  // home group = (p >> gshift) & gmask — precomputed, one shift+and
    gmask: usize, // = (#groups) − 1 = (2^bits / 16) − 1
    bits: u32,
    len: usize,
}

/// The group width — 16 control bytes scanned in one glance, exactly SwissTable's SSE group. The
/// `GroupProbe.winnow_exact` licence is `∀ w`, so the width is a free efficiency knob; 16 is the
/// SSE register, and the byte tag makes the scan one `_mm_cmpeq_epi8` + `_mm_movemask_epi8`.
pub(crate) const GROUP: usize = 16;

/// **The glance** — 16 tag lanes compared to `tag` in one movemask (`SimtSelect.movemask`,
/// `GroupProbe.winnow_exact`): the exact SwissTable move (`_mm_cmpeq_epi8` + `_mm_movemask_epi8`,
/// SSE2 baseline), a portable byte loop off x86_64. ONE implementation, shared by the hashmap
/// ([`FreqLine::match_tag`]) and the codec's row match-finder (`codec::lz`) — the SAME coordinate
/// readout / group-probe at both call sites (this is the point of `CoordinateReadout`: SwissTable
/// lookup and zstd-style match finding are one operation). `base + GROUP ≤ ctrl.len()`.
#[inline]
pub(crate) fn group_tag_mask(ctrl: &[u8], base: usize, tag: u8) -> u16 {
    debug_assert!(base + GROUP <= ctrl.len());
    // SAFETY (both paths): base + GROUP ≤ ctrl.len() (caller-guaranteed), so ptr..ptr+16 is in-bounds.
    let ptr = unsafe { ctrl.as_ptr().add(base) };
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use std::arch::x86_64::*;
        _mm_movemask_epi8(_mm_cmpeq_epi8(
            _mm_loadu_si128(ptr.cast::<__m128i>()),
            _mm_set1_epi8(tag as i8),
        )) as u16
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let mut m = 0u16;
        for k in 0..GROUP {
            m |= u16::from(unsafe { *ptr.add(k) } == tag) << k;
        }
        m
    }
}
/// The empty-slot control byte: high bit set. A full slot's tag is 7-bit (high bit clear), so
/// empty detection is a single `_mm_movemask_epi8` of the sign bits — no compare (SwissTable's
/// `0xFF`-empty encoding, the reason the miss-deciding op is one instruction). Proven: the
/// sentinel can never collide with a tag (`GroupProbe.sentinel_never_a_tag`) and the sign bit
/// reads emptiness exactly (`flag_bit_reads_emptiness`) — the byte is the Null cell in 8 bits,
/// one Being/Non-Being flag + the coarse flaw, and 7 is the byte's maximum tag width, the
/// minimum false-positive mass (`tag_width_is_maximal`), not a tuning.
const EMPTY_CTRL: u8 = 0x80;
/// `0x80` per byte (the SWAR-fallback sign-bit mask); only used off x86_64.
#[cfg(not(target_arch = "x86_64"))]
const LANE_HI: u64 = 0x8080_8080_8080_8080;

impl<V> FreqLine<V> {
    fn with_bits(bits: u32) -> Self {
        let bits = bits.max(4); // at least one full 16-lane group
        let n = 1usize << bits;
        let gbits = bits - 4; // groups = 2^gbits
        FreqLine {
            ctrl: vec![EMPTY_CTRL; n].into_boxed_slice(),
            slots: std::iter::repeat_with(|| (EMPTY, MaybeUninit::uninit()))
                .take(n)
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            gshift: if gbits == 0 { 0 } else { 64 - gbits },
            gmask: (n / GROUP) - 1,
            bits,
            len: 0,
        }
    }

    /// The lane tag of a frequency: the fold's low **7 bits** (high bit clear, so it never aliases
    /// the `EMPTY_CTRL` sentinel). 128 states = 7 bits — exactly SwissTable's h2 width, the point on
    /// the `F = D + λR` dial with false-positive mass `2⁻⁷`. The LOW window,
    /// disjoint from the address windows the descent consumes (`GroupProbe.tagWindow`; a top window
    /// would be home-determined and blind, `top_window_is_home_determined`).
    #[inline]
    fn tag(f: u64) -> u8 {
        (f.wrapping_mul(PHI) & 0x7F) as u8
    }

    #[inline]
    fn set_lane(&mut self, i: usize, s: u8) {
        // SAFETY: i < slots.len() = ctrl.len() = 2^bits.
        unsafe { *self.ctrl.get_unchecked_mut(i) = s };
    }

    /// **The glance** — the 16-lane tag mask of group `g` (`GroupProbe.winnow_exact`): the exact
    /// SwissTable move (`_mm_cmpeq_epi8` + `_mm_movemask_epi8`, SSE2 baseline), a portable byte loop
    /// elsewhere. Split from the empty mask so a *hit* pays only this one movemask — the empty mask
    /// (the stop) is computed lazily by [`match_empty`](Self::match_empty), only when no tag matched
    /// (exactly hashbrown's `match_tag` / `match_empty` split). The group is 16-aligned, so the load
    /// never straddles a cache line.
    #[inline]
    fn match_tag(&self, g: usize, tag: u8) -> u16 {
        // g < ctrl.len()/16 (descend_group masks to that), so base + 16 ≤ ctrl.len().
        group_tag_mask(&self.ctrl, g * GROUP, tag)
    }

    /// The empty-lane mask of group `g` — the stop signal. A full slot's tag has the high bit clear
    /// and `EMPTY_CTRL` has it set, so this is a single sign-bit `_mm_movemask_epi8` (no compare).
    /// Called only after [`match_tag`](Self::match_tag) finds no candidate: the group's cache line is
    /// already resident from that load, so the reload is an L1 hit, and the hit path skips it entirely.
    #[inline]
    fn match_empty(&self, g: usize) -> u16 {
        let base = g * GROUP;
        // SAFETY: g < ctrl.len()/16, so base + 16 ≤ ctrl.len().
        let ptr = unsafe { self.ctrl.as_ptr().add(base) };
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::*;
            // SAFETY: SSE2 baseline; ptr..ptr+16 in-bounds.
            unsafe { _mm_movemask_epi8(_mm_loadu_si128(ptr.cast::<__m128i>())) as u16 }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let mut empties = 0u16;
            for k in 0..GROUP {
                // SAFETY: base + k < base + 16 ≤ ctrl.len().
                let b = unsafe { *ptr.add(k) };
                empties |= (((b & 0x80) != 0) as u16) << k;
            }
            empties
        }
    }

    /// The home group — the common case (`j = 0`), one precomputed shift + and. The PHI-descent's
    /// top window read at group granularity.
    #[inline]
    fn home_group(&self, p: u64) -> usize {
        (p >> self.gshift) as usize & self.gmask
    }

    /// The group descent for the overflow path (`j ≥ 1`): successive `(bits−4)`-bit windows of
    /// `p` (`GroupProbe.topDigit`), then a linear sweep once the word is spent. `gbits` need not
    /// divide 64, so this is NOT a bare `chain_separates_within_radix` instantiation — the
    /// closure is `GroupProbe.group_descent_dichotomy`: distinct folds either separate within the
    /// digit walk, or share the whole consumed prefix and land in a pile of exactly `2^(64 mod
    /// gbits)` folds (`pile_card`), which the tag resolves at the first glance when that residual
    /// fits the tag window (`pile_resolved_by_tag` — the 4M table has `r = 7 = t`, the word fully
    /// consumed). The sweep offset is `j − full + 1`: offset 0 re-glanced the group the last
    /// digit step had just scanned (`zero_offset_duplicates`, the bug the proof caught); distinct
    /// offsets below `2^gbits` never repeat (`sweep_period_no_repeat`). Cold — group overflow only.
    #[inline]
    fn descend_group(&self, p: u64, j: u32) -> usize {
        let gbits = self.bits - 4;
        if gbits == 0 {
            return 0; // a single group
        }
        let used = gbits * (j + 1);
        if used <= 64 {
            (p >> (64 - used)) as usize & self.gmask
        } else {
            let full = 64 / gbits;
            ((p >> (64 - gbits * full)) as usize + (j - full) as usize + 1) & self.gmask
        }
    }

    /// The group probe. Per group: one SSE glance winnows all 16 lanes against the tag, then
    /// confirm candidates on the coord (the exact flaw); stop at the first group with an empty
    /// lane (sound: first-fit placement + monotone occupancy, `stop_not_before_placement`).
    /// Returns the slot and whether the frequency is present; on a miss the slot is the first
    /// empty lane in probe order — exactly where an insert must place (first-fit).
    #[inline]
    fn probe(&self, f: u64) -> (usize, bool) {
        let p = f.wrapping_mul(PHI);
        let tag = (p & 0x7F) as u8; // = tag(f), reusing p
        let mut g = self.home_group(p); // j = 0, the common case: one shift + and
        let mut j = 0u32;
        loop {
            let base = g * GROUP;
            let mut matches = self.match_tag(g, tag); // the hit path: one movemask, no empty scan
            while matches != 0 {
                let i = base + matches.trailing_zeros() as usize;
                // SAFETY: base + lane < ctrl.len() = slots.len().
                if unsafe { self.slots.get_unchecked(i).0 } == f {
                    return (i, true);
                }
                matches &= matches - 1;
            }
            // No tag candidate here — only NOW read the empty mask (the stop): an empty lane means
            // the key, had it been inserted, would sit at or before this group ⇒ absent, and the
            // first empty lane is the insert point. The group's line is already resident from the
            // tag load, so this reload is an L1 hit; the hit path above never runs it.
            let empties = self.match_empty(g);
            if empties != 0 {
                return (base + empties.trailing_zeros() as usize, false);
            }
            j += 1;
            g = self.descend_group(p, j);
        }
    }

    #[inline]
    fn get(&self, f: u64) -> Option<&V> {
        let (i, found) = self.probe(f);
        if found {
            Some(unsafe { self.slots.get_unchecked(i).1.assume_init_ref() })
        } else {
            None
        }
    }

    /// Prefetch the home group's control line + slot line for fold `p` — the pipeline warm-up.
    #[inline]
    fn prefetch_group(&self, p: u64) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
            let base = self.home_group(p) * GROUP;
            _mm_prefetch(self.ctrl.as_ptr().add(base).cast::<i8>(), _MM_HINT_T0);
            _mm_prefetch(self.slots.as_ptr().add(base).cast::<i8>(), _MM_HINT_T0);
        }
        let _ = p;
    }

    /// Iterate live `(coord, &value)` slots — a live slot is `slots[i].0 != EMPTY`.
    fn iter_live(&self) -> impl Iterator<Item = (u64, &V)> {
        self.slots.iter().filter_map(|(c, v)| {
            if *c == EMPTY {
                None
            } else {
                // SAFETY: coord ≠ EMPTY ⇒ the value was initialized on insert.
                Some((*c, unsafe { v.assume_init_ref() }))
            }
        })
    }

    /// Reduce the whole table in parallel over live values — `encircle` on the group-probe engine
    /// (mirror of `Table::encircle`; schedule-free, `Web.preduceAt_schedule_free`).
    fn encircle<M, R, C>(&self, id: M, residual: R, combine: C) -> M
    where
        M: Send + Sync + Clone,
        R: Fn(&V) -> M + Sync,
        C: Fn(M, M) -> M + Sync,
        V: Sync,
    {
        let fold_range = |start: usize, end: usize| -> M {
            let mut acc = id.clone();
            for i in start..end {
                if self.slots[i].0 != EMPTY {
                    // SAFETY: live coord ⇒ value initialized.
                    acc = combine(acc, residual(unsafe {
                        self.slots.get_unchecked(i).1.assume_init_ref()
                    }));
                }
            }
            acc
        };
        let n = self.slots.len();
        let pool = par::Pool::global();
        if pool.width() <= 1 || n < 1 << 14 {
            return fold_range(0, n);
        }
        let tasks = (pool.width() * 4).min(n);
        let chunk = n.div_ceil(tasks);
        let mut partials: Vec<M> = (0..tasks).map(|_| id.clone()).collect();
        let pptr = par::SendPtr(partials.as_mut_ptr());
        pool.dispatch(tasks, |t| {
            let start = t * chunk;
            if start >= n {
                return;
            }
            let end = (start + chunk).min(n);
            // SAFETY: task t writes only partials[t]; disjoint by t; barrier orders before merge.
            unsafe { *pptr.add(t) = fold_range(start, end) };
        });
        partials.into_iter().fold(id, &combine)
    }

    fn insert_with(&mut self, f: u64, new: V, merge: impl FnOnce(V, V) -> V) {
        if (self.len + 1) * 8 >= self.slots.len() * 7 {
            self.grow();
        }
        let (i, found) = self.probe(f);
        if found {
            // SAFETY: found ⇒ slot i is live ⇒ its value is initialized.
            let slot = unsafe { self.slots.get_unchecked_mut(i) };
            let old = unsafe { slot.1.assume_init_read() };
            if std::mem::needs_drop::<V>() {
                // panic-safe: blank the COORD only, so a merge panic leaves a TOMBSTONE — Drop/
                // Clone/grow skip it (coord == EMPTY, no double-free) but the control byte keeps
                // its tag, so probes for OTHER keys do not stop here. Blanking the lane too would
                // be a deletion mid-chain, exactly `GroupProbe.deletion_breaks_the_stop`: a key
                // placed past this group would false-miss after the panic. DELETED ≠ EMPTY. Only
                // when `V` has a destructor — a non-drop `V` (the counter/accumulator case)
                // cannot double-free, so the dance is skipped and the merge writes in place.
                slot.0 = EMPTY;
                let merged = merge(new, old);
                let slot = unsafe { self.slots.get_unchecked_mut(i) };
                slot.1 = MaybeUninit::new(merged);
                slot.0 = f;
            } else {
                slot.1 = MaybeUninit::new(merge(new, old));
            }
        } else {
            // SAFETY: i < slots.len() (probe returns an in-range empty slot).
            let slot = unsafe { self.slots.get_unchecked_mut(i) };
            slot.0 = f;
            slot.1 = MaybeUninit::new(new);
            self.set_lane(i, Self::tag(f));
            self.len += 1;
        }
    }

    #[cold]
    fn grow(&mut self) {
        let mut bigger = Self::with_bits(self.bits + 1);
        for i in 0..self.slots.len() {
            let c = self.slots[i].0;
            if c != EMPTY {
                let (j, _) = bigger.probe(c); // re-place along the same probe sequence
                let v = unsafe { self.slots.get_unchecked_mut(i).1.assume_init_read() };
                self.slots[i].0 = EMPTY; // blank the source so the old line's Drop skips it
                let dst = unsafe { bigger.slots.get_unchecked_mut(j) };
                dst.0 = c;
                dst.1 = MaybeUninit::new(v);
                bigger.set_lane(j, Self::tag(c));
                bigger.len += 1;
            }
        }
        *self = bigger;
    }

    /// Test-only: the worst probe length (in group steps) over all present keys — the flood bound.
    /// A flood clusters keys at one home group; the descent must still separate them within a few
    /// group steps, so this stays tiny (`G` linear + radix depth), never `O(n)`.
    #[cfg(test)]
    fn max_probe_groups(&self) -> u32 {
        let mut worst = 0;
        for i in 0..self.slots.len() {
            let f = self.slots[i].0;
            if f == EMPTY {
                continue;
            }
            let p = f.wrapping_mul(PHI);
            let tag = (p & 0x7F) as u8;
            let mut g = self.home_group(p);
            let mut j = 0u32;
            let mut groups = 1u32;
            loop {
                let base = g * GROUP;
                let mut m = self.match_tag(g, tag);
                let mut hit = false;
                while m != 0 {
                    if self.slots[base + m.trailing_zeros() as usize].0 == f {
                        hit = true;
                        break;
                    }
                    m &= m - 1;
                }
                if hit || self.match_empty(g) != 0 {
                    break;
                }
                j += 1;
                groups += 1;
                g = self.descend_group(p, j);
                assert!(
                    groups < 100_000,
                    "probe did not terminate — flood unbounded"
                );
            }
            worst = worst.max(groups);
        }
        worst
    }
}

impl<V> Drop for FreqLine<V> {
    fn drop(&mut self) {
        if std::mem::needs_drop::<V>() {
            for (c, v) in self.slots.iter_mut() {
                if *c != EMPTY {
                    // SAFETY: coord != EMPTY ⇒ value initialized.
                    unsafe { v.assume_init_drop() };
                }
            }
        }
    }
}

impl<V: Clone> Clone for FreqLine<V> {
    fn clone(&self) -> Self {
        let slots = self
            .slots
            .iter()
            .map(|(c, v)| {
                if *c == EMPTY {
                    (EMPTY, MaybeUninit::uninit())
                } else {
                    (*c, MaybeUninit::new(unsafe { v.assume_init_ref() }.clone()))
                }
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        FreqLine {
            ctrl: self.ctrl.clone(),
            slots,
            gshift: self.gshift,
            gmask: self.gmask,
            bits: self.bits,
            len: self.len,
        }
    }
}

/// **The frequency map — the NB (Non-Being) face of the storage trinity.**
///
/// The opaque golden router. An opaque key routes by its FOLD (its frequency, a `u64`); the map
/// keeps no key at all — the frequency IS the address (`key_routes_iff_fold_distinguishes`). The
/// 16-byte pointer and the key bytes are gone; only the 8-byte frequency remains, and its storage is
/// **independent of key length** (17 B/slot — 8-byte coord + 1-byte tag + value — whether the key
/// is 8 bytes or a kilobyte).
///
/// The three storage faces, the trinity `x = B/U`:
/// * [`CoordMap`] / [`Regen`] — **B** (Being): coordinate keys, address round-trips, stores nothing.
/// * [`Table`] / [`Stored`] — **B/U**: opaque keys, keeps the key to confirm exactly.
/// * `FreqMap` — **NB** (Non-Being): opaque keys, the fold collapses the key, only the frequency
///   survives; stores nothing, and rejects misses through the control — the Null cell's coarse
///   first reading (`golden_control_is_the_first_flaw`), whose cache-resident density is the
///   derived description — while the flood-immune PHI-descent underneath is untouched (immune by
///   construction).
///
/// **The one tradeoff.** The fold is lossy, so two distinct keys with the same 64-bit fold collide,
/// and a non-member query whose fold equals a member's is a false positive — both `2^-64` (zero over
/// millions of probes). This is the map for dedup, joins, caches, counters, indexes on high-entropy
/// keys, where `2^-64` is "never". A map that must reject arbitrary non-members exactly, or return
/// the key, wants [`Table`]. `FreqMap` carries frequencies, not keys.
#[derive(Clone, Debug, Default)]
pub struct FreqMap<K, V> {
    inner: FreqLine<V>,
    _k: std::marker::PhantomData<K>,
}

impl<V> std::fmt::Debug for FreqLine<V> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FreqLine")
            .field("bits", &self.bits)
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}
impl<V> Default for FreqLine<V> {
    fn default() -> Self {
        Self::with_bits(3)
    }
}

impl<K: Coord, V> FreqMap<K, V> {
    /// The key's frequency (its fold), dodging the two reserved coordinate sentinels `EMPTY` and
    /// `EMPTY-1`. Branchless: `min(c, EMPTY-2)` folds exactly those two top values to `EMPTY-2`
    /// and leaves every other frequency untouched (one `cmp`+`cmov`, no branch on the hot path).
    /// Proven: the clamp never emits a sentinel (`GroupProbe.clamp_avoids_sentinels`), is the
    /// identity below the top (`clamp_injective_below`), and its whole distortion is one 3-point
    /// fiber — added collision mass `2/2^64` (`clamp_top_fiber`), the price of the in-band Null.
    #[inline]
    fn freq(k: &K) -> u64 {
        k.coord().min(EMPTY - 2)
    }

    /// A frequency map sized for the **group probe's optimum — dense** (`≈ 1.5·cap` slots, load
    /// ~0.33–0.67). The byte-tag group probe (`GroupProbe.lean`) rejects a miss with one control
    /// word regardless of load — probe work is occupancy over the group width, `w`-fold amplified
    /// against load (`GroupProbe.full_groups_bounded_by_occupancy`, the load inversion) — so,
    /// unlike the old direct-slot band probe, which wanted a sparse table to keep hits
    /// collision-free, density is now strictly better: a smaller footprint
    /// means fewer cold lines on every out-of-cache access. Measured: at 1M/4M keys this matches
    /// hashbrown on misses (the area the sparse table lost, +67%) and stays within ~15% on hits,
    /// where `≈ 3·cap` (the former read-tuned sizing) was slower on BOTH. The load knob is
    /// `LoadFactorFrontier`'s, not a security flag — the probe is always immune.
    pub fn with_capacity(cap: usize) -> Self {
        FreqMap {
            inner: FreqLine::with_bits(bits_for_slots(cap.saturating_mul(3) / 2)),
            _k: std::marker::PhantomData,
        }
    }

    /// Alias of [`with_capacity`](Self::with_capacity) — kept for source compatibility. The group probe's optimum is the
    /// same dense sizing for read- and stream-heavy work alike; the former sparse/dense split was
    /// calibrated for the retired direct-slot probe.
    pub fn stream_with_capacity(cap: usize) -> Self {
        Self::with_capacity(cap)
    }

    /// Look up a key by its frequency. `2^-64` false-positive on non-members (see the type docs).
    #[inline]
    pub fn get(&self, k: &K) -> Option<&V> {
        self.inner.get(Self::freq(k))
    }

    /// Insert `k → new`, resolving a frequency clash with `f` (`|new, old| …`).
    #[inline]
    pub fn insert_with(&mut self, k: &K, new: V, f: impl FnOnce(V, V) -> V) {
        self.inner.insert_with(Self::freq(k), new, f);
    }

    /// Insert `k → v`, last write wins.
    #[inline]
    pub fn insert(&mut self, k: &K, v: V) {
        self.inner.insert_with(Self::freq(k), v, |new, _| new);
    }

    /// The number of live frequencies.
    pub fn len(&self) -> usize {
        self.inner.len
    }
    /// Whether the map is empty.
    pub fn is_empty(&self) -> bool {
        self.inner.len == 0
    }
    /// The slot capacity (the frequency line length).
    pub fn capacity(&self) -> usize {
        self.inner.slots.len()
    }

    /// Iterate the live values (arbitrary order). The key is not recoverable from the NB fold —
    /// `values` is the reduce input; use [`CoordMap`] if you need the keys back.
    pub fn values(&self) -> impl Iterator<Item = &V> {
        self.inner.iter_live().map(|(_, v)| v)
    }

    /// **The stream read, pipelined** ([`Table::get_each`] on the group probe): probe each key,
    /// prefetching the home group `P` folds ahead so the miss latency is hidden
    /// (`MemoryLevelParallelism.optimal_depth_hides`). Visits `(key, Option<&value>)` in order.
    pub fn get_each<'a, F>(&'a self, keys: &'a [K], mut visit: F)
    where
        F: FnMut(&'a K, Option<&'a V>),
    {
        const P: usize = 16;
        let m = &self.inner;
        let n = keys.len();
        if n <= P || m.slots.len() <= (1 << 15) {
            for k in keys {
                visit(k, m.get(Self::freq(k)));
            }
            return;
        }
        for k in &keys[..P] {
            m.prefetch_group(Self::freq(k).wrapping_mul(PHI));
        }
        for i in 0..n {
            visit(&keys[i], m.get(Self::freq(&keys[i])));
            if i + P < n {
                m.prefetch_group(Self::freq(&keys[i + P]).wrapping_mul(PHI));
            }
        }
    }

    /// Reduce the whole table in parallel over live values — [`Table::encircle`] on the group probe.
    pub fn encircle<M, R, C>(&self, id: M, residual: R, combine: C) -> M
    where
        M: Send + Sync + Clone,
        R: Fn(&V) -> M + Sync,
        C: Fn(M, M) -> M + Sync,
        V: Sync,
    {
        self.inner.encircle(id, residual, combine)
    }

    /// **The threaded stream read** ([`Table::get_all`] on the group probe): split the keys one slice
    /// per core, each pipelines internally into a disjoint output slice. A read can't affect another,
    /// so the split is safe and `out[i] = get(keys[i])`, order preserved.
    pub fn get_all<'a>(&'a self, keys: &'a [K]) -> Vec<Option<&'a V>>
    where
        K: Sync,
        V: Sync,
    {
        let n = keys.len();
        let mut out: Vec<Option<&'a V>> = vec![None; n];
        let pool = par::Pool::global();
        if pool.width() <= 1 || n < 1 << 15 {
            let mut w = 0;
            self.get_each(keys, |_, v| {
                out[w] = v;
                w += 1;
            });
            return out;
        }
        let tasks = pool.width();
        let chunk = n.div_ceil(tasks);
        let optr = par::SendPtr(out.as_mut_ptr());
        pool.dispatch(tasks, |t| {
            let start = t * chunk;
            if start >= n {
                return;
            }
            let end = (start + chunk).min(n);
            let mut w = start;
            self.get_each(&keys[start..end], |_, v| {
                // SAFETY: worker t writes only its disjoint [start,end); barrier before the read.
                unsafe { *optr.add(w) = v };
                w += 1;
            });
        });
        out
    }

    /// **The fused parallel key-stream reduce** ([`Table::get_reduce`] on the group probe): each core
    /// pipelines its slice and folds locally, partials combined once — no `N`-alloc.
    pub fn get_reduce<'a, M, Rf, C>(&'a self, keys: &'a [K], id: M, map: Rf, combine: C) -> M
    where
        K: Sync,
        V: Sync,
        M: Send + Sync + Clone,
        Rf: Fn(Option<&'a V>) -> M + Sync,
        C: Fn(M, M) -> M + Sync,
    {
        let reduce_range = |start: usize, end: usize| -> M {
            let mut acc = id.clone();
            self.get_each(&keys[start..end], |_, v| {
                acc = combine(core::mem::replace(&mut acc, id.clone()), map(v));
            });
            acc
        };
        let n = keys.len();
        let pool = par::Pool::global();
        if pool.width() <= 1 || n < 1 << 15 {
            return reduce_range(0, n);
        }
        let tasks = (pool.width() * 4).min(n);
        let chunk = n.div_ceil(tasks);
        let mut partials: Vec<M> = (0..tasks).map(|_| id.clone()).collect();
        let pptr = par::SendPtr(partials.as_mut_ptr());
        pool.dispatch(tasks, |t| {
            let start = t * chunk;
            if start >= n {
                return;
            }
            let end = (start + chunk).min(n);
            // SAFETY: task t writes only partials[t]; disjoint by t; barrier before merge.
            unsafe { *pptr.add(t) = reduce_range(start, end) };
        });
        partials.into_iter().fold(id, &combine)
    }
}

impl<K: Coord> FreqMap<K, i64> {
    /// Count: add `v` to the running total at `k`'s frequency (the B/U accumulator face).
    #[inline]
    pub fn add(&mut self, k: &K, v: i64) {
        self.inner
            .insert_with(Self::freq(k), v, |new, old| new + old);
    }
}

#[cfg(test)]
mod freqline_flood {
    //! Phase-4 gate: the ·PHI-collapse reads home/tag/descent from the fold's own bits, so an
    //! adversary who controls the fold's top window controls the home group directly. Flood immunity
    //! must then rest ENTIRELY on the descent separating distinct folds within the radix depth (not on
    //! any home-spread). These build the sharpest floods and assert the probe stays bounded.
    use super::{FreqMap, PHI};

    fn assert_bounded(keys: &[u64], label: &str) {
        let mut m: FreqMap<u64, i64> = FreqMap::with_capacity(keys.len());
        for &k in keys {
            m.insert(&k, 1);
        }
        assert_eq!(m.len(), keys.len(), "{label}: all distinct keys stored");
        for &k in keys {
            assert!(m.get(&k).is_some(), "{label}: present key resolves");
        }
        let worst = m.inner.max_probe_groups();
        assert!(
            worst < 128,
            "{label}: flood must stay radix-bounded, got worst {worst} groups (n = {})",
            keys.len()
        );
    }

    /// Worst case for a top-window-first descent read from the fold's own bits: small sequential
    /// integers. `freq(k) = k`, so every key's home window (top bits) is 0 AND the descent's first
    /// several windows are 0 — they differ only in the low bits. If the descent still separates them
    /// within the radix depth, the collapse is flood-safe for the hardest input.
    #[test]
    fn small_sequential_ints_stay_bounded() {
        let keys: Vec<u64> = (0..12_000u64).collect();
        assert_bounded(&keys, "small-sequential");
    }

    /// The classic multiples attack — all keys share the low bits; here also the top bits (they are
    /// `i << 40`, so for i < 2^12 the top ~12 bits vary but the middle is zero). Distinct folds,
    /// so the descent separates.
    #[test]
    fn multiples_attack_stays_bounded() {
        let keys: Vec<u64> = (1..=12_000u64).map(|i| i << 20).collect();
        assert_bounded(&keys, "multiples");
    }

    /// Keys whose top window collides directly (the collapse's home is the fold's top window): pin the
    /// top 16 bits to 0, vary the rest. Every key homes to group 0.
    #[test]
    fn pinned_home_window_stays_bounded() {
        // top 16 bits zero; the low 48 bits are a PHI-scrambled counter (distinct, dense).
        let keys: Vec<u64> = (0..12_000u64).map(|i| i.wrapping_mul(PHI) >> 16).collect();
        assert_bounded(&keys, "pinned-home");
    }
}
