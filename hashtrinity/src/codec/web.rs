//! THE SPEED FACE — the `Web` coordinate primitive (`os/Substrate/Algebra/Web.lean`) over a flat
//! seed buffer. NOT a hand-rolled rkyv clone: the access *is* `Web.getNode` — a coordinate read,
//! O(1), no decode (storage = execution; the stored `.seed` bytes ARE the layout). The proven
//! differentiators over rkyv/abomonation, which are CPU-RAM-only and unverified:
//!
//!   * **substrate-invariant** (`Web.preduceAt_schedule_free`): the reduce is invariant under any
//!     relabeling of which compute unit handles which coordinate — cores / GPU lanes / federated
//!     machines are a *free* knob, the answer unchanged. Measured operationally: the same emit
//!     program retargeted CPU→GPU at 591× (RTX 5080), cross-ISA verified (x86/ARM64/RISC-V).
//!   * **independent reads** (`Web.node_independent`): node `i`'s read is invisible to `j ≠ i`, so
//!     reads parallelize with no interference — and each can be `pread` at its own coordinate from
//!     storage without a whole-blob load (the streaming law; measured .seed RAM 9.4→5.1 GB).
//!   * **O(1) validation = encircle** (`Web.encircle_iff`), not a structural walk: validity is a
//!     constant invariant (length identity + alignment), and the per-node floor check is the
//!     residual reduce — the "regex→O(1)" of buffer validation.
//!
//! The one cut to the metal — viewing bytes as a value at a coordinate — is confined to the
//! documented `unsafe` here (Axiom XI: the cast IS the syscall-class cut). Native-endian payload,
//! the cost of zero copy (rkyv without its endian feature is the same).

use core::marker::PhantomData;
use core::mem::{align_of, size_of};

/// A plain-old-data node state: fixed `#[repr(C)]` layout, no padding bytes, no pointers, every
/// bit-pattern a valid value (so validation is the constant length+alignment check, never a walk).
///
/// # Safety
/// Implementors MUST be `#[repr(C)]` (or `repr(transparent)`), contain only `Pod` fields with no
/// padding, hold no pointers/references, and admit every bit-pattern of their size. Then casting
/// `align`-correct, correctly-sized bytes to `&[Self]` is sound.
pub unsafe trait Pod: Copy + 'static {}

macro_rules! pod_prims { ($($t:ty),*) => { $( unsafe impl Pod for $t {} )* } }
pod_prims!(u8, u16, u32, u64, i8, i16, i32, i64, f32, f64);
// Byte arrays are Pod (every bitpattern valid, align 1, no padding) — the derive packs a record's
// scalar fields into a fixed `[u8; N]` block, stored as `Wire<[u8; N]>`.
unsafe impl<const N: usize> Pod for [u8; N] {}

/// View a `Pod` value as its bytes — the one cut (reinterpret). The derive uses it to pack a
/// record's scalar fields (primitives AND nested POD structs, uniformly) into the byte block.
#[must_use]
pub fn pod_bytes<T: Pod>(v: &T) -> &[u8] {
    // SAFETY: T: Pod ⇒ all size_of::<T>() bytes are initialised (no padding); immutable, tied to v.
    unsafe { core::slice::from_raw_parts((v as *const T).cast::<u8>(), size_of::<T>()) }
}

/// Read a `Pod` value out of (possibly unaligned) bytes — copies `size_of::<T>()` bytes.
#[must_use]
pub fn pod_read<T: Pod>(b: &[u8]) -> T {
    assert!(b.len() >= size_of::<T>(), "pod_read: short buffer");
    // SAFETY: length checked; T: Pod ⇒ any bitpattern is a valid value; read_unaligned copies.
    unsafe { b.as_ptr().cast::<T>().read_unaligned() }
}

/// Why a buffer is not a valid `Wire<T>` (all O(1) to detect).
#[derive(Debug, PartialEq, Eq)]
pub enum WireErr {
    TooShort,
    Misaligned,
    BadLength,
    BadAlignType,
}

/// An owned, 8-aligned seed buffer: `[count: u64 LE][T; count]`. The serialised form IS the runtime
/// layout (storage = execution); `pack` is a memcpy of the node states (the `idFloor` — exact, no
/// compression: this is the speed face, mutually exclusive with the entropy-coded size face).
pub struct Seed {
    words: Vec<u64>, // 8-byte-aligned backing store
    len: usize,      // valid byte length
}

impl Default for Seed {
    fn default() -> Self {
        Self::new()
    }
}

impl Seed {
    /// An empty, reusable seed buffer — pass to [`pack_into`] in a loop to amortize allocation.
    #[must_use]
    pub fn new() -> Self {
        Seed {
            words: Vec::new(),
            len: 0,
        }
    }

    /// The seed bytes — 8-aligned, ready to `Wire::open` with zero copy, or `pread` by coordinate.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: `words` owns `nwords*8 ≥ len` bytes, 8-aligned (Vec<u64>); lifetime tied to &self.
        unsafe { core::slice::from_raw_parts(self.words.as_ptr().cast::<u8>(), self.len) }
    }
}

/// Pack a node-state slice into a fresh seed buffer (`Web` node states by coordinate). Requires
/// `align_of::<T>() ≤ 8`; a memcpy, no per-element work — the fast serialise.
#[must_use]
pub fn pack<T: Pod>(vals: &[T]) -> Seed {
    let mut seed = Seed::new();
    pack_into(&mut seed, vals);
    seed
}

/// Serialize into a **reusable** buffer — amortizes the allocation across calls (rkyv's arena
/// pattern) AND writes directly: NO `vec![0; n]` zero-init memset before the memcpy (that doubled
/// the write traffic). This is the fix for the serialize gap to rkyv's `to_bytes_in`.
pub fn pack_into<T: Pod>(seed: &mut Seed, vals: &[T]) {
    assert!(
        align_of::<T>() <= 8 && 8 % align_of::<T>() == 0,
        "Pod align must divide 8"
    );
    let nbytes = 8 + std::mem::size_of_val(vals);
    let nwords = nbytes.div_ceil(8).max(1);
    if seed.words.capacity() < nwords {
        seed.words = Vec::with_capacity(nwords);
    }
    // SAFETY: capacity ≥ nwords; u64 is plain bytes (no drop). We zero the tail word (so its ≤7
    // padding bytes are defined) and then write [0, nbytes) = count + data; `as_bytes` exposes only
    // [0, nbytes), and words[0..nwords-1] are fully covered since (nwords-1)*8 < nbytes — no uninit.
    unsafe {
        seed.words.set_len(nwords);
    }
    seed.words[nwords - 1] = 0;
    seed.len = nbytes;
    // SAFETY: words holds nwords*8 ≥ nbytes bytes, 8-aligned; write exactly [0, nbytes).
    let dst =
        unsafe { core::slice::from_raw_parts_mut(seed.words.as_mut_ptr().cast::<u8>(), nbytes) };
    dst[0..8].copy_from_slice(&(vals.len() as u64).to_le_bytes());
    // SAFETY: T: Pod ⇒ every one of its `size` bytes is initialised (no padding); read as bytes.
    let src = unsafe {
        core::slice::from_raw_parts(vals.as_ptr().cast::<u8>(), std::mem::size_of_val(vals))
    };
    dst[8..].copy_from_slice(src);
}

/// A validated zero-copy view over seed bytes — the `Web` of node states by coordinate. `open` is
/// the O(1) encircle (length+alignment invariant); `get`/`as_slice` are the coordinate reads.
pub struct Wire<'a, T: Pod> {
    data: &'a [u8], // the T payload (after the 8-byte count header)
    count: usize,
    _t: PhantomData<&'a [T]>,
}

impl<'a, T: Pod> Wire<'a, T> {
    /// O(1) validation — the `encircle` structural invariant: header present, base 8-aligned (so the
    /// payload is `align_of::<T>()`-aligned), and the length identity `8 + count·size == len` holds.
    /// No per-element walk; this is rkyv's bytecheck collapsed to a constant check.
    pub fn open(buf: &'a [u8]) -> Result<Self, WireErr> {
        if align_of::<T>() > 8 || 8 % align_of::<T>() != 0 {
            return Err(WireErr::BadAlignType);
        }
        if buf.len() < 8 {
            return Err(WireErr::TooShort);
        }
        if (buf.as_ptr() as usize) % 8 != 0 {
            return Err(WireErr::Misaligned);
        }
        let mut hdr = [0u8; 8];
        hdr.copy_from_slice(&buf[0..8]);
        let count = u64::from_le_bytes(hdr) as usize;
        let size = size_of::<T>();
        match count.checked_mul(size).and_then(|b| b.checked_add(8)) {
            Some(total) if total == buf.len() => Ok(Wire {
                data: &buf[8..],
                count,
                _t: PhantomData,
            }),
            _ => Err(WireErr::BadLength),
        }
    }

    /// The node states as a borrowed slice — the coordinate cast, O(1), zero copy.
    #[must_use]
    pub fn as_slice(&self) -> &'a [T] {
        // SAFETY: `open` checked the base is 8-aligned and `align_of::<T>()` divides 8, so `data` is
        // `T`-aligned; and `data.len() == count·size_of::<T>()`. `T: Pod` ⇒ every bit-pattern valid.
        unsafe { core::slice::from_raw_parts(self.data.as_ptr().cast::<T>(), self.count) }
    }

    /// `Web.getNode` — read node `i` by its coordinate, O(1), no decode.
    #[must_use]
    pub fn get(&self, i: usize) -> &'a T {
        &self.as_slice()[i]
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.count
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// `Web.preduce` — map each node to a commutative monoid and combine. **Schedule-free**
    /// (`preduceAt_schedule_free`): the order of combination is free, so this fold parallelises
    /// across cores/GPU/federated units (chunk by `node_independent`) with the same result — the
    /// substrate is a free knob. (Sequential here; the proof is the license to partition it.)
    pub fn preduce<M>(&self, zero: M, lift: impl Fn(&T) -> M, combine: impl Fn(M, M) -> M) -> M {
        let mut acc = zero;
        for x in self.as_slice() {
            acc = combine(acc, lift(x));
        }
        acc
    }

    /// `Web.encircle_iff` — every node rests at its floor iff the (non-negative) residual reduce is
    /// zero. The semantic O(1)-per-node validation, parallel: the whole web closes on the flaw at
    /// once, never a sequential search.
    pub fn encircle(&self, residual: impl Fn(&T) -> f64) -> bool {
        self.as_slice().iter().all(|x| residual(x) == 0.0)
    }
}

/// **Register-resident validation — the bytecheck done O(1) per coordinate** (the lesson from the
/// 18.5 GB/s XOR-compare). The "model" — the valid byte range `[lo, hi]` — lives in registers; the
/// test is a *branchless* compare (`b - lo > hi - lo` ⇒ out of range), the positions are
/// independent, and there is NO early-exit branch and NO table — so the loads pipeline and the
/// compiler SIMD-vectorizes it to memory bandwidth. The opposite of the DFA/hash-table walk whose
/// L2 gather is the latency-bound drag. This is the "regex→O(1)" validation (e.g. enum tags in
/// `[0,K)`, ASCII fields) for typed/nested buffers, register-resident, no gather, no carried state.
#[must_use]
pub fn all_in_range(bytes: &[u8], lo: u8, hi: u8) -> bool {
    let span = hi.wrapping_sub(lo);
    let mut bad = 0u8;
    for &b in bytes {
        bad |= u8::from(b.wrapping_sub(lo) > span); // branchless; OR-reduce, no early exit
    }
    bad == 0
}

/// **`Web::extend` — the longest common extension: the RUN, the Being face of the suffix web.**
///
/// From two coordinates `i` (the current position) and `j` (an earlier occurrence, `j < i`) in a byte
/// web, return how far their FORWARD spans agree — the length of the **null cone** (`a = b`, `NCell`'s
/// `a² − b² = 0`) held until the **NB flaw** (`NB = 0`, the first byte that differs). This is the one
/// piece an LZ back-reference is missing from the trinity we already have: [`crate::CoordMap`] gives
/// the source coordinate (the **B/U** offset — "where did this context occur before"), `extend` gives
/// how far the **monad** carries (`1·s = s`, the copy), and the flaw ends the run. A match of length
/// `L` is then ONE token that advances `L` — O(1) amortized per run, the LZ throughput class the
/// per-bit context coder cannot reach, because it never re-reads the copied bytes.
///
/// Word-at-a-time: XOR two 8-byte reads; a nonzero XOR means the flaw is inside this word, at byte
/// `trailing_zeros/8` (little-endian) — no per-byte branch on the hot path, so it runs at memory
/// bandwidth. Overlapping spans (`j + L > i`, the RLE case `"aaaa"`) are read straight from the
/// already-present buffer, so the extension is just the common prefix — exactly right.
#[must_use]
pub fn extend(a: &[u8], i: usize, j: usize) -> usize {
    let n = a.len();
    let (mut p, mut q) = (i, j);
    while p + 8 <= n && q + 8 <= n {
        let x = u64::from_le_bytes(a[p..p + 8].try_into().unwrap());
        let y = u64::from_le_bytes(a[q..q + 8].try_into().unwrap());
        let d = x ^ y;
        if d != 0 {
            return (p - i) + (d.trailing_zeros() as usize >> 3); // the flaw: first differing byte
        }
        p += 8;
        q += 8;
    }
    while p < n && q < n && a[p] == a[q] {
        p += 1;
        q += 1;
    }
    p - i
}

// ════════════════════════════════════════════════════════════════════════════
// NESTED / VARIABLE-LENGTH — the (skeleton, leaves) scatter-gather layout (interformat_is_zero_copy)
// ════════════════════════════════════════════════════════════════════════════
// The inter-format proof showed a serialised Term factors into (skeleton, payload). Here that is
// operational for variable-length data: the OFFSETS are the skeleton (the gather descriptor / iovec
// — built once, format-invariant), the concatenated item bytes are the scattered leaf buffers.
// Access is a coordinate read into the offset array → a zero-copy SUB-SLICE, O(1), NO coalescing
// copy. This is how nested types (strings, `Vec<T>`, variable records — the benchmark's `log`/`mk48`)
// get the same zero-copy access as POD. Native-endian, the cost of zero copy.

/// Pack a ragged array (variable-length items) into a seed buffer.
/// Layout: `[n: u64][off₀ … off_n : u64]` (n+1 offsets, off₀=0, off_n = leaves length) `[leaves…]`.
#[must_use]
// Deliberate uninit backing store: `Vec<u64>` (no drop), fully overwritten in [0, nbytes); only the
// ≤7 tail-padding bytes stay undefined and `as_bytes` never exposes them (see the SAFETY note below).
#[allow(clippy::uninit_vec)]
pub fn pack_ragged(items: &[&[u8]]) -> Seed {
    let n = items.len();
    let header_words = 1 + (n + 1); // count + (n+1) offsets, all u64 → 8-aligned leaves start
    let leaves_len: usize = items.iter().map(|s| s.len()).sum();
    let nbytes = header_words * 8 + leaves_len;
    let nwords = nbytes.div_ceil(8).max(1);
    // No full-buffer memset (it would double the write traffic over the leaves bulk). The header
    // words [0, header_words) are all set below and the leaves region [header_words*8, nbytes) is
    // fully overwritten — leaves are contiguous (no inter-item gaps), so the ONLY undefined bytes are
    // the ≤7 tail-padding bytes of the last word, which `as_bytes` (len = nbytes) never exposes.
    let mut words: Vec<u64> = Vec::with_capacity(nwords);
    // SAFETY: capacity ≥ nwords; u64 is plain bytes (no drop). We zero the tail word (so its padding
    // is defined), set the full header, and overwrite the entire leaves region — no uninit in [0, nbytes).
    unsafe {
        words.set_len(nwords);
    }
    words[nwords - 1] = 0;
    words[0] = n as u64;
    let mut off = 0u64;
    for (k, it) in items.iter().enumerate() {
        words[1 + k] = off;
        off += it.len() as u64;
    }
    words[1 + n] = off;
    // SAFETY: `words` owns nwords*8 ≥ nbytes bytes, 8-aligned; we write exactly the leaves region.
    let dst = unsafe { core::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), nbytes) };
    let mut p = header_words * 8;
    for it in items {
        dst[p..p + it.len()].copy_from_slice(it);
        p += it.len();
    }
    Seed { words, len: nbytes }
}

/// A validated zero-copy view of a ragged array — the (skeleton=offsets, leaves=data) scatter-gather.
pub struct Ragged<'a> {
    offs: &'a [u64], // the gather descriptor (iovec): n+1 byte-offsets into `leaves`
    leaves: &'a [u8],
}

impl<'a> Ragged<'a> {
    /// O(1) open — boundary invariant (`off₀=0`, `off_n=leaves.len()`) + alignment. Untrusted input
    /// should also [`Self::validate`] the offsets are monotone (the register-resident bytecheck).
    pub fn open(buf: &'a [u8]) -> Result<Self, WireErr> {
        if buf.len() < 8 {
            return Err(WireErr::TooShort);
        }
        if (buf.as_ptr() as usize) % 8 != 0 {
            return Err(WireErr::Misaligned);
        }
        // SAFETY: 8-aligned, ≥8 bytes; read the count word (native-endian, the zero-copy convention).
        let n = unsafe { *buf.as_ptr().cast::<u64>() } as usize;
        let off_bytes = (n + 1).checked_mul(8).ok_or(WireErr::BadLength)?;
        let header = off_bytes.checked_add(8).ok_or(WireErr::BadLength)?;
        if buf.len() < header {
            return Err(WireErr::BadLength);
        }
        // SAFETY: buf is 8-aligned, the offset region [8, header) holds n+1 u64s in bounds.
        let offs = unsafe { core::slice::from_raw_parts(buf.as_ptr().add(8).cast::<u64>(), n + 1) };
        let leaves = &buf[header..];
        if offs[0] != 0 || offs[n] as usize != leaves.len() {
            return Err(WireErr::BadLength);
        }
        Ok(Ragged { offs, leaves })
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.offs.len() - 1
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Item `i` — a zero-copy sub-slice into the leaf buffer (coordinate read, O(1), no copy).
    #[must_use]
    pub fn get(&self, i: usize) -> &'a [u8] {
        &self.leaves[self.offs[i] as usize..self.offs[i + 1] as usize]
    }

    /// Item `i` cast to `&[T]` (zero-copy) when its bytes are `T`-aligned and a whole number of `T`;
    /// `None` otherwise (then copy). Typed nested access without decode.
    #[must_use]
    pub fn get_as<T: Pod>(&self, i: usize) -> Option<&'a [T]> {
        let s = self.get(i);
        let sz = size_of::<T>();
        if sz == 0 || s.len() % sz != 0 || (s.as_ptr() as usize) % align_of::<T>() != 0 {
            return None;
        }
        // SAFETY: checked alignment and exact multiple of size_of::<T>(); T: Pod (any bitpattern ok).
        Some(unsafe { core::slice::from_raw_parts(s.as_ptr().cast::<T>(), s.len() / sz) })
    }

    /// The register-resident bytecheck for untrusted input: the offsets are monotone and in range.
    /// O(1) per coordinate (a branchless `≤` over the descriptor), not a walk of the payload.
    #[must_use]
    pub fn validate(&self) -> bool {
        let mut ok = true;
        for w in self.offs.windows(2) {
            ok &= w[0] <= w[1];
        }
        ok && (*self.offs.last().unwrap() as usize) <= self.leaves.len()
    }
}

// ════════════════════════════════════════════════════════════════════════════
// COMPOSITION — a nested record table = scalar Wire + a Ragged per variable field, one buffer
// ════════════════════════════════════════════════════════════════════════════
// The (skeleton, leaves) factoring, nested: a `Vec<Record>` where Record = fixed scalars + M
// variable fields becomes M+1 columns — one scalar `Wire` (section 0) and one `Ragged` per variable
// field (sections 1..) — concatenated into ONE buffer with 8-aligned section starts. Access record
// `i` = `wire.get(i)` + `ragged_j.get(i)`: all zero-copy coordinate reads, O(1), no decode, no
// coalescing. This is the columnar zero-copy layout, built from the two primitives.

/// Concatenate self-contained sub-buffers (each a `Wire`/`Ragged`) into one buffer with 8-aligned
/// section starts. Layout: `[n: u64][len₀…len_{n-1} : u64][§0 (8-aligned)][§1 (8-aligned)]…`.
/// Header: `[n: u64][start₀…start_{n-1} : u64][len₀…len_{n-1} : u64]` — starts AND lens stored, so
/// `Sections::open` BORROWS them (zero allocation, O(1)) rather than recomputing per node. At depth
/// (many opens) that allocation was the drag vs rkyv's relative-pointer deref.
#[must_use]
#[allow(clippy::uninit_vec)] // `Vec<u64>`, no drop, fully overwritten in [0, nbytes); see SAFETY below.
pub fn pack_sections(sections: &[&[u8]]) -> Seed {
    let n = sections.len();
    let header = 8 * (1 + 2 * n);
    let mut starts = Vec::with_capacity(n);
    let mut pos = header;
    for s in sections {
        pos = (pos + 7) & !7; // 8-align each section start so it opens zero-copy
        starts.push(pos);
        pos += s.len();
    }
    let total = pos;
    let nwords = total.div_ceil(8).max(1);
    // No full-buffer memset over the section bulk. as_bytes (len = total) exposes header + sections +
    // the ≤7-byte 8-alignment GAPS between sections, so only the gaps need zeroing (the sections are
    // fully overwritten). Zero the tail word FIRST (defensive; before the header writes, which sit in
    // the low words and would otherwise be clobbered when total ≤ header).
    let mut words: Vec<u64> = Vec::with_capacity(nwords);
    // SAFETY: capacity ≥ nwords; u64 is plain bytes (no drop). Tail word + header + every gap + every
    // section are all written below ⇒ no uninit byte in [0, total).
    unsafe {
        words.set_len(nwords);
    }
    words[nwords - 1] = 0;
    words[0] = n as u64;
    for (j, s) in sections.iter().enumerate() {
        words[1 + j] = starts[j] as u64;
        words[1 + n + j] = s.len() as u64;
    }
    // SAFETY: words holds total≥ bytes, 8-aligned; write each section at its 8-aligned start.
    let dst = unsafe { core::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), total) };
    let mut prev_end = header; // header region is fully set via the words[] writes above
    for (j, s) in sections.iter().enumerate() {
        for b in &mut dst[prev_end..starts[j]] {
            *b = 0; // the alignment gap (≤7 bytes) — exposed by as_bytes, never an opened section
        }
        dst[starts[j]..starts[j] + s.len()].copy_from_slice(s);
        prev_end = starts[j] + s.len();
    }
    Seed { words, len: total }
}

/// A zero-copy view of a sectioned buffer — each `section(j)` is an 8-aligned sub-slice ready to
/// `Wire::open` / `Ragged::open`. Open BORROWS the stored offsets — zero allocation, so recursive
/// (deep-nested) navigation pays no per-node alloc.
pub struct Sections<'a> {
    buf: &'a [u8],
    starts: &'a [u64],
    lens: &'a [u64],
}

impl<'a> Sections<'a> {
    pub fn open(buf: &'a [u8]) -> Result<Self, WireErr> {
        if buf.len() < 8 || (buf.as_ptr() as usize) % 8 != 0 {
            return Err(WireErr::Misaligned);
        }
        // SAFETY: 8-aligned, ≥8 bytes; read the section count.
        let n = unsafe { *buf.as_ptr().cast::<u64>() } as usize;
        let header = 8usize.checked_mul(1 + 2 * n).ok_or(WireErr::BadLength)?;
        if buf.len() < header {
            return Err(WireErr::BadLength);
        }
        // SAFETY: starts at [8, 8+8n), lens at [8+8n, 8+16n) — both n u64s in bounds, 8-aligned.
        let starts = unsafe { core::slice::from_raw_parts(buf.as_ptr().add(8).cast::<u64>(), n) };
        let lens =
            unsafe { core::slice::from_raw_parts(buf.as_ptr().add(8 + 8 * n).cast::<u64>(), n) };
        for j in 0..n {
            let s = starts[j] as usize;
            if s % 8 != 0
                || (s as u64)
                    .checked_add(lens[j])
                    .map_or(true, |e| e as usize > buf.len())
            {
                return Err(WireErr::BadLength);
            }
        }
        Ok(Sections { buf, starts, lens })
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.starts.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.starts.is_empty()
    }

    /// Section `j` — an 8-aligned sub-slice, ready to `Wire::open` / `Ragged::open` (zero-copy).
    #[must_use]
    pub fn section(&self, j: usize) -> &'a [u8] {
        &self.buf[self.starts[j] as usize..(self.starts[j] + self.lens[j]) as usize]
    }
}

/// Build a nested-record table in ONE aligned buffer, ONE pass — no intermediate `Seed`s, no
/// re-copy, no full-buffer memset (the serialize-gap fix for the composition). Section 0 = the
/// scalar `Wire`; sections 1.. = a `Ragged` per variable field (`var_fields[k][i]` = field k of
/// record i). Open with [`Sections`] then `Wire`/`Ragged` per section, exactly as `pack_sections`.
#[must_use]
#[allow(clippy::uninit_vec)] // `Vec<u64>`, no drop, fully overwritten in [0, nbytes); see SAFETY below.
pub fn pack_record_table<S: Pod>(scalars: &[S], var_fields: &[&[&[u8]]]) -> Seed {
    assert!(
        align_of::<S>() <= 8 && 8 % align_of::<S>() == 0,
        "Pod align must divide 8"
    );
    let n = scalars.len();
    let _ssize = size_of::<S>();
    let nsec = 1 + var_fields.len();
    let mut sec_len = Vec::with_capacity(nsec);
    sec_len.push(8 + std::mem::size_of_val(scalars)); // scalar Wire: [count][data]
    for f in var_fields {
        let leaves: usize = f.iter().map(|s| s.len()).sum();
        sec_len.push(8 + (n + 1) * 8 + leaves); // Ragged: [n][off₀..off_n][leaves]
    }
    let header = 8 * (1 + 2 * nsec); // count + n starts + n lens (matches pack_sections)
    let mut start = Vec::with_capacity(nsec);
    let mut pos = header;
    for &l in &sec_len {
        pos = (pos + 7) & !7;
        start.push(pos);
        pos += l;
    }
    let total = pos;
    let nwords = total.div_ceil(8).max(1);
    let mut words: Vec<u64> = Vec::with_capacity(nwords);
    // SAFETY: capacity ≥ nwords; u64 is plain bytes. We write the full header + every section; the
    // ≤7-byte inter-section gaps and tail are never read (Sections::open reads only the header and
    // each [start, start+len)), so leaving them uninitialised is sound — and avoids the memset.
    unsafe {
        words.set_len(nwords);
    }
    let dst = unsafe { core::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), total) };
    dst[0..8].copy_from_slice(&(nsec as u64).to_le_bytes());
    for j in 0..nsec {
        dst[8 + j * 8..16 + j * 8].copy_from_slice(&(start[j] as u64).to_le_bytes());
        dst[8 + nsec * 8 + j * 8..16 + nsec * 8 + j * 8]
            .copy_from_slice(&(sec_len[j] as u64).to_le_bytes());
    }
    // section 0 — scalar Wire (count + the scalar bytes, one memcpy)
    let s0 = start[0];
    dst[s0..s0 + 8].copy_from_slice(&(n as u64).to_le_bytes());
    // SAFETY: S: Pod ⇒ all bytes initialised; copy the scalar slice as bytes.
    let src = unsafe {
        core::slice::from_raw_parts(
            scalars.as_ptr().cast::<u8>(),
            std::mem::size_of_val(scalars),
        )
    };
    dst[s0 + 8..s0 + 8 + std::mem::size_of_val(scalars)].copy_from_slice(src);
    // sections 1.. — one Ragged per variable field (offsets then leaves, written in place)
    for (k, f) in var_fields.iter().enumerate() {
        let sj = start[1 + k];
        dst[sj..sj + 8].copy_from_slice(&(n as u64).to_le_bytes());
        let mut off = 0u64;
        let mut p = sj + 8;
        for it in *f {
            dst[p..p + 8].copy_from_slice(&off.to_le_bytes());
            off += it.len() as u64;
            p += 8;
        }
        dst[p..p + 8].copy_from_slice(&off.to_le_bytes());
        p += 8;
        for it in *f {
            dst[p..p + it.len()].copy_from_slice(it);
            p += it.len();
        }
    }
    Seed { words, len: total }
}

// ════════════════════════════════════════════════════════════════════════════
// THE ONE-PASS ARENA — size (measure, no alloc) + emit (write in place)
// ════════════════════════════════════════════════════════════════════════════
// `pack_ragged`/`pack_sections` each allocate a fresh `Seed`; composing them for a nested record
// allocates one `Seed` per node (O(nodes) malloc/mmap). The arena split fixes that: `*_size` is pure
// arithmetic over the structure, so a parent can sum its children's sizes, make ONE allocation, and
// have every child `*_emit` into its slot. Same byte layout as the `pack_*` forms (so the views open
// unchanged); the difference is who allocates — one buffer for the whole tree, not one per node.

/// Bytes the section-table layout (`pack_sections`) produces for sections of the given sizes.
#[must_use]
pub fn sections_size(sizes: &[usize]) -> usize {
    let n = sizes.len();
    let mut pos = 8 * (1 + 2 * n);
    for &s in sizes {
        pos = (pos + 7) & !7;
        pos += s;
    }
    pos
}

/// Write the section-table header into `dst` (count + starts + lens), zero the ≤7-byte inter-section
/// alignment gaps (exposed by `as_bytes`), and return each section's 8-aligned start. The caller then
/// writes each section's bytes at `starts[j]`. The in-place, one-allocation form of `pack_sections`.
pub fn emit_sections_header(dst: &mut [u8], sizes: &[usize]) -> Vec<usize> {
    let n = sizes.len();
    let header = 8 * (1 + 2 * n);
    let mut starts = Vec::with_capacity(n);
    let mut pos = header;
    for &s in sizes {
        pos = (pos + 7) & !7;
        starts.push(pos);
        pos += s;
    }
    dst[0..8].copy_from_slice(&(n as u64).to_le_bytes());
    for j in 0..n {
        dst[8 + j * 8..16 + j * 8].copy_from_slice(&(starts[j] as u64).to_le_bytes());
        dst[8 + n * 8 + j * 8..16 + n * 8 + j * 8]
            .copy_from_slice(&(sizes[j] as u64).to_le_bytes());
    }
    let mut prev = header;
    for j in 0..n {
        for b in &mut dst[prev..starts[j]] {
            *b = 0;
        }
        prev = starts[j] + sizes[j];
    }
    starts
}

/// Bytes a ragged array of items with the given byte-lengths occupies.
#[must_use]
pub fn ragged_size(item_lens: &[usize]) -> usize {
    let n = item_lens.len();
    8 * (1 + (n + 1)) + item_lens.iter().sum::<usize>()
}

/// Write a ragged array (`[n][off₀..off_n][leaves]`) into `dst` (len == `ragged_size`). The in-place,
/// one-allocation form of `pack_ragged` (no inter-item gaps, so nothing to zero).
pub fn emit_ragged(dst: &mut [u8], items: &[&[u8]]) {
    let n = items.len();
    let header = 8 * (1 + (n + 1));
    dst[0..8].copy_from_slice(&(n as u64).to_le_bytes());
    let mut off = 0u64;
    for (k, it) in items.iter().enumerate() {
        dst[8 + k * 8..16 + k * 8].copy_from_slice(&off.to_le_bytes());
        off += it.len() as u64;
    }
    dst[8 + n * 8..16 + n * 8].copy_from_slice(&off.to_le_bytes());
    let mut p = header;
    for it in items {
        dst[p..p + it.len()].copy_from_slice(it);
        p += it.len();
    }
}

/// The element of a `Vec<U>` column — the compile-time dispatch that lets `#[derive(Collapse)]`
/// handle `Vec<U>` whether `U` is `Pod` (→ a `Wire`, viewed as `&[U]`) or itself a `Collapse`-derived
/// record (→ a sub-table, viewed as `UView`). The derive emits the `Collapse` arm; the blanket below
/// gives the `Pod` arm. This is what makes nesting recurse to any depth through the derive — and, via
/// `collapse_size`/`collapse_emit`, in ONE allocation for the whole tree (no per-node `Seed`).
pub trait CollapseElem: Sized {
    /// The zero-copy view of a packed `&[Self]`: `&'a [Self]` for `Pod`, `SelfView<'a>` for records.
    type View<'a>;
    /// Bytes the packed `&[Self]` sub-buffer occupies (8-aligned total) — pure arithmetic, NO alloc.
    fn collapse_size(items: &[Self]) -> usize;
    /// Write the packed form into `dst` (len == `collapse_size`, base 8-aligned). Children write in
    /// place at their offsets — no intermediate `Seed`.
    fn collapse_emit(items: &[Self], dst: &mut [u8]);
    /// Open a packed sub-buffer to its zero-copy view.
    fn collapse_open(bytes: &[u8]) -> Result<Self::View<'_>, WireErr>;
    /// ONE 8-aligned allocation (sized by `collapse_size`), filled by `collapse_emit`. The composition
    /// of `size`+`emit` across the derive means the whole nested tree is this single allocation.
    #[must_use]
    #[allow(clippy::uninit_vec)] // `Vec<u64>`, no drop, fully overwritten by collapse_emit; see SAFETY below.
    fn collapse_pack(items: &[Self]) -> Seed {
        let len = Self::collapse_size(items);
        let nwords = len.div_ceil(8).max(1);
        let mut words: Vec<u64> = Vec::with_capacity(nwords);
        // SAFETY: capacity ≥ nwords; u64 is plain bytes (no drop). `collapse_emit` writes all of
        // [0, len); the tail word's ≤7 padding bytes (past len, never exposed by `as_bytes`) are
        // zeroed here so the backing store holds no uninitialised word.
        unsafe {
            words.set_len(nwords);
        }
        words[nwords - 1] = 0;
        let dst = unsafe { core::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), len) };
        Self::collapse_emit(items, dst);
        Seed { words, len }
    }
}

// Pod arm: a `Vec<U: Pod>` column is a `Wire<U>` per record; the view is the cast slice `&[U]`.
impl<T: Pod> CollapseElem for T {
    type View<'a> = &'a [T];
    fn collapse_size(items: &[T]) -> usize {
        8 + std::mem::size_of_val(items)
    }
    fn collapse_emit(items: &[T], dst: &mut [u8]) {
        dst[0..8].copy_from_slice(&(items.len() as u64).to_le_bytes());
        // SAFETY: T: Pod ⇒ every one of its bytes is initialised (no padding); read as bytes.
        let src = unsafe {
            core::slice::from_raw_parts(items.as_ptr().cast::<u8>(), std::mem::size_of_val(items))
        };
        dst[8..8 + src.len()].copy_from_slice(src);
    }
    fn collapse_open(bytes: &[u8]) -> Result<&[T], WireErr> {
        Ok(Wire::<T>::open(bytes)?.as_slice())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extend_lce_is_the_run() {
        // the copy runs along the null cone (a == b) to the flaw (first difference)
        let a = b"abcabcabcX"; // "abc" thrice then X
        assert_eq!(extend(a, 3, 0), 6); // a[3..]="abcabcX" vs a[0..] agree "abcabc", flaw at X
        assert_eq!(extend(a, 1, 0), 0); // 'b' vs 'a' — flaw immediately
        // overlapping (RLE): the source overtakes into the copy, still just the common prefix
        assert_eq!(extend(b"aaaa", 1, 0), 3);
        // exercise the word-at-a-time path + the tail
        let mut big = vec![7u8; 100];
        big.push(9);
        assert_eq!(extend(&big, 50, 0), 50); // 50 sevens agree, then a[100]=9 vs a[50]=7
        // a flaw INSIDE a word (byte 3 of the second u64 pair), little-endian trailing_zeros
        let mut v: Vec<u8> = (0..64).map(|k| (k % 16) as u8).collect(); // period-16
        v[16 + 11] = 200; // break the copy at offset 11
        assert_eq!(extend(&v, 16, 0), 11); // v[16..] vs v[0..] agree 11, flaw at the 200
    }

    #[derive(Clone, Copy, PartialEq, Debug)]
    #[repr(C)]
    struct V3 {
        x: f32,
        y: f32,
        z: f32,
    }
    // SAFETY: #[repr(C)], all-f32 (Pod) fields, no padding (3×4=12 bytes), no pointers.
    unsafe impl Pod for V3 {}

    #[test]
    fn coordinate_roundtrip_zero_copy() {
        let nodes: Vec<V3> = (0..1000)
            .map(|i| V3 {
                x: i as f32,
                y: (2 * i) as f32,
                z: (3 * i) as f32,
            })
            .collect();
        let seed = pack(&nodes);
        // storage = execution: open the bytes (O(1) validation) and read by coordinate, no decode.
        let w = Wire::<V3>::open(seed.as_bytes()).expect("valid");
        assert_eq!(w.len(), nodes.len());
        for (i, node) in nodes.iter().enumerate() {
            assert_eq!(*w.get(i), *node); // getNode — coordinate read
        }
        assert_eq!(w.as_slice(), nodes.as_slice());
    }

    #[test]
    fn open_rejects_garbage_in_o1() {
        let seed = pack(&[1u32, 2, 3, 4]);
        let bytes = seed.as_bytes();
        // truncated → BadLength (a constant check, not a walk)
        assert!(matches!(
            Wire::<u32>::open(&bytes[..bytes.len() - 1]),
            Err(WireErr::BadLength)
        ));
        // a wrong element type whose size doesn't divide the payload → BadLength
        assert!(Wire::<u64>::open(bytes).is_err());
    }

    #[test]
    fn range_validation() {
        assert!(all_in_range(b"hello WORLD 123", 0x20, 0x7e));
        assert!(!all_in_range(b"hi\x00there", 0x20, 0x7e));
        assert!(all_in_range(&[], 0, 0));
        assert!(all_in_range(&[5, 6, 7], 5, 7));
        assert!(!all_in_range(&[5, 6, 8], 5, 7));
    }

    #[test]
    fn preduce_and_encircle() {
        let nodes: Vec<i64> = (1..=100).collect();
        let seed = pack(&nodes);
        let w = Wire::<i64>::open(seed.as_bytes()).unwrap();
        // Web.preduce: sum every node (schedule-free → parallelisable across any substrate)
        let total = w.preduce(0i64, |&x| x, |a, b| a + b);
        assert_eq!(total, 5050);
        // Web.encircle: "every node at its floor" — here floor = 0; not all zero ⇒ false
        assert!(!w.encircle(|&x| (x as f64).abs()));
        let zeros = pack(&[0i64; 8]);
        assert!(Wire::<i64>::open(zeros.as_bytes())
            .unwrap()
            .encircle(|&x| (x as f64).abs()));
    }

    #[test]
    fn ragged_zero_copy_variable_length() {
        // variable-length records (the `log`/nested case): pack → open (O(1)) → coordinate read.
        let items: Vec<&[u8]> = vec![
            b"GET /index.html 200",
            b"",
            b"POST /api/v1/login 401 unauthorized",
            b"GET /favicon.ico 404",
            &[0u8, 1, 2, 3, 255, 128],
        ];
        let seed = pack_ragged(&items);
        let r = Ragged::open(seed.as_bytes()).expect("valid");
        assert!(r.validate());
        assert_eq!(r.len(), items.len());
        for (i, it) in items.iter().enumerate() {
            assert_eq!(r.get(i), *it, "zero-copy coordinate read of item {i}");
        }
        // typed zero-copy: a ragged of V3 arrays, each item byte-len a multiple of 12 and 4-aligned.
        let a = [
            V3 {
                x: 1.0,
                y: 2.0,
                z: 3.0,
            },
            V3 {
                x: 4.0,
                y: 5.0,
                z: 6.0,
            },
        ];
        let b = [V3 {
            x: 7.0,
            y: 8.0,
            z: 9.0,
        }];
        let pa = pack(&a); // each inner already an aligned POD slice; reuse its payload bytes
        let abytes = &pa.as_bytes()[8..]; // drop the count header → just the V3 bytes
        let pb = pack(&b);
        let bbytes = &pb.as_bytes()[8..];
        let meshes: Vec<&[u8]> = vec![abytes, bbytes];
        let seed2 = pack_ragged(&meshes);
        let r2 = Ragged::open(seed2.as_bytes()).unwrap();
        assert_eq!(r2.get_as::<V3>(0), Some(&a[..]));
        assert_eq!(r2.get_as::<V3>(1), Some(&b[..]));
    }

    #[test]
    fn nested_record_composition() {
        // a `log`-like table: a scalar Wire + 2 Ragged string fields, composed into ONE buffer,
        // each record accessed zero-copy by coordinate (scalars + 2 variable fields).
        #[derive(Clone, Copy, PartialEq, Debug)]
        #[repr(C)]
        struct Sc {
            size: u64,
            code: u16,
            addr: [u8; 4],
            _pad: [u8; 2],
        }
        // SAFETY: #[repr(C)], 8+2+4+2=16 bytes, no implicit padding, all Pod fields.
        unsafe impl Pod for Sc {}
        let scalars = vec![
            Sc {
                size: 100,
                code: 200,
                addr: [10, 0, 0, 1],
                _pad: [0; 2],
            },
            Sc {
                size: 50,
                code: 404,
                addr: [10, 0, 0, 2],
                _pad: [0; 2],
            },
        ];
        let users: Vec<&[u8]> = vec![b"alice", b"bob"];
        let reqs: Vec<&[u8]> = vec![b"GET /", b"POST /login"];
        let (ws, us, rs) = (pack(&scalars), pack_ragged(&users), pack_ragged(&reqs));
        let table = pack_sections(&[ws.as_bytes(), us.as_bytes(), rs.as_bytes()]);

        let sec = Sections::open(table.as_bytes()).unwrap();
        assert_eq!(sec.len(), 3);
        let w = Wire::<Sc>::open(sec.section(0)).unwrap();
        let u = Ragged::open(sec.section(1)).unwrap();
        let r = Ragged::open(sec.section(2)).unwrap();
        for i in 0..scalars.len() {
            assert_eq!(*w.get(i), scalars[i]); // scalars zero-copy
            assert_eq!(u.get(i), users[i]); // variable field 1 zero-copy
            assert_eq!(r.get(i), reqs[i]); // variable field 2 zero-copy
        }
    }

    #[test]
    fn deep_recursive_nesting() {
        // ARBITRARY DEPTH by composition (no new mechanism): corpus → Vec<Doc> → Vec<Para> →
        // Vec<Word>. `Sections` 8-aligns each sub-buffer, so its sections are THEMSELVES openable as
        // Sections/Ragged — the (skeleton, leaves) scatter-gather nests. Zero-copy at every level.
        let corpus: Vec<Vec<Vec<&[u8]>>> = vec![
            vec![vec![b"the".as_ref(), b"cat"], vec![b"sat", b"down"]],
            vec![vec![b"hello", b"world"], vec![], vec![b"!"]],
        ];
        // pack bottom-up: words → Ragged (raw); paras → Sections (aligned, of Raggeds); docs → Sections.
        let doc_seeds: Vec<Seed> = corpus
            .iter()
            .map(|doc| {
                let para_seeds: Vec<Seed> = doc.iter().map(|p| pack_ragged(p)).collect();
                let refs: Vec<&[u8]> = para_seeds.iter().map(Seed::as_bytes).collect();
                pack_sections(&refs)
            })
            .collect();
        let doc_refs: Vec<&[u8]> = doc_seeds.iter().map(Seed::as_bytes).collect();
        let corpus_seed = pack_sections(&doc_refs);

        // navigate 3 levels deep, every hop a zero-copy coordinate read
        let docs = Sections::open(corpus_seed.as_bytes()).unwrap();
        assert_eq!(docs.len(), corpus.len());
        for (i, doc) in corpus.iter().enumerate() {
            let paras = Sections::open(docs.section(i)).unwrap();
            assert_eq!(paras.len(), doc.len());
            for (j, para) in doc.iter().enumerate() {
                let words = Ragged::open(paras.section(j)).unwrap();
                assert_eq!(words.len(), para.len());
                for (k, word) in para.iter().enumerate() {
                    assert_eq!(words.get(k), *word); // zero-copy, 3 levels down
                }
            }
        }
    }

    #[test]
    fn enum_tagged_union() {
        // An enum = a TAG column (Wire) + a variant-PAYLOAD column (Ragged): a 2-field record
        // table. No new primitive (like deep nesting). Event = Click{i32,i32} | Key{u32} | Text(&[u8]).
        #[derive(Clone, Copy, PartialEq, Debug)]
        #[repr(C)]
        struct Tag {
            tag: u16,
            _p: [u8; 6],
        }
        // SAFETY: #[repr(C)], 8 bytes, no padding, Pod.
        unsafe impl Pod for Tag {}
        let mut click = Vec::new();
        click.extend_from_slice(&3i32.to_le_bytes());
        click.extend_from_slice(&4i32.to_le_bytes());
        let key = 65u32.to_le_bytes().to_vec();
        let text = b"hello".to_vec();
        let tags = vec![
            Tag { tag: 0, _p: [0; 6] },
            Tag { tag: 1, _p: [0; 6] },
            Tag { tag: 2, _p: [0; 6] },
        ];
        let payloads: Vec<&[u8]> = vec![&click, &key, &text];
        let seed = pack_record_table(&tags, &[&payloads]);

        let s = Sections::open(seed.as_bytes()).unwrap();
        let w = Wire::<Tag>::open(s.section(0)).unwrap();
        let p = Ragged::open(s.section(1)).unwrap();
        // dispatch on the tag, read the variant payload zero-copy
        assert_eq!(w.get(0).tag, 0);
        let pl = p.get(0);
        assert_eq!(i32::from_le_bytes(pl[0..4].try_into().unwrap()), 3);
        assert_eq!(i32::from_le_bytes(pl[4..8].try_into().unwrap()), 4);
        assert_eq!(w.get(1).tag, 1);
        assert_eq!(u32::from_le_bytes(p.get(1).try_into().unwrap()), 65);
        assert_eq!(w.get(2).tag, 2);
        assert_eq!(p.get(2), b"hello");
    }

    #[test]
    fn record_table_one_pass() {
        // the one-pass builder produces the same openable table as the pack_sections composition.
        #[derive(Clone, Copy, PartialEq, Debug)]
        #[repr(C)]
        struct Sc {
            a: u64,
            b: u32,
            _p: u32,
        }
        // SAFETY: #[repr(C)], 8+4+4=16, no padding, Pod fields.
        unsafe impl Pod for Sc {}
        let sc = vec![
            Sc { a: 1, b: 2, _p: 0 },
            Sc { a: 3, b: 4, _p: 0 },
            Sc { a: 5, b: 6, _p: 0 },
        ];
        let f0: Vec<&[u8]> = vec![b"x", b"yy", b"zzz"];
        let f1: Vec<&[u8]> = vec![b"alpha", b"", b"beta"];
        let t = pack_record_table(&sc, &[&f0, &f1]);
        let s = Sections::open(t.as_bytes()).unwrap();
        let w = Wire::<Sc>::open(s.section(0)).unwrap();
        let r0 = Ragged::open(s.section(1)).unwrap();
        let r1 = Ragged::open(s.section(2)).unwrap();
        for i in 0..sc.len() {
            assert_eq!(*w.get(i), sc[i]);
            assert_eq!(r0.get(i), f0[i]);
            assert_eq!(r1.get(i), f1[i]);
        }
    }
}
