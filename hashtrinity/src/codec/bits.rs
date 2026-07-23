//! The bit-field primitive — ONE spelling of the O(1) field-element chunk at a bit position
//! (`DiscreteArithmetic`: an integer is a discrete field element; a k-bit read/write is one
//! applicative, never a Peano bit loop). Three cursors over one law:
//! [`BitW`] (ascending writer, accumulator + byte flush — also the tANS/huf encoders' inline
//! shape), [`BitR`] (ascending reader, padded unaligned load), [`read_bits_at`] (absolute
//! read at any bit position, the descending decoders' primitive). Buffers are padded by
//! construction (≥ 8 B slack) so every read is one branchless load + shift.

/// Forward chunk bit-writer: `write(v, n)` appends `v`'s low `n` bits LSB-first.
pub(crate) struct BitW {
    pub acc: u64,
    pub cnt: u32,
    pub out: Vec<u8>,
}
impl BitW {
    pub fn new() -> Self {
        BitW { acc: 0, cnt: 0, out: Vec::new() }
    }
    #[inline]
    pub fn write(&mut self, v: u32, n: u32) {
        self.acc |= (u64::from(v) & ((1u64 << n) - 1)) << self.cnt;
        self.cnt += n;
        while self.cnt >= 8 {
            self.out.push(self.acc as u8);
            self.acc >>= 8;
            self.cnt -= 8;
        }
    }
    pub fn finish(mut self) -> Vec<u8> {
        if self.cnt > 0 {
            self.out.push(self.acc as u8);
        }
        self.out
    }
}

/// Forward reader — one padded unaligned u64 load + shift per read, branchless. Owns an
/// 8-byte-padded copy of the input.
pub(crate) struct BitR {
    buf: Vec<u8>,
    bitpos: usize,
}
impl BitR {
    pub fn new(inp: &[u8]) -> Self {
        let mut buf = Vec::with_capacity(inp.len() + 8);
        buf.extend_from_slice(inp);
        buf.extend_from_slice(&[0u8; 8]);
        BitR { buf, bitpos: 0 }
    }
    #[inline]
    pub fn read(&mut self, n: u32) -> u32 {
        let w = read_bits_at(&self.buf, self.bitpos);
        self.bitpos += n as usize;
        (w & ((1u64 << n) - 1)) as u32
    }
}

/// One unaligned u64 at BIT `bit` (buffer padded ≥ 8 B past the top) — ≥ 57 valid bits.
/// The absolute-position read every decoder (tans4, tans4o1, huf4, the raw residuals) rides.
#[inline(always)]
pub(crate) fn read_bits_at(buf: &[u8], bit: usize) -> u64 {
    let byte = bit >> 3;
    u64::from_le_bytes(buf[byte..byte + 8].try_into().unwrap()) >> (bit & 7)
}
