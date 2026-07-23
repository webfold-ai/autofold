//! QUIC packet crypto (RFC 9001) — and the corpus-derived *faster* form. The per-packet cipher is
//! interop-fixed (ChaCha20-Poly1305 packet AEAD + a ChaCha20-block header-protection mask), but the
//! **schedule** is not: each QUIC packet is a self-contained node (nonce = iv⊕pn, no cross-packet
//! state), so the packet stream is `Web.node_independent` / `Federation`'s order-free merge — the same
//! shape as BLAKE3's tree leaves in Song. That independence is a *theorem*, and it licenses processing
//! packets in ANY order, in parallel. So `quic_seal_batch` fans the independent packets across cores
//! (the Web `pmapAt` sweep) — bit-identical to sequential, faster by the order-free structure.
use crate::chacha_poly::{chacha20_block, chacha20poly1305_decrypt, chacha20poly1305_encrypt};

/// The QUIC nonce: `iv` XOR the packet number (big-endian, right-aligned in the low 8 bytes). RFC 9001 §5.3.
fn packet_nonce(iv: &[u8; 12], pn: u64) -> [u8; 12] {
    let mut n = *iv;
    let pnb = pn.to_be_bytes();
    for i in 0..8 { n[4 + i] ^= pnb[i]; }
    n
}

/// **Header-protection mask** — one ChaCha20 block sample (RFC 9001 §5.4.4): counter = `sample[0..4]`
/// (LE), nonce = `sample[4..16]`, mask = the first 5 keystream bytes. The `Table.get` on the keystream:
/// no AEAD, no Poly1305 — just the block read at the sampled coordinate.
pub fn quic_hp_mask(hp_key: &[u8; 32], sample: &[u8; 16]) -> [u8; 5] {
    let counter = u32::from_le_bytes([sample[0], sample[1], sample[2], sample[3]]);
    let mut nonce = [0u8; 12]; nonce.copy_from_slice(&sample[4..16]);
    let b = chacha20_block(hp_key, counter, &nonce);
    [b[0], b[1], b[2], b[3], b[4]]
}

/// Seal one packet: payload → ciphertext‖tag, with `header` as AAD. The one node's work.
pub fn quic_seal(key: &[u8; 32], iv: &[u8; 12], pn: u64, header: &[u8], payload: &[u8]) -> Vec<u8> {
    let nonce = packet_nonce(iv, pn);
    let (mut ct, tag) = chacha20poly1305_encrypt(key, &nonce, payload, header);
    ct.extend_from_slice(&tag);
    ct
}
/// Open one packet — `None` on tag failure (integrity at the cell).
pub fn quic_open(key: &[u8; 32], iv: &[u8; 12], pn: u64, header: &[u8], sealed: &[u8]) -> Option<Vec<u8>> {
    if sealed.len() < 16 { return None; }
    let n = sealed.len() - 16;
    let mut tag = [0u8; 16]; tag.copy_from_slice(&sealed[n..]);
    chacha20poly1305_decrypt(key, &packet_nonce(iv, pn), &sealed[..n], &tag, header)
}

/// **THE CORPUS-DERIVED FASTER FORM.** Seal a batch of independent packets in parallel — the Web
/// `pmapAt` over sovereign nodes, licensed by `Federation`'s order-free merge (packets share no state).
/// Bit-identical to sealing them sequentially; faster by the parallel schedule the independence proves.
pub fn quic_seal_batch(key: &[u8; 32], iv: &[u8; 12], packets: &[(u64, Vec<u8>, Vec<u8>)]) -> Vec<Vec<u8>> {
    let cores = std::thread::available_parallelism().map(|x| x.get()).unwrap_or(1);
    if cores <= 1 || packets.len() < cores * 2 {
        return packets.iter().map(|(pn, h, p)| quic_seal(key, iv, *pn, h, p)).collect();
    }
    let chunk = packets.len().div_ceil(cores);
    let mut out: Vec<Vec<u8>> = Vec::with_capacity(packets.len());
    std::thread::scope(|s| {
        let handles: Vec<_> = packets
            .chunks(chunk)
            .map(|ch| s.spawn(move || ch.iter().map(|(pn, h, p)| quic_seal(key, iv, *pn, h, p)).collect::<Vec<_>>()))
            .collect();
        for h in handles { out.extend(h.join().unwrap()); }
    });
    out
}

/// AES header-protection mask (RFC 9001 §5.4.3): AES-ECB of the 16-byte sample, first 5 bytes.
pub fn quic_hp_mask_aes128(hp_key: &[u8; 16], sample: &[u8; 16]) -> [u8; 5] {
    let b = crate::aes_gcm::aes128_ecb_block(hp_key, sample);
    [b[0], b[1], b[2], b[3], b[4]]
}
pub fn quic_hp_mask_aes256(hp_key: &[u8; 32], sample: &[u8; 16]) -> [u8; 5] {
    let b = crate::aes_gcm::aes256_ecb_block(hp_key, sample);
    [b[0], b[1], b[2], b[3], b[4]]
}

/// HKDF-Expand-Label (RFC 8446 §7.1) — TLS 1.3 / QUIC labeled expand, over our HMAC-SHA256 fold.
pub fn hkdf_expand_label(secret: &[u8], label: &str, context: &[u8], len: usize) -> Vec<u8> {
    let full = format!("tls13 {label}");
    let mut info = Vec::new();
    info.extend_from_slice(&(len as u16).to_be_bytes());
    info.push(full.len() as u8);
    info.extend_from_slice(full.as_bytes());
    info.push(context.len() as u8);
    info.extend_from_slice(context);
    let (mut out, mut t, mut i) = (Vec::new(), Vec::<u8>::new(), 1u8);
    while out.len() < len {
        let mut m = t.clone(); m.extend_from_slice(&info); m.push(i);
        t = crate::hmac_sha256(secret, &m).to_vec();
        out.extend_from_slice(&t); i += 1;
    }
    out.truncate(len); out
}

/// QUIC v1 initial secret (RFC 9001 §5.2): HKDF-Extract(initial_salt, dcid) = HMAC(salt, dcid).
pub fn quic_initial_secret(dcid: &[u8]) -> [u8; 32] {
    const SALT: [u8; 20] = [0x38, 0x76, 0x2c, 0xf7, 0xf5, 0x59, 0x34, 0xb3, 0x4d, 0x17,
                            0x9a, 0xe6, 0xa4, 0xc8, 0x0c, 0xad, 0xcc, 0xbb, 0x7f, 0x0a];
    crate::hmac_sha256(&SALT, dcid)
}
