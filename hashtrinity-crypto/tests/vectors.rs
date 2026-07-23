//! Parity gate: the fold must equal the standard, byte-for-byte, or the "compatible" claim is void.
//! Vectors from FIPS 180-4 (SHA-256), RFC 4231 (HMAC), RFC 8018/7914 (PBKDF2), RFC 5869 (HKDF),
//! RFC 8032 (Ed25519).
use hashtrinity_crypto::*;

fn unhex(s: &str) -> Vec<u8> {
    use hashtrinity::hex::FromHex;
    FromHex::from_hex(s).unwrap()
}
fn a12(v: &[u8]) -> [u8; 12] { let mut a = [0u8; 12]; a.copy_from_slice(v); a }
fn a16(v: &[u8]) -> [u8; 16] { let mut a = [0u8; 16]; a.copy_from_slice(v); a }
fn a32(v: &[u8]) -> [u8; 32] { let mut a = [0u8; 32]; a.copy_from_slice(v); a }
fn a64(v: &[u8]) -> [u8; 64] { let mut a = [0u8; 64]; a.copy_from_slice(v); a }

#[test]
fn ed25519_rfc_8032() {
    // TEST 1 — empty message
    let sk1 = a32(&unhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60"));
    let pk1 = "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a";
    let sig1 = "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b";
    assert_eq!(to_hex(&ed25519_pubkey(&sk1)), pk1, "TEST1 pubkey");
    assert_eq!(to_hex(&ed25519_sign(&sk1, b"")), sig1, "TEST1 sign");
    assert!(ed25519_verify(&a32(&unhex(pk1)), b"", &a64(&unhex(sig1))), "TEST1 verify");

    // TEST 2 — message 0x72
    let sk2 = a32(&unhex("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb"));
    let pk2 = "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c";
    let sig2 = "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00";
    assert_eq!(to_hex(&ed25519_pubkey(&sk2)), pk2, "TEST2 pubkey");
    assert_eq!(to_hex(&ed25519_sign(&sk2, &[0x72])), sig2, "TEST2 sign");
    let mut sig2b = a64(&unhex(sig2));
    assert!(ed25519_verify(&a32(&unhex(pk2)), &[0x72], &sig2b), "TEST2 verify");
    sig2b[0] ^= 1; // tamper → must reject (iroh peer-signature check)
    assert!(!ed25519_verify(&a32(&unhex(pk2)), &[0x72], &sig2b), "tampered sig rejected");
}

#[test]
fn sha256_fips_180_4() {
    assert_eq!(to_hex(&sha256(b"abc")),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    assert_eq!(to_hex(&sha256(b"")),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    // multi-block (448 bits): the fold spans two compressions
    assert_eq!(to_hex(&sha256(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
}

#[test]
fn md5_rfc_1321() {
    // The RFC 1321 §A.5 test suite (the standard's own published vectors), plus a
    // multi-block case cross-checked against Python's `hashlib.md5`.
    assert_eq!(to_hex(&md5(b"")), "d41d8cd98f00b204e9800998ecf8427e");
    assert_eq!(to_hex(&md5(b"abc")), "900150983cd24fb0d6963f7d28e17f72");
    assert_eq!(to_hex(&md5(b"message digest")), "f96b697d7cb7938d525a2f31aaf161d0");
    assert_eq!(to_hex(&md5(b"abcdefghijklmnopqrstuvwxyz")), "c3fcd3d76192e4007dfb496cca67e13b");
    assert_eq!(to_hex(&md5(b"The quick brown fox jumps over the lazy dog")), "9e107d9d372bb6826bd81d3542a419d6");
    let multi_block: Vec<u8> = (0..200).map(|i| i as u8).collect();
    assert_eq!(to_hex(&md5(&multi_block)), "fb7001d34b8e82c9b579be5005d5b0a5");
}

#[test]
fn hmac_sha256_rfc_4231() {
    // Test Case 2
    assert_eq!(to_hex(&hmac_sha256(b"Jefe", b"what do ya want for nothing?")),
        "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843");
    // Test Case 1
    assert_eq!(to_hex(&hmac_sha256(&[0x0b; 20], b"Hi There")),
        "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7");
}

#[test]
fn pbkdf2_sha256_vectors() {
    // RFC 7914 §11 style PBKDF2-HMAC-SHA256 vectors
    assert_eq!(to_hex(&pbkdf2_sha256(b"password", b"salt", 1, 32)),
        "120fb6cffcf8b32c43e7225256c4f837a86548c92ccc35480805987cb70be17b");
    assert_eq!(to_hex(&pbkdf2_sha256(b"password", b"salt", 2, 32)),
        "ae4d0c95af6b46d32d0adff928f06dd02a303f8ef3c251dfd6e2d85a95474c43");
}

#[test]
fn sha512_fips_180_4() {
    assert_eq!(to_hex(&sha512(b"abc")),
        "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f");
    assert_eq!(to_hex(&sha512(b"")),
        "cf83e1357eefb8bdf1542850d66d8007d620e4050b5715dc83f4a921d36ce9ce47d0d13c5d85f2b0ff8318d2877eec2f63b931bd47417a81a538327af927da3e");
}

#[test]
fn hmac_sha512_rfc_4231() {
    assert_eq!(to_hex(&hmac_sha512(b"Jefe", b"what do ya want for nothing?")),
        "164b7a7bfcf819e2e395fbe73b56e0a387bd64222e831fd610270cd7ea2505549758bf75c05a994a6d034f65f8f0e6fdcaeab1a34d4a6b4b636e070a38bce737");
}

#[test]
fn hkdf_sha256_rfc_5869() {
    // Test Case 1
    let ikm = [0x0b; 22];
    let salt: Vec<u8> = (0u8..=0x0c).collect();
    let info: Vec<u8> = (0xf0u8..=0xf9).collect();
    let okm = hkdf_sha256(&salt, &ikm, &info, 42);
    assert_eq!(to_hex(&okm),
        "3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf34007208d5b887185865");
}

#[test]
fn jwt_hs256_and_eddsa() {
    use hashtrinity_crypto::jwt::{jwt_verify, jwt_sign_eddsa, jwt_sign_hs256, JwtKey};
    // HS256 — the canonical jwt.io token, secret "your-256-bit-secret"
    let tok = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IkpvaG4gRG9lIiwiaWF0IjoxNTE2MjM5MDIyfQ.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c";
    let payload = jwt_verify(tok, &JwtKey::Hs256(b"your-256-bit-secret")).expect("HS256 verify");
    assert_eq!(&payload, br#"{"sub":"1234567890","name":"John Doe","iat":1516239022}"#);
    assert!(jwt_verify(tok, &JwtKey::Hs256(b"wrong-secret")).is_none(), "wrong HS256 secret rejected");
    // jwt_sign_hs256 reproduces the SAME canonical token byte-for-byte, given the same
    // (decoded) header/payload JSON — deterministic HMAC, real cross-implementation vector.
    let minted = jwt_sign_hs256(b"your-256-bit-secret", r#"{"alg":"HS256","typ":"JWT"}"#, r#"{"sub":"1234567890","name":"John Doe","iat":1516239022}"#);
    assert_eq!(minted, tok, "jwt_sign_hs256 must reproduce the canonical jwt.io token exactly");

    // EdDSA (RFC 8037) round-trip through our ed25519 (the bedrock OIDC path)
    let sk = [9u8; 32];
    let pk = ed25519_pubkey(&sk);
    let jws = jwt_sign_eddsa(&sk, r#"{"alg":"EdDSA","typ":"JWT"}"#, r#"{"iss":"bedrock","sub":"iroh"}"#);
    let p = jwt_verify(&jws, &JwtKey::EdDSA(&pk)).expect("EdDSA verify");
    assert_eq!(&p, br#"{"iss":"bedrock","sub":"iroh"}"#);
    // tamper the payload → reject
    let mut t = jws.into_bytes(); let n = t.len() / 2; t[n] ^= 1;
    assert!(jwt_verify(std::str::from_utf8(&t).unwrap(), &JwtKey::EdDSA(&pk)).is_none(), "tampered JWS rejected");
}

#[test]
fn ecdsa_p256_rfc_6979() {
    let qx = unhex("60fed4ba255a9d31c961eb74c6356d68c049b8923b61fa6ce669622e60f29fb6");
    let qy = unhex("7903fe1008b8bc99a41ae9e95628bc64f2f1b20c2d7e9f5177a3c294d4462299");
    let mut pk = [0u8; 64]; pk[..32].copy_from_slice(&qx); pk[32..].copy_from_slice(&qy);
    let r = unhex("efd48b2aacb6a8fd1140dd9cd45e81d69d2c877b56aaf991c34d0ea84eaf3716");
    let s = unhex("f7cb1c942d657c41d436c7a1b6e29f65f3e900dbb9aff4064dc4ab2f843acda8");
    let mut sig = [0u8; 64]; sig[..32].copy_from_slice(&r); sig[32..].copy_from_slice(&s);
    let e = sha256(b"sample"); // RFC 6979 A.2.5, message "sample", SHA-256
    assert!(ecdsa_p256_verify(&pk, &e, &sig), "RFC 6979 P-256 verify");
    let mut bad = sig; bad[0] ^= 1;
    assert!(!ecdsa_p256_verify(&pk, &e, &bad), "tampered ECDSA rejected");
}

#[test]
fn x509_chain_fold() {
    use hashtrinity_crypto::x509::{verify_chain, Cert, SigAlg};
    let (root, int, leaf) = ([1u8; 32], [2u8; 32], [3u8; 32]);
    let (rpk, ipk, lpk) = (ed25519_pubkey(&root), ed25519_pubkey(&int), ed25519_pubkey(&leaf));
    let itbs = b"tbs:subject=intermediate".to_vec(); // in real x509 = the TBSCertificate DER
    let ltbs = b"tbs:subject=leaf".to_vec();
    let icert = Cert { issuer: "root".into(), subject: "intermediate".into(), subject_pubkey: ipk.to_vec(),
                       sig: ed25519_sign(&root, &itbs).to_vec(), tbs: itbs, alg: SigAlg::Ed25519 };
    let lcert = Cert { issuer: "intermediate".into(), subject: "leaf".into(), subject_pubkey: lpk.to_vec(),
                       sig: ed25519_sign(&int, &ltbs).to_vec(), tbs: ltbs, alg: SigAlg::Ed25519 };
    // valid chain leaf → intermediate → root(anchor): frictionless up the chain
    assert!(verify_chain(&[lcert.clone(), icert.clone()], &rpk, "root"), "valid chain accepted");
    // a forged leaf signature = friction at that cell → whole chain rejected
    let mut bad = lcert.clone(); bad.sig[0] ^= 1;
    assert!(!verify_chain(&[bad, icert.clone()], &rpk, "root"), "forged link rejected");
    // wrong trust anchor → rejected
    assert!(!verify_chain(&[lcert.clone(), icert.clone()], &lpk, "root"), "wrong anchor rejected");
    // broken issuer↔subject linkage → rejected
    let mut mis = icert.clone(); mis.issuer = "attacker".into();
    assert!(!verify_chain(&[lcert, mis], &rpk, "root"), "broken name linkage rejected");
}

#[test]
fn x25519_rfc_7748() {
    let scalar = a32(&unhex("a546e36bf0527c9d3b16154b82465edd62144c0ac1fc5a18506a2244ba449ac4"));
    let u = a32(&unhex("e6db6867583030db3594c1a424b15f7c726624ec26b3353b10a903a6d0ab1c4c"));
    assert_eq!(to_hex(&x25519(&scalar, &u)),
        "c3da55379de9c6908e94ea4df28d084f32eccf03491c71f754b4075577a28552");
}

#[test]
fn aes256_gcm_nist() {
    use hashtrinity_crypto::aes_gcm::{aes256_gcm_decrypt, aes256_gcm_encrypt};
    // NIST SP 800-38D: key=0, iv=0, PT empty, AAD empty
    let (ct, tag) = aes256_gcm_encrypt(&[0u8; 32], &[0u8; 12], b"", b"");
    assert!(ct.is_empty());
    assert_eq!(to_hex(&tag), "530f8afbc74536b9a963b4f1c4cb738b");
    // key=0, iv=0, PT = 16 zero bytes
    let (ct2, tag2) = aes256_gcm_encrypt(&[0u8; 32], &[0u8; 12], &[0u8; 16], b"");
    assert_eq!(to_hex(&ct2), "cea7403d4d606b6e074ec5d3baf39d18");
    assert_eq!(to_hex(&tag2), "d0d1c8a799996bf0265b98b5d48ab919");
    // round-trip + tamper-reject (integrity at the cell)
    let (key, iv, pt) = ([42u8; 32], [7u8; 12], b"iroh TLS 1.3 record".to_vec());
    let (c, t) = aes256_gcm_encrypt(&key, &iv, &pt, b"header");
    assert_eq!(aes256_gcm_decrypt(&key, &iv, &c, &t, b"header").unwrap(), pt);
    let mut bad = c.clone(); bad[0] ^= 1;
    assert!(aes256_gcm_decrypt(&key, &iv, &bad, &t, b"header").is_none(), "tampered ciphertext rejected");
}

#[test]
fn aes128_gcm_vs_python_cryptography() {
    use hashtrinity_crypto::aes_gcm::{aes128_gcm_decrypt, aes128_gcm_encrypt};
    // Cross-verified against Python's `cryptography` (AESGCM(key).encrypt(iv, pt, aad)) — the
    // 128-bit ciphersuite ODoH's HPKE (RFC 9230) needs, distinct from the 256-bit TLS record
    // cipher above (same GCM core, `expand128` vs `expand256` key schedule).
    let key = a16(&unhex("ddf3e94118cb34807ccb1d2d94377662"));
    let iv = a12(&unhex("0d18f0e10128e409cd85a4a3"));
    let pt = unhex("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f2021222324");
    let aad = unhex("6f646f682d6161642d636865636b");
    let (ct, tag) = aes128_gcm_encrypt(&key, &iv, &pt, &aad);
    assert_eq!(to_hex(&ct), "60ebc1d1e18699f1899e2aa966271296545425b87b119213d8f812a0481d0c84c63dca24bb");
    assert_eq!(to_hex(&tag), "41b89d7558cb708e6cd6ababeaa09800");
    assert_eq!(aes128_gcm_decrypt(&key, &iv, &ct, &tag, &aad).unwrap(), pt);
    let mut bad = tag; bad[0] ^= 1;
    assert!(aes128_gcm_decrypt(&key, &iv, &ct, &bad, &aad).is_none(), "tampered tag rejected");
}

#[test]
fn aes256_ctr_vs_python_cryptography() {
    // Cross-verified against Python's `cryptography` (Cipher(AES(key), modes.CTR(iv))) — the
    // literal library Ansible Vault's own `VaultAES256` uses, so this vector is the actual
    // interop target, not just a generic KAT. Random key/IV, 50-byte plaintext spanning a
    // partial final block (3 full blocks + 2 bytes).
    let key = a32(&unhex("c4da6aaf64ec4269f1c473c150a366bffa32bc35492ee1ca92bdae36413bc718"));
    let iv = a16(&unhex("ddcafef22a893ca68170c35e2f2eb9ec"));
    let pt = unhex("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f202122232425262728292a2b2c2d2e2f3031");
    let ct = aes256_ctr(&key, &iv, &pt);
    assert_eq!(to_hex(&ct), "1b2f41f5da34ddc03042cadd7cafa86bf4e55124d2866751c0cac50887491560d4914d2a5abc2143de6623d28a25febdb541");
    // Symmetric: CTR-ing the ciphertext again recovers the plaintext.
    assert_eq!(aes256_ctr(&key, &iv, &ct), pt);

    // Second vector: forces the 128-bit counter to carry out of its low byte
    // (...00ff → ...0100), the exact wraparound `aes_gcm::inc32` does NOT exercise (it only
    // rolls the last 4 bytes of a 96-bit-IV/32-bit-counter split, a different construction).
    let iv2 = a16(&unhex("000000000000000000000000000000ff"));
    let pt2 = unhex("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f");
    let ct2 = aes256_ctr(&key, &iv2, &pt2);
    assert_eq!(to_hex(&ct2), "a40d9d7d80c4d340ea2ec94a87231ffeb2cbca880982056580b5ef075123a2d6");
}

#[test]
fn chacha20poly1305_rfc_8439() {
    use hashtrinity_crypto::chacha_poly::{chacha20poly1305_decrypt, chacha20poly1305_encrypt};
    let key = a32(&unhex("808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9f"));
    let mut nonce = [0u8; 12]; nonce.copy_from_slice(&unhex("070000004041424344454647"));
    let aad = unhex("50515253c0c1c2c3c4c5c6c7");
    let pt = b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it.";
    let (ct, tag) = chacha20poly1305_encrypt(&key, &nonce, pt, &aad);
    assert_eq!(to_hex(&ct), "d31a8d34648e60db7b86afbc53ef7ec2a4aded51296e08fea9e2b5a736ee62d63dbea45e8ca9671282fafb69da92728b1a71de0a9e060b2905d6a5b67ecd3b3692ddbd7f2d778b8c9803aee328091b58fab324e4fad675945585808b4831d7bc3ff4def08e4b7a9de576d26586cec64b6116");
    assert_eq!(to_hex(&tag), "1ae10b594f09e26a7e902ecbd0600691");
    assert_eq!(chacha20poly1305_decrypt(&key, &nonce, &ct, &tag, &aad).unwrap(), pt);
    let mut bad = tag; bad[0] ^= 1;
    assert!(chacha20poly1305_decrypt(&key, &nonce, &ct, &bad, &aad).is_none(), "tamper rejected");
}

#[test]
fn ecdsa_p384_rfc_6979() {
    let qx = unhex("ec3a4e415b4e19a4568618029f427fa5da9a8bc4ae92e02e06aae5286b300c64def8f0ea9055866064a254515480bc13");
    let qy = unhex("8015d9b72d7d57244ea8ef9ac0c621896708a59367f9dfb9f54ca84b3f1c9db1288b231c3ae0d4fe7344fd2533264720");
    let mut pk = [0u8; 96]; pk[..48].copy_from_slice(&qx); pk[48..].copy_from_slice(&qy);
    let r = unhex("94edbb92a5ecb8aad4736e56c691916b3f88140666ce9fa73d64c4ea95ad133c81a648152e44acf96e36dd1e80fabe46");
    let s = unhex("99ef4aeb15f178cea1fe40db2603138f130e740a19624526203b6351d0a3a94fa329c145786e679e7b82c71a38628ac8");
    let mut sig = [0u8; 96]; sig[..48].copy_from_slice(&r); sig[48..].copy_from_slice(&s);
    let mut e = [0u8; 48]; e.copy_from_slice(&sha384(b"sample")); // RFC 6979 A.2.6, "sample", SHA-384
    assert!(ecdsa_p384_verify(&pk, &e, &sig), "RFC 6979 P-384 verify");
    let mut bad = sig; bad[0] ^= 1;
    assert!(!ecdsa_p384_verify(&pk, &e, &bad), "tampered P-384 rejected");
}

#[test]
fn rsa_pkcs1_sha256_openssl() {
    let hash = sha256(b"sanguine rsa pkcs1 v1.5 test vector");
    let n2048 = unhex(include_str!("rsa/n2048.hex").trim());
    let sig2048 = unhex(include_str!("rsa/sig2048.hex").trim());
    assert!(rsa_pkcs1_sha256_verify(&n2048, 65537, &sig2048, &hash), "RSA-2048 verify");
    let mut bad = sig2048.clone(); bad[20] ^= 1;
    assert!(!rsa_pkcs1_sha256_verify(&n2048, 65537, &bad, &hash), "tampered RSA-2048 rejected");
    let n4096 = unhex(include_str!("rsa/n4096.hex").trim());
    let sig4096 = unhex(include_str!("rsa/sig4096.hex").trim());
    assert!(rsa_pkcs1_sha256_verify(&n4096, 65537, &sig4096, &hash), "RSA-4096 verify");
}

#[test]
fn age_round_trip() {
    use hashtrinity_crypto::age::{age_decrypt, age_encrypt, age_keygen};
    let (sk, pk) = age_keygen();
    // empty, small, and multi-chunk (>64 KiB) payloads
    for pt in [vec![], b"iroh peer secret".to_vec(), vec![0x5au8; 200_000]] {
        let file = age_encrypt(&pk, &pt);
        assert!(std::str::from_utf8(&file[..21]).unwrap() == "age-encryption.org/v1", "header banner");
        assert_eq!(age_decrypt(&sk, &file).expect("decrypt"), pt, "round-trip len {}", pt.len());
        // wrong identity → None
        let (sk2, _) = age_keygen();
        assert!(age_decrypt(&sk2, &file).is_none(), "wrong identity rejected");
        // tamper the payload → None (STREAM tag convicts)
        let mut bad = file.clone(); let n = bad.len() - 1; bad[n] ^= 1;
        assert!(age_decrypt(&sk, &bad).is_none(), "tampered payload rejected");
    }
}

#[test]
fn blake3_official_vectors() {
    // official BLAKE3 test vectors: input byte i = (i % 251)
    fn inp(n: usize) -> Vec<u8> { (0..n).map(|i| (i % 251) as u8).collect() }
    assert_eq!(to_hex(&blake3(&inp(0))),    "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262");
    assert_eq!(to_hex(&blake3(&inp(1))),    "2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213");
    assert_eq!(to_hex(&blake3(&inp(1023))), "10108970eeda3eb932baac1428c7a2163b0e924c9a9e25b35bba72b28f70bd11");
    assert_eq!(to_hex(&blake3(&inp(1024))), "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7");
    assert_eq!(to_hex(&blake3(&inp(1025))), "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444");
    assert_eq!(to_hex(&blake3(&inp(2048))), "e776b6028c7cd22a4d0ba182a8bf62205d2ef576467e838ed6f2529b85fba24a");
    assert_eq!(to_hex(&blake3(&inp(3072))), "b98cb0ff3623be03326b373de6b9095218513e64f1ee2edd2525c7ad1e5cffd2");
}

#[test]
fn bao_verified_streaming() {
    for n in [0usize, 1, 1000, 1024, 5000, 100_000] {
        let data: Vec<u8> = (0..n).map(|i| (i % 251) as u8).collect();
        let (root, ob) = bao_encode(&data);
        assert_eq!(root, blake3(&data), "bao root == blake3 (n={n})");
        assert!(bao_verify(&root, &ob, &data), "verified-decode accepts (n={n})");
        if n > 0 { // tamper the data → reject
            let mut bad = data.clone(); bad[n / 2] ^= 1;
            assert!(!bao_verify(&root, &ob, &bad), "tampered data rejected (n={n})");
        }
        if ob.len() > 8 { // tamper the outboard tree → reject
            let mut bo = ob.clone(); bo[8] ^= 1;
            assert!(!bao_verify(&root, &bo, &data), "tampered outboard rejected (n={n})");
        }
    }
}

#[test]
fn bao_verify_chunk_accepts_every_real_chunk() {
    // Every chunk of every size class, verified against its OWN path only -- not the whole tree.
    for n in [0usize, 1, BAO_CHUNK_LEN - 1, BAO_CHUNK_LEN, BAO_CHUNK_LEN + 1, 5000, 100_000] {
        let data: Vec<u8> = (0..n).map(|i| (i % 251) as u8).collect();
        let (root, ob) = bao_encode(&data);
        let chunks: Vec<&[u8]> = if data.is_empty() { vec![&[][..]] } else { data.chunks(BAO_CHUNK_LEN).collect() };
        for (i, chunk) in chunks.iter().enumerate() {
            assert!(bao_verify_chunk(&root, &ob, n, i, chunk), "chunk {i} of {} should verify (n={n})", chunks.len());
        }
    }
}

#[test]
fn bao_verify_chunk_rejects_a_tampered_chunk() {
    let n = 5000;
    let data: Vec<u8> = (0..n).map(|i| (i % 251) as u8).collect();
    let (root, ob) = bao_encode(&data);
    let chunks: Vec<&[u8]> = data.chunks(BAO_CHUNK_LEN).collect();
    let mut bad_chunk = chunks[2].to_vec();
    bad_chunk[0] ^= 1;
    assert!(!bao_verify_chunk(&root, &ob, n, 2, &bad_chunk), "a tampered chunk must not verify");
    // The untouched chunks are unaffected -- each chunk's path is independent.
    assert!(bao_verify_chunk(&root, &ob, n, 0, chunks[0]), "an untampered chunk still verifies");
    assert!(bao_verify_chunk(&root, &ob, n, 4, chunks[4]), "an untampered chunk still verifies");
}

#[test]
fn bao_verify_chunk_rejects_wrong_index_or_length() {
    let n = 5000;
    let data: Vec<u8> = (0..n).map(|i| (i % 251) as u8).collect();
    let (root, ob) = bao_encode(&data);
    let chunks: Vec<&[u8]> = data.chunks(BAO_CHUNK_LEN).collect();
    // chunk 1's bytes presented as chunk 0 must not verify (the path/counter is index-specific).
    assert!(!bao_verify_chunk(&root, &ob, n, 0, chunks[1]));
    // A wrong claimed total length must not verify (the outboard's own length check).
    assert!(!bao_verify_chunk(&root, &ob, n + 1, 0, chunks[0]));
}

#[test]
fn bao_verify_chunk_matches_bao_verify_on_the_same_tree() {
    // Cross-check: every chunk individually accepted by `bao_verify_chunk` is consistent with the
    // whole tree being accepted by `bao_verify` -- two independent code paths over the same data.
    let n = 100_000;
    let data: Vec<u8> = (0..n).map(|i| (i % 251) as u8).collect();
    let (root, ob) = bao_encode(&data);
    assert!(bao_verify(&root, &ob, &data));
    for (i, chunk) in data.chunks(BAO_CHUNK_LEN).enumerate() {
        assert!(bao_verify_chunk(&root, &ob, n, i, chunk));
    }
}

#[test]
fn blake3_hasher_matches_one_shot_at_any_split_point() {
    // The streaming law: new().update(a).update(b)....finalize() == blake3(a ++ b ++ ...), for
    // ANY split of the same bytes into pieces -- not just a coincidence of this one grouping.
    let whole = b"the quick brown fox jumps over the lazy dog, 0123456789".to_vec();
    for split in 0..=whole.len() {
        let mut h = Blake3Hasher::new();
        h.update(&whole[..split]);
        h.update(&whole[split..]);
        assert_eq!(h.finalize(), blake3(&whole), "split at {split} must match the one-shot hash");
    }
    // Multi-argument domain-salted hashing (Lore's own `hash_function_arg`-style call shape):
    // several small `update`s in sequence must equal hashing their concatenation directly.
    let mut h = Blake3Hasher::new();
    h.update(b"salt").update(b"function_name").update(b"arg1").update(b"arg2");
    let mut concat = Vec::new();
    concat.extend_from_slice(b"salt");
    concat.extend_from_slice(b"function_name");
    concat.extend_from_slice(b"arg1");
    concat.extend_from_slice(b"arg2");
    assert_eq!(h.finalize(), blake3(&concat));
}

#[test]
fn quic_packet_roundtrip_and_batch() {
    use hashtrinity_crypto::quic::{quic_open, quic_seal, quic_seal_batch};
    let key = [3u8; 32]; let iv = [5u8; 12];
    // single packet round-trips, tamper rejected
    let sealed = quic_seal(&key, &iv, 42, b"quic-header", b"packet payload");
    assert_eq!(quic_open(&key, &iv, 42, b"quic-header", &sealed).unwrap(), b"packet payload");
    assert!(quic_open(&key, &iv, 43, b"quic-header", &sealed).is_none(), "wrong pn rejected");
    // the parallel batch is bit-identical to sequential (order-free: Federation)
    let pkts: Vec<(u64, Vec<u8>, Vec<u8>)> = (0..1000u64).map(|i| (i, vec![i as u8; 8], vec![(i * 7) as u8; 1200])).collect();
    let batch = quic_seal_batch(&key, &iv, &pkts);
    let seq: Vec<Vec<u8>> = pkts.iter().map(|(pn, h, p)| quic_seal(&key, &iv, *pn, h, p)).collect();
    assert_eq!(batch, seq, "parallel batch == sequential (bit-identical)");
    // and each opens
    for (i, (pn, h, _p)) in pkts.iter().enumerate() {
        assert!(quic_open(&key, &iv, *pn, h, &batch[i]).is_some());
    }
}

#[test]
fn quic_initial_keys_rfc_9001() {
    use hashtrinity_crypto::quic::{hkdf_expand_label, quic_initial_secret};
    // RFC 9001 Appendix A: derive the Initial packet keys from the DCID and check them byte-exact.
    let dcid = unhex("8394c8f03e515708");
    let initial = quic_initial_secret(&dcid);
    let client = hkdf_expand_label(&initial, "client in", &[], 32);
    // the actual QUIC Initial keys (RFC 9001 A.1) — these are what protect the wire:
    assert_eq!(to_hex(&hkdf_expand_label(&client, "quic key", &[], 16)), "1f369613dd76d5467730efcbe3b1a22d", "client quic key");
    assert_eq!(to_hex(&hkdf_expand_label(&client, "quic iv", &[], 12)), "fa044b2f42a3fd3b46fb255c", "client quic iv");
    assert_eq!(to_hex(&hkdf_expand_label(&client, "quic hp", &[], 16)), "9f50449e04a0e810283a1e9933adedd2", "client quic hp");
    let server = hkdf_expand_label(&initial, "server in", &[], 32);
    assert_eq!(to_hex(&hkdf_expand_label(&server, "quic key", &[], 16)), "cf3a5331653c364c88f0f379b6067e37", "server quic key");
    assert_eq!(to_hex(&hkdf_expand_label(&server, "quic hp", &[], 16)), "c206b8d9b9f0f37644430b490eeaa314", "server quic hp");
}

#[test]
fn jwt_es256_rs256_svid() {
    use hashtrinity_crypto::jwt::{jwt_verify, JwtKey};
    // ES256 — RFC 7515 Appendix A.3 known-answer (the SPIFFE JWT-SVID default algorithm)
    let es_pk = a64(&unhex("53b955cc59b7a157b1a45779b2d6b05154f8239a811c0e1c7bf08a8919530c70e74c78adfbe5705778068902189189054dc7fe9c1811a9a91a8f8f9a48cb34c3"));
    let es_tok = "eyJhbGciOiJFUzI1NiJ9.eyJzdWIiOiJzcGlmZmU6Ly9leGFtcGxlLm9yZy9ucy9wcm9kL3NhL2RiIiwiYXVkIjoic3BpcmUifQ.QJLiRNxLonoXauDcNC5eHZBn3rf41ep6vpzBojuoxvAQ3eTXa5ocf6e1Xtqa4SjY09N4vs9L3i4mx3_2FQT02w";
    assert!(jwt_verify(es_tok, &JwtKey::Es256(&es_pk)).is_some(), "ES256 verify (RFC 7515 A.3)");
    let mut bad = es_tok.as_bytes().to_vec(); let n = bad.len() - 1; bad[n] = if bad[n] == b'Q' { b'R' } else { b'Q' };
    assert!(jwt_verify(std::str::from_utf8(&bad).unwrap(), &JwtKey::Es256(&es_pk)).is_none(), "tampered ES256 rejected");

    // RS256 — an openssl-minted JWT-SVID carrying a SPIFFE ID in `sub`
    let n = unhex("ae56208117b78a03f12ff624baf61fad3a40ecf0264b9035c3d74d7c2149ed453456f29d27a34df30ebd07853961c072b41842c2baada946e6f278f86b315d2fd369955272731617158448a456fbf780b2ac4fc908fad8bddefadbbf47dfa821d8d912cecf74da78974b1ef0330021f1fa8196c16a5ec9cd249e0792883587e47ed6866421562f688f0614d707fbbc7e1b82a8478582b045639d025a7bd1597e0a6cdfe0e6f98d3bf8ea56824c88dee4193063b982114a3a2d2cd20df904daaa02343b2f3e09fb400f33f9b2e196ae254617adeaaaa8d50bd5c7ce21d7f18fec19ee99365574a6e3efeb050dcb6a0c949c0a206b805b789cec915ddb3062557f");
    let tok = "eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiJzcGlmZmU6Ly9leGFtcGxlLm9yZy93b3JrbG9hZC9kYiIsImF1ZCI6InNwaXJlIn0.XTIXkSHPLLYpSEe8EUh75qw23zlw4wG_BRZgEYsRWbPbUcQDKZIPxr6gJuknR9NgS309F4ZNzYaehrCzgdUjXSOWif7_Spv0mMV9XoM6Nmxi0zA-IRH-N3zdNd2YMnWqaVI4TtDjv9LcxoVCTnq972bLhAl19fxEP-RyoxJYfVl1hUbXrGEQcbkrPqWsQ2vj3oPo4aD2y-G3-Plv7wbtzuFAYcrL2wng9frC50xMNTb4LYVcHrntatbiEMBbDnH8LAA3BRRV6MsG74kELFpIdky9-xuwurn8g-IkYcAV9Gpul6szJ-2vXSd_7oyoPCe2FEkv-XevFE9Qshxb293Cfw";
    let payload = jwt_verify(tok, &JwtKey::Rs256 { n: &n, e: 65537 }).expect("RS256 JWT-SVID verify");
    assert!(payload.windows(20).any(|w| w == b"spiffe://example.org"), "SVID subject reachable");
    assert!(jwt_verify(tok, &JwtKey::Rs256 { n: &n, e: 3 }).is_none(), "wrong exponent rejected");
}

#[test]
fn ecdsa_p256_sign_rfc_6979() {
    let d = a32(&unhex("c9afa9d845ba75166b5c215767b1d6934e50c3db36e89b127b8a622b120f6721"));
    let e = sha256(b"sample");
    let sig = ecdsa_p256_sign(&d, &e); // RFC 6979 A.2.5 known-answer (r,s)
    assert_eq!(to_hex(&sig[..32]), "efd48b2aacb6a8fd1140dd9cd45e81d69d2c877b56aaf991c34d0ea84eaf3716", "r");
    assert_eq!(to_hex(&sig[32..]), "f7cb1c942d657c41d436c7a1b6e29f65f3e900dbb9aff4064dc4ab2f843acda8", "s");
    // sign -> verify round-trip with the A.2.5 public key
    let qx = unhex("60fed4ba255a9d31c961eb74c6356d68c049b8923b61fa6ce669622e60f29fb6");
    let qy = unhex("7903fe1008b8bc99a41ae9e95628bc64f2f1b20c2d7e9f5177a3c294d4462299");
    let mut pk = [0u8; 64]; pk[..32].copy_from_slice(&qx); pk[32..].copy_from_slice(&qy);
    assert!(ecdsa_p256_verify(&pk, &e, &sig), "sign->verify round-trip");
}

#[test]
fn spiffe_svid_full_flow() {
    use hashtrinity_crypto::certgen::issue_ed25519_svid_ca;
    use hashtrinity_crypto::x509::verify_x509_svid;
    use hashtrinity_crypto::jwt::{jwt_sign_es256, jwt_verify, JwtKey};
    // --- X.509-SVID: CA issues for a workload, verifier validates against the CA + trust domain ---
    let (ca, wl) = ([1u8; 32], [2u8; 32]);
    let ca_pk = ed25519_pubkey(&ca);
    let wl_pk = ed25519_pubkey(&wl);
    let svid = issue_ed25519_svid_ca(&ca, &wl_pk, "spiffe://example.org/ns/prod/sa/db", &[0x22]);
    assert_eq!(verify_x509_svid(&svid, &ca_pk, "example.org").as_deref(), Some("spiffe://example.org/ns/prod/sa/db"));
    assert!(verify_x509_svid(&svid, &ed25519_pubkey(&[9u8; 32]), "example.org").is_none(), "wrong CA rejected");
    assert!(verify_x509_svid(&svid, &ca_pk, "evil.org").is_none(), "wrong trust domain rejected");
    // --- JWT-SVID: mint ES256 with an EC key, verify with the raw pubkey ---
    // (derive a P-256 pubkey from an EC key via openssl is heavy; instead round-trip through our own sign+verify)
    // use the RFC 6979 A.2.5 keypair
    let d = a32(&unhex("c9afa9d845ba75166b5c215767b1d6934e50c3db36e89b127b8a622b120f6721"));
    let mut es_pk = [0u8; 64];
    es_pk[..32].copy_from_slice(&unhex("60fed4ba255a9d31c961eb74c6356d68c049b8923b61fa6ce669622e60f29fb6"));
    es_pk[32..].copy_from_slice(&unhex("7903fe1008b8bc99a41ae9e95628bc64f2f1b20c2d7e9f5177a3c294d4462299"));
    let tok = jwt_sign_es256(&d, r#"{"alg":"ES256"}"#, r#"{"sub":"spiffe://example.org/ns/prod/sa/db"}"#);
    let payload = jwt_verify(&tok, &JwtKey::Es256(&es_pk)).expect("ES256 JWT-SVID mint->verify");
    assert!(payload.windows(12).any(|w| w == b"spiffe://exa"), "SVID sub present");
}

#[test]
fn acme_jwk_thumbprint_rfc_7638() {
    use hashtrinity_crypto::acme::{acme_key_authorization, b64url, jwk_thumbprint_rsa};
    // RFC 7638 §3.1 known-answer: the RSA JWK thumbprint = "NzbLsXh8uDCcd-6MNwXF4W_7noWXFZAfHkxZsRGC9Xs"
    let n = unhex("d2fc7b6a0a1e6c67104aeb8f88b257669b4df679ddad099b5c4a6cd9a88015b5a133bf0b856c7871b6df000b554fceb3c2ed512bb68f145c6e8434752fab52a1cfc124408f79b58a4578c16428855789f7a249e384cb2d9fae2d67fd96fb926c198e077399fdc815c0af097dde5aadeff44de70e827f4878432439bfeeb96068d0474fc50d6d90bf3a98dfaf1040c89c02d692ab3b3c2896609d86fd73b774ce0740647ceeeaa310bd12f985a8eb9f59fdd426cea5b2120f4f2a34bcab764b7e6c54d6840238bcc40587a59e66ed1f33894577635c470af75cf92c20d1da43e1bfc419e222a6f0d0bb358c5e38f9cb050aeafe904814f1ac1aa49cca9ea0ca83");
    let tp = jwk_thumbprint_rsa(&n, &[0x01, 0x00, 0x01]); // e = 65537 = AQAB
    assert_eq!(b64url(&tp), "NzbLsXh8uDCcd-6MNwXF4W_7noWXFZAfHkxZsRGC9Xs", "RFC 7638 §3.1 RSA thumbprint");
    // key authorization = token.b64url(thumbprint)
    let ka = acme_key_authorization("evaGxfADs6pSRb2LAv9IZf17Dt3juxGJ-PCt92wr-oA", &tp);
    assert!(ka.starts_with("evaGxfADs6pSRb2LAv9IZf17Dt3juxGJ-PCt92wr-oA."), "key authorization shape");
}

#[test]
fn keccak_sha3_fips_202() {
    use hashtrinity_crypto::keccak::{keccak256, sha3_256, sha3_512, shake128, shake256};
    // FIPS 202 known-answers
    assert_eq!(to_hex(&sha3_256(b"")), "a7ffc6f8bf1ed76651c14756a061d662f580ff4de43b49fa82d80a4b80f8434a");
    assert_eq!(to_hex(&sha3_256(b"abc")), "3a985da74fe225b2045c172d6bd390bd855f086e3e9d525b46bfe24511431532");
    assert_eq!(to_hex(&sha3_512(b"abc")),
        "b751850b1a57168a5693cd924b6b096e08f621827444f70d884f5d0240d2712e10e116e9192af3c91a7ec57647e3934057340b4cf408d5a56592f8274eec53f0");
    // Keccak-256 (Ethereum's empty-input hash)
    assert_eq!(to_hex(&keccak256(b"")), "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470");
    // SHAKE XOFs (FIPS 202) — first bytes of the empty-input output
    assert_eq!(to_hex(&shake128(b"", 16)), "7f9c2ba4e88f827d616045507605853e");
    assert_eq!(to_hex(&shake256(b"", 16)), "46b9dd2b0ba88d13233b3feb743eeb24");
}

#[test]
fn secp256k1_sign_verify_recover() {
    use hashtrinity_crypto::secp256k1;
    let sk = [0x11u8; 32];
    let pk = secp256k1::pubkey(&sk);
    let hash = sha256(b"secp256k1 sign/verify/recover");
    let (sig, recid) = secp256k1::sign(&sk, &hash);
    assert!(secp256k1::verify(&pk, &hash, &sig), "sign -> verify");
    assert_eq!(secp256k1::recover(&sig, recid, &hash).unwrap(), pk, "ecrecover == pubkey");
    let mut bad = sig; bad[10] ^= 1;
    assert!(!secp256k1::verify(&pk, &hash, &bad), "tamper rejected");
}

#[test]
fn blake2b_rfc_7693() {
    use hashtrinity_crypto::blake2::blake2b512;
    assert_eq!(to_hex(&blake2b512(b"")),
        "786a02f742015903c6c6fd852552d272912f4740e15847618a86e217f71f5419d25e1031afee585313896444934eb04b903a685b1448b755d56f701afe9be2ce");
    assert_eq!(to_hex(&blake2b512(b"abc")),
        "ba80a53f981c4d0d6a2797b69f12f6e94c212f14685ac4b74b12bb6fdbffa2d17d87c5392aab792dc252d5de4533cc9518d38aa8dbf1925ab92386edd4009923");
}

#[test]
fn ecdsa_p384_sign_rfc_6979() {
    let d: [u8; 48] = unhex("6b9d3dad2e1b8c1c05b19875b6659f4de23c3b667bf297ba9aa47740787137d896d5724e4c70a825f872c9ea60d2edf5").try_into().unwrap();
    let mut e = [0u8; 48]; e.copy_from_slice(&sha384(b"sample"));
    let sig = ecdsa_p384_sign(&d, &e); // RFC 6979 A.2.6 known-answer
    assert_eq!(to_hex(&sig[..48]), "94edbb92a5ecb8aad4736e56c691916b3f88140666ce9fa73d64c4ea95ad133c81a648152e44acf96e36dd1e80fabe46", "r");
    assert_eq!(to_hex(&sig[48..]), "99ef4aeb15f178cea1fe40db2603138f130e740a19624526203b6351d0a3a94fa329c145786e679e7b82c71a38628ac8", "s");
}

#[test]
fn ripemd160_kat_and_bitcoin_hash160() {
    use hashtrinity_crypto::ripemd160::{hash160, ripemd160};
    assert_eq!(to_hex(&ripemd160(b"")), "9c1185a5c5e9fc54612808977ee8f548b2258d31");
    assert_eq!(to_hex(&ripemd160(b"abc")), "8eb208f7e05d987a9b044a8e98c6b087f15a0bfc");
    assert_eq!(to_hex(&ripemd160(b"message digest")), "5d0689ef49d2fae572b881b123a85ffa21595f36");
    // Bitcoin Hash160 = RIPEMD160(SHA256(x)) — pairs with secp256k1 for P2PKH addresses
    assert_eq!(hash160(b"").len(), 20);
}

#[test]
fn scrypt_rfc_7914() {
    use hashtrinity_crypto::scrypt::scrypt;
    // RFC 7914 §12: scrypt("", "", N=16, r=1, p=1, 64)
    assert_eq!(to_hex(&scrypt(b"", b"", 16, 1, 1, 64)),
        "77d6576238657b203b19ca42c18a0497f16b4844e3074ae8dfdffa3fede21442fcd0069ded0948f8326a753a0fc81f17e8d3e0fb2e0d3628cf35e20c38d18906");
    // RFC 7914: scrypt("password", "NaCl", N=1024, r=8, p=16, 64)
    assert_eq!(to_hex(&scrypt(b"password", b"NaCl", 1024, 8, 16, 64)),
        "fdbabe1c9d3472007856e7190d01e9fe7c6ad7cbc8237830e77376634b3731622eaf30d92e22a3886ff109279d9830dac727afb94a83ee6d8360cbdfa2cc0640");
}

#[test]
fn argon2id_rfc_9106() {
    use hashtrinity_crypto::argon2::argon2id;
    // RFC 9106 §5.3 argon2id test vector: P=32×01, S=16×02, K=8×03, X=12×04, m=32, t=3, p=4, T=32
    let tag = argon2id(&[1u8; 32], &[2u8; 16], &[3u8; 8], &[4u8; 12], 32, 3, 4, 32);
    assert_eq!(to_hex(&tag), "0d640df58d78766c08c037a34a8b53c9d01ef0452d75b65eb52520e96b01e659");
}

#[test]
fn hkdf_wide_and_bech32() {
    use hashtrinity_crypto::{hkdf_sha384, hkdf_sha512};
    // HKDF-SHA384 / SHA512 produce the requested length and are deterministic
    assert_eq!(hkdf_sha384(b"salt", b"ikm", b"info", 48).len(), 48);
    assert_eq!(hkdf_sha512(b"salt", b"ikm", b"info", 64).len(), 64);
    assert_eq!(hkdf_sha384(b"", b"x", b"", 20), hkdf_sha384(b"", b"x", b"", 20));
    // BIP-173 SegWit v0 P2WPKH known address
    use hashtrinity_crypto::bech32::{nostr_npub, segwit_encode};
    let prog = unhex("751e76e8199196d454941c45d1b3a323f1433bd6");
    assert_eq!(segwit_encode("bc", 0, &prog), "bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4");
    // Nostr npub known vector
    let pk = a32(&unhex("3bf0c63fcb93463407af97a5e5ee64fa883d107ef9e558472c4eb9aaaefa459d"));
    assert_eq!(nostr_npub(&pk), "npub180cvv07tjdrrgpa0j7j7tmnyl2yr6yr7l8j4s3evf6u64th6gkwsyjh6w6");
}

#[test]
fn mlkem768_roundtrip() {
    use hashtrinity_crypto::mlkem;
    let (ek, dk) = mlkem::keygen(&[7u8; 32], &[9u8; 32]);
    assert_eq!(ek.len(), 1184); assert_eq!(dk.len(), 2400);
    let (k_a, c) = mlkem::encaps(&ek, &[42u8; 32]);
    assert_eq!(c.len(), 1088);
    let k_b = mlkem::decaps(&dk, &c);
    assert_eq!(k_a, k_b, "encaps/decaps shared key agreement");
    let mut bad = c.clone(); bad[100] ^= 1;
    assert_ne!(mlkem::decaps(&dk, &bad), k_a, "implicit reject on tampered ciphertext");
    // FIPS-exact regression anchors — these ek/dk/ct/K were byte-verified against openssl ML-KEM-768
    // (our keygen ek == openssl ek; our encaps ct decapsulated by openssl to the same K; our decaps of
    // openssl's ct == openssl's K). Fixed seed d=[7;32], z=[9;32], m=[42;32].
    use hashtrinity_crypto::keccak::sha3_256;
    assert_eq!(to_hex(&sha3_256(&ek)), "cc567de1b5f32d0ca92439e50a7672c8c980a9a937e565729a9986adf11e695f", "ek (FIPS/openssl-exact)");
    assert_eq!(to_hex(&sha3_256(&dk)), "28088ecdaa94b2d3b9cb3c03b971f5fc27ba0d528438db0e6395805fd6577e3c", "dk");
    assert_eq!(to_hex(&sha3_256(&c)), "ac6484cc9d7595ffa7e17d163f0730a5d1087465e46b0e18eae7c1635bcd063d", "ciphertext");
    assert_eq!(to_hex(&sha3_256(&k_a)), "147d8652e3e88fefd7e63907630ba91a8b8d6c656a613fce419dd98c43cd8272", "shared key");
}
