//! Prepared synthetic tests only: no tokenizer training or organism execution.
use super::*;
use std::collections::HashMap;
use std::hash::{BuildHasher, Hash, Hasher};

fn fixture() -> BPETokenizer {
    let vocab = vec!["q".to_string(), "x".to_string(), "qx".to_string()];
    let token_to_id = vocab.iter().enumerate().map(|(id, token)| (token.clone(), id)).collect();
    BPETokenizer { vocab, merges: vec![("q".to_string(), "x".to_string())],
        token_to_id, pad_id: 0, bos_id: 1, eos_id: 2, unk_id: 3 }
}

fn fingerprint(source: &BPETokenizer) -> C1Fingerprint {
    let mut out = C1RawHasher::new(100_000);
    append_tokenizer(source, &mut out).unwrap();
    out.finish()
}

#[test]
fn each_native_tokenizer_field_changes_the_fingerprint() {
    let mut source = fixture();
    for field in 1..=7 {
        let before = fingerprint(&source);
        match field {
            1 => source.vocab[0].push('z'),
            2 => source.merges[0].0.push('z'),
            3 => *source.token_to_id.get_mut("q").unwrap() += 1,
            4 => source.pad_id += 1,
            5 => source.bos_id += 1,
            6 => source.eos_id += 1,
            7 => source.unk_id += 1,
            _ => unreachable!(),
        }
        assert_ne!(before.digest, fingerprint(&source).digest, "field {field}");
    }
}

#[test]
fn source_map_order_capacity_and_hasher_probes_survive_read_only_checks() {
    fn probes(map: &HashMap<String, usize>) -> Vec<u64> {
        ["", "q", "qx", "Звёздочка"].iter().map(|text| {
            let mut hasher = map.hasher().build_hasher();
            text.hash(&mut hasher);
            hasher.finish()
        }).collect()
    }
    let source = fixture();
    let order: Vec<_> = source.token_to_id.iter().map(|(k, v)| (k.clone(), *v)).collect();
    let capacity = source.token_to_id.capacity();
    let before_probes = probes(&source.token_to_id);
    let before = fingerprint(&source);
    assert_eq!(source.encode("qx"), vec![2]);
    for _ in 0..3 { assert_eq!(fingerprint(&source), before); }
    assert_eq!(source.token_to_id.iter().map(|(k, v)| (k.clone(), *v)).collect::<Vec<_>>(), order);
    assert_eq!(source.token_to_id.capacity(), capacity);
    assert_eq!(probes(&source.token_to_id), before_probes);
    // Probes are a regression diagnostic, not serialization/proof of the
    // complete opaque hasher seed or backing table metadata.
}

#[test]
fn vector_order_and_string_capacity_are_not_normalized() {
    let mut source = fixture();
    let before = fingerprint(&source);
    source.vocab.swap(0, 1);
    assert_ne!(fingerprint(&source).digest, before.digest);
    let reordered = fingerprint(&source);
    let old_capacity = source.vocab[0].capacity();
    source.vocab[0].reserve(old_capacity + 32);
    assert!(source.vocab[0].capacity() > old_capacity);
    assert_ne!(fingerprint(&source).digest, reordered.digest);
}

#[test]
fn failed_write_and_lower_bound_preflight_do_not_consume_partial_bytes() {
    let mut out = C1RawHasher::new(3);
    out.bytes(&[1, 2]).unwrap();
    assert_eq!(out.bytes(&[3, 4]), Err(C1FingerprintFault::EncodedBytesLimit));
    assert_eq!(out.ensure_items(2, 1), Err(C1FingerprintFault::EncodedBytesLimit));
    out.tag(3).unwrap();
    let mut expected = C1RawHasher::new(3);
    expected.bytes(&[1, 2, 3]).unwrap();
    assert_eq!(out.finish(), expected.finish());
    let no_bytes = C1RawHasher::new(u64::MAX);
    assert_eq!(no_bytes.ensure_items(2, u64::MAX), Err(C1FingerprintFault::LengthOverflow));
}

#[test]
fn option_none_and_some_zero_remain_distinct() {
    let mut absent = C1RawHasher::new(16);
    absent.option_usize(None).unwrap();
    let mut zero = C1RawHasher::new(16);
    zero.option_usize(Some(0)).unwrap();
    let absent = absent.finish();
    let zero = zero.finish();
    assert_eq!(absent.encoded_bytes, 1);
    assert_eq!(zero.encoded_bytes, 9);
    assert_ne!(absent.digest, zero.digest);
}

#[test]
fn independent_python_primitive_vectors_cover_raw_float_bits() {
    // Actual Python run: c1_frozen_cortex_v1/runs/002_reference. These Rust
    // assertions are PREPARED ONLY; no claim of an executed Rust comparison.
    fn encode(words: [u32; 6]) -> C1Fingerprint {
        let mut out = C1RawHasher::new(89);
        out.bytes(b"Polaris/C1/raw-writer-test/v1\0").unwrap();
        out.tag(0xab).unwrap();
        out.usize(0).unwrap();
        out.usize(1024).unwrap();
        out.isize(-1024).unwrap();
        for bits in words { out.f32(f32::from_bits(bits)).unwrap(); }
        out.option_usize(None).unwrap();
        out.option_usize(Some(7)).unwrap();
        out.finish()
    }
    fn hex(digest: [u8; 32]) -> String {
        digest.iter().map(|byte| format!("{byte:02x}")).collect()
    }
    let words = [0, 0x80000000, 0x7fc00001, 0x7fc00002, 0x7f800000, 0xff800000];
    let baseline = encode(words);
    assert_eq!(baseline.encoded_bytes, 89);
    assert_eq!(hex(baseline.digest), "6c58e9fdb724a52e718015bf6526815a2c08555151cdda64bd9b195960353615");
    for (index, replacement, expected) in [
        (0, 0x80000000, "bbf60abccbda6851eb8fb9e50d3e46fb10c5572210b8bedf751d82735667e43b"),
        (1, 0x00000000, "16e9cb2333202f16afbeaeef50620c217317f2056a943e2028a7e151e9b3f62b"),
        (2, 0x7fc00002, "2be76ba58b5f254bcd536c10d8ec8dec35a5bac5877f6b05d16f7da11702dda5"),
        (3, 0x7fc00001, "bfde65c1b2dca1a8cd76851cf5018a3de4a8dd808adea9c691e878bbc98defce"),
    ] {
        let mut changed = words;
        changed[index] = replacement;
        let actual = encode(changed);
        assert_eq!(actual.encoded_bytes, 89);
        assert_eq!(hex(actual.digest), expected);
    }
}

#[test]
fn independent_python_utf8_vector_uses_explicit_synthetic_capacity() {
    // Encode the supplied metadata directly: this is NOT an assertion that a
    // Rust allocator grants exactly 27 bytes to a particular String.
    let payload = "Звёздочка".as_bytes();
    assert_eq!(payload.len(), 18);
    let mut out = C1RawHasher::new(34);
    out.usize(payload.len()).unwrap();
    out.usize(27).unwrap();
    out.bytes(payload).unwrap();
    let actual = out.finish();
    assert_eq!(actual.encoded_bytes, 34);
    let hex: String = actual.digest.iter().map(|byte| format!("{byte:02x}")).collect();
    assert_eq!(hex, "d6fce365bb172cc1d57910e966d93f12fd60719c9aebd3cec11b5ffa985f25e5");
}
