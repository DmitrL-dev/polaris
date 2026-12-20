use super::*;
use serde::{Deserialize, Serializer};
use serde::ser::{Error as _, SerializeSeq};
use std::cell::Cell;
use std::collections::BTreeMap;

fn prefix() -> [u8; PREFIX_LEN] {
    let mut value = [0xff; PREFIX_LEN];
    value[..8].copy_from_slice(b"POLARSv2");
    value[8..12].copy_from_slice(&1u32.to_le_bytes());
    value[12..16].copy_from_slice(&2u32.to_le_bytes());
    value
}

fn legacy<T: Serialize + ?Sized>(value: &T) -> Vec<u8> {
    // Reference is the accepted persistence_v2.rs:133-145 two-Vec layout.
    let mut payload = Vec::new();
    ciborium::into_writer(value, &mut payload).unwrap();
    let mut output = Vec::with_capacity(PREFIX_LEN + payload.len());
    output.extend_from_slice(&prefix()[..16]);
    output.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    output.extend_from_slice(&payload);
    output
}

#[derive(Debug, Serialize, Deserialize, PartialEq)]
struct Nested { label: String, flag: bool }

#[derive(Debug, Serialize, Deserialize, PartialEq)]
struct Fixture {
    some: Option<u8>,
    none: Option<u8>,
    empty: Vec<u8>,
    map: BTreeMap<String, i16>,
    seq: Vec<Option<i32>>,
    floats: Vec<f64>,
    nested: Nested,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    omitted: Option<u8>,
}

fn fixture() -> Fixture {
    Fixture { some: Some(1), none: None, empty: vec![],
        map: [("a".into(), -2), ("z".into(), 24)].into_iter().collect(),
        seq: vec![Some(-1), None, Some(256)], floats: vec![1.0, -0.0, 0.0],
        nested: Nested { label: "ok".into(), flag: true }, omitted: None }
}

fn golden() -> Vec<u8> {
    // Definite named-field map in derive declaration order; half-width floats
    // are ciborium's existing exact preferred representation, including -0.
    b"\xa7\x64some\x01\x64none\xf6\x65empty\x80\x63map\xa2\x61a\x21\x61z\x18\x18\x63seq\x83\x20\xf6\x19\x01\x00\x66floats\x83\xf9\x3c\x00\xf9\x80\x00\xf9\x00\x00\x66nested\xa2\x65label\x62ok\x64flag\xf5".to_vec()
}

struct Counted<'a> { calls: &'a Cell<usize>, human: &'a Cell<Option<bool>> }
impl Serialize for Counted<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.calls.set(self.calls.get() + 1);
        self.human.set(Some(serializer.is_human_readable()));
        serializer.serialize_u8(7)
    }
}

#[test]
fn raw_empty_and_zero_limit_allocate_nothing() {
    let mut out = BoundedBuffer::new(0);
    assert_eq!(out.bytes.len(), 0); assert_eq!(out.bytes.capacity(), 0);
    assert_eq!(out.write(b"").unwrap(), 0);
    assert!(out.finish_raw().unwrap().is_empty());
    assert_eq!(encode_raw(&(), 1).unwrap(), b"\xf6");
    assert!(encode_raw(&(), 0).is_err());
}

#[test]
fn prefix_bound_and_empty_header_preserve_wire_fields() {
    assert!(BoundedBuffer::with_prefix(prefix(), PREFIX_LEN-1).is_err());
    let out = BoundedBuffer::with_prefix(prefix(), PREFIX_LEN).unwrap().finish_header().unwrap();
    assert_eq!(out.len(), PREFIX_LEN); assert_eq!(&out[..16], &prefix()[..16]);
    assert_eq!(&out[16..24], &0u64.to_le_bytes());
}

#[test]
fn framed_scalar_exact_bound_and_one_byte_over_are_distinct() {
    assert!(encode_framed(&0u8, prefix(), PREFIX_LEN).is_err());
    let out = encode_framed(&0u8, prefix(), PREFIX_LEN+1).unwrap();
    assert_eq!(&out[..16], &prefix()[..16]); assert_eq!(&out[16..24], &1u64.to_le_bytes());
    assert_eq!(&out[24..], &[0]);
}

#[test]
fn rejected_write_preserves_existing_bytes_length_and_capacity() {
    let mut out = BoundedBuffer::with_prefix(prefix(), PREFIX_LEN+3).unwrap();
    out.write_all(b"abc").unwrap();
    let before = (out.bytes.clone(), out.bytes.len(), out.bytes.capacity());
    assert!(out.write(b"d").is_err());
    assert_eq!((&out.bytes, out.bytes.len(), out.bytes.capacity()), (&before.0, before.1, before.2));
    assert!(out.finish_header().is_err());
}

#[test]
fn poison_refuses_empty_writes_flush_and_raw_finish() {
    let mut out = BoundedBuffer::new(1); out.write_all(b"a").unwrap();
    assert!(out.write(b"b").is_err());
    let capacity = out.bytes.capacity();
    assert!(out.write(b"").is_err()); assert!(out.write_all(b"").is_err());
    assert!(out.write(b"c").is_err()); assert!(out.flush().is_err());
    assert_eq!(out.bytes, b"a"); assert_eq!(out.bytes.capacity(), capacity);
    assert!(out.finish_raw().is_err());
}

#[test]
fn capacity_overflow_reservation_failure_is_atomic_and_sticky() {
    let mut out = BoundedBuffer::new(usize::MAX);
    // Vec cannot reserve >isize::MAX bytes; capacity overflow rejects without
    // allocating an enormous slice or depending on system memory exhaustion.
    assert!(out.reserve_for(usize::MAX).is_err());
    assert_eq!(out.bytes.len(), 0); assert_eq!(out.bytes.capacity(), 0);
    assert!(out.write(b"x").is_err()); assert!(out.finish_raw().is_err());
}

#[test]
fn virtual_huge_lengths_and_prefix_overflow_reject_before_growth() {
    assert!(checked_end(usize::MAX-3, 4, usize::MAX).is_err());
    assert!(checked_end(PREFIX_LEN, usize::MAX, usize::MAX).is_err());
    assert!(checked_end(PREFIX_LEN, usize::MAX-PREFIX_LEN, usize::MAX-1).is_err());
    assert_eq!(checked_end(PREFIX_LEN, usize::MAX-PREFIX_LEN, usize::MAX).unwrap(), usize::MAX);
    assert!(checked_end(0, PREFIX_LEN, PREFIX_LEN-1).is_err());
}

#[test]
fn growth_planner_doubles_clamps_and_handles_virtual_overflow() {
    assert_eq!(growth_target(1, 0, 100), 1);
    assert_eq!(growth_target(25, 24, 100), 48);
    assert_eq!(growth_target(49, 48, 60), 60);
    assert_eq!(growth_target(100, 1, 100), 100);
    assert_eq!(growth_target(usize::MAX, usize::MAX/2+1, usize::MAX), usize::MAX);
    for (end, cap, limit) in [(25,24,25), (31,30,31), (100,10,100), (8,7,usize::MAX)] {
        let planned = growth_target(end, cap, limit);
        assert!(planned >= end && planned <= limit);
    }
}

#[test]
fn many_tiny_writes_preserve_content_without_linear_capacity_growth() {
    let mut out = BoundedBuffer::new(4096); let mut changes = 0; let mut capacity = 0;
    for i in 0..4096 {
        out.write_all(&[(i % 251) as u8]).unwrap();
        if out.bytes.capacity() != capacity { changes += 1; capacity = out.bytes.capacity(); }
    }
    // No assertion of exact allocator capacity. Requested growth is geometric;
    // allocator rounding may make the number of capacity changes even smaller.
    assert!(changes <= 13);
    assert_eq!(out.finish_raw().unwrap(), (0..4096).map(|i|(i%251) as u8).collect::<Vec<_>>());
}

#[test]
fn actual_ciborium_matches_nested_golden_and_semantic_roundtrip() {
    let value = fixture(); let raw = encode_raw(&value, 4096).unwrap();
    assert_eq!(raw, golden());
    let restored: Fixture = ciborium::from_reader(raw.as_slice()).unwrap();
    assert_eq!(restored, value);
    assert_eq!(restored.floats.iter().map(|x|x.to_bits()).collect::<Vec<_>>(),
               value.floats.iter().map(|x|x.to_bits()).collect::<Vec<_>>());
}

#[test]
fn framed_nested_matches_legacy_and_moves_same_output_allocation() {
    let value = fixture(); let expected = legacy(&value);
    assert_eq!(encode_framed(&value, prefix(), expected.len()).unwrap(), expected);
    let mut out = BoundedBuffer::with_prefix(prefix(), expected.len()).unwrap();
    serialize_into(&value, &mut out).unwrap(); let pointer = out.bytes.as_ptr();
    let encoded = out.finish_header().unwrap();
    assert_eq!(encoded.as_ptr(), pointer); assert_eq!(encoded, expected);
    assert_eq!(u64::from_le_bytes(encoded[16..24].try_into().unwrap()), golden().len() as u64);
}

#[test]
fn encode_calls_serialize_once_with_existing_cbor_context_marker() {
    let calls = Cell::new(0); let human = Cell::new(None);
    let value = Counted { calls: &calls, human: &human };
    let expected = legacy(&value); assert_eq!(calls.get(), 1); assert_eq!(human.get(), Some(false));
    calls.set(0); human.set(None);
    assert_eq!(encode_framed(&value, prefix(), PREFIX_LEN+1).unwrap(), expected);
    assert_eq!(calls.get(), 1); assert_eq!(human.get(), Some(false));
    calls.set(0); human.set(None);
    assert_eq!(encode_raw(&value, 1).unwrap(), &[7]);
    assert_eq!(calls.get(), 1); assert_eq!(human.get(), Some(false));
}

#[test]
fn too_small_prefix_is_refused_before_serializer_entry() {
    let calls = Cell::new(0); let human = Cell::new(None);
    assert!(encode_framed(&Counted { calls: &calls, human: &human }, prefix(), PREFIX_LEN-1).is_err());
    assert_eq!(calls.get(), 0); assert_eq!(human.get(), None);
}

#[test]
fn serialize_error_poisons_even_without_a_failed_write() {
    struct Fails;
    impl Serialize for Fails {
        fn serialize<S: Serializer>(&self, _: S) -> Result<S::Ok, S::Error> {
            Err(S::Error::custom("deliberate fixture serialization error"))
        }
    }
    let mut out = BoundedBuffer::with_prefix(prefix(), 100).unwrap();
    let old_capacity = out.bytes.capacity();
    assert!(serialize_into(&Fails, &mut out).is_err());
    assert_eq!(out.bytes, prefix()); assert_eq!(out.bytes.capacity(), old_capacity);
    assert!(out.write(b"").is_err()); assert!(out.finish_header().is_err());
    assert!(encode_raw(&Fails, 100).is_err());
}

#[test]
fn swallowed_ciborium_write_error_cannot_finish_or_escape_encoder_wrapper() {
    struct Swallows<'a>(&'a Cell<bool>, &'a Cell<bool>);
    impl Serialize for Swallows<'_> {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            let mut seq = serializer.serialize_seq(Some(1))?;
            self.0.set(seq.serialize_element("cannot fit").is_err());
            let result = seq.end(); self.1.set(result.is_ok()); result
        }
    }
    let rejected = Cell::new(false); let ended_ok = Cell::new(false);
    let value = Swallows(&rejected, &ended_ok);
    let mut out = BoundedBuffer::with_prefix(prefix(), PREFIX_LEN+1).unwrap();
    assert!(serialize_into(&value, &mut out).is_ok());
    assert!(rejected.get() && ended_ok.get());
    assert_eq!(&out.bytes[24..], &[0x81]); assert!(out.finish_header().is_err());
    assert!(encode_framed(&value, prefix(), PREFIX_LEN+1).is_err());
}

#[test]
fn raw_cbor_exact_boundary_and_finish_domains_are_preserved() {
    let raw = golden(); assert_eq!(encode_raw(&fixture(), raw.len()).unwrap(), raw);
    assert!(encode_raw(&fixture(), raw.len()-1).is_err());
    assert!(BoundedBuffer::new(100).finish_header().is_err());
    assert!(BoundedBuffer::with_prefix(prefix(), PREFIX_LEN).unwrap().finish_raw().is_err());
}
