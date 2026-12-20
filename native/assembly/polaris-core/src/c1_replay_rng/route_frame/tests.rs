//! Prepared codec fixtures, NOT_RUN; no native object, RNG or cycle.
use super::*;

#[test]
fn measured_and_written_primitive_bytes_are_exact_little_endian() {
    fn encode(out: &mut RouteWriter<'_>) -> Result<(), C1RouteFrameFault> {
        out.u8(0xa5)?; out.u32(0x7fc00001)?; out.u64(0x0123456789abcdef)?; out.usize(1024)
    }
    let mut measure = RouteWriter::measure();
    encode(&mut measure).unwrap();
    assert_eq!(measure.finish(), Ok(21));
    let mut bytes = [0; 21];
    let mut out = RouteWriter::output(&mut bytes, 21).unwrap();
    encode(&mut out).unwrap(); assert_eq!(out.finish(), Ok(21));
    assert_eq!(bytes, [0xa5, 1, 0, 0xc0, 0x7f, 0xef, 0xcd, 0xab, 0x89, 0x67, 0x45, 0x23, 1,
        0, 4, 0, 0, 0, 0, 0, 0]);
}

#[test]
fn limit_and_offset_overflow_refuse_without_advancing() {
    let mut at_limit = RouteWriter { output: None, used: LIMIT };
    assert_eq!(at_limit.u8(1), Err(C1RouteFrameFault::FrameLimit));
    assert_eq!(at_limit.used, LIMIT);
    let mut overflow = RouteWriter { output: None, used: usize::MAX };
    assert_eq!(overflow.u8(1), Err(C1RouteFrameFault::IntegerOverflow));
    assert_eq!(overflow.used, usize::MAX);
}

#[test]
fn wrong_output_size_is_rejected_before_any_write() {
    let mut bytes = [0xa5; 8];
    assert!(matches!(RouteWriter::output(&mut bytes, 9), Err(C1RouteFrameFault::OutputLength)));
    assert!(matches!(RouteWriter::output(&mut bytes, LIMIT + 1), Err(C1RouteFrameFault::FrameLimit)));
    assert_eq!(bytes, [0xa5; 8]);
}

#[test]
fn failed_write_preserves_unwritten_suffix_and_finish_requires_exact_length() {
    let mut bytes = [0xa5; 8];
    let mut out = RouteWriter::output(&mut bytes, 8).unwrap();
    out.u32(0).unwrap();
    assert_eq!(out.bytes(&[1; 5]), Err(C1RouteFrameFault::OutputLength));
    assert_eq!(out.used, 4);
    assert_eq!(out.finish(), Err(C1RouteFrameFault::OutputLength));
    assert_eq!(bytes, [0, 0, 0, 0, 0xa5, 0xa5, 0xa5, 0xa5]);
}
