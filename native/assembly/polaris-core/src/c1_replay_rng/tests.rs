//! Prepared fixtures only. They have not been compiled or run in this stage.
use super::*;

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|value| format!("{value:02x}")).collect()
}

#[test]
fn scalar_reference_vectors_match() {
    let vectors: serde_json::Value = serde_json::from_str(include_str!("vectors.json")).unwrap();
    assert_eq!(vectors["schema"].as_str().unwrap(), SCHEMA);
    assert_eq!(vectors["root_key_hex"].as_str().unwrap(), hex(&ROOT_KEY));
    let rows = vectors["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 10);
    for row in rows {
        let address = FireAddress::new(
            row["cycle"].as_u64().unwrap(),
            row["micro"].as_u64().unwrap().try_into().unwrap(),
            row["segment"].as_u64().unwrap().try_into().unwrap(),
            row["settle"].as_u64().unwrap().try_into().unwrap(),
            row["cell"].as_u64().unwrap(),
            row["cells"].as_u64().unwrap(),
        )
        .unwrap();
        assert_eq!(address.entity(), row["entity"].as_str().unwrap());
        assert_eq!(
            hex(&address.encoded()),
            row["encoded_hex"].as_str().unwrap()
        );
        let record = draw(&address);
        assert_eq!(
            hex(&record.seed_sha256),
            row["seed_sha256"].as_str().unwrap()
        );
        assert_eq!(u64::from(record.word), row["word_u32"].as_u64().unwrap());
        assert_eq!(
            u64::from(record.uniform().to_bits()),
            row["uniform_f32_bits"].as_u64().unwrap()
        );
    }
}

#[test]
fn cycle_boundary_rejected() {
    assert_eq!(
        FireAddress::new(93, 0, 0, 0, 0, 1),
        Err(AddressError::Cycle)
    );
    assert_eq!(
        FireAddress::new(96, 0, 0, 0, 0, 1),
        Err(AddressError::Cycle)
    );
}

#[test]
fn microcycle_boundary_rejected() {
    assert_eq!(
        FireAddress::new(94, 256, 0, 0, 0, 1),
        Err(AddressError::Microcycle)
    );
}

#[test]
fn segment_boundary_rejected() {
    assert_eq!(
        FireAddress::new(94, 0, 5, 0, 0, 1),
        Err(AddressError::Segment)
    );
}

#[test]
fn settle_boundary_rejected() {
    assert_eq!(
        FireAddress::new(94, 0, 0, 256, 0, 1),
        Err(AddressError::SettleStep)
    );
}

#[test]
fn empty_and_outside_field_rejected() {
    assert_eq!(FireAddress::new(94, 0, 0, 0, 0, 0), Err(AddressError::Cell));
    assert_eq!(
        FireAddress::new(94, 0, 0, 0, 256, 256),
        Err(AddressError::Cell)
    );
}

#[test]
fn largest_supported_coordinates_accepted() {
    let address = FireAddress::new(95, 255, 4, 255, u64::MAX - 1, u64::MAX).unwrap();
    assert_eq!(
        address.entity(),
        "field=primary|micro=255|segment=4|settle=255|cell=18446744073709551614"
    );
}

#[test]
fn convergence_segments_have_distinct_addresses() {
    let a = FireAddress::new(94, 0, 0, 0, 0, 256).unwrap();
    let b = FireAddress::new(94, 0, 1, 0, 0, 256).unwrap();
    assert_ne!(a.encoded(), b.encoded());
}

#[test]
fn extra_draws_do_not_shift_a_later_segment() {
    let later = FireAddress::new(94, 0, 4, 0, 0, 256).unwrap();
    let before = draw(&later);
    for step in 0..4 {
        for cell in 0..256 {
            draw(&FireAddress::new(94, 0, 0, step, cell, 256).unwrap());
        }
    }
    assert_eq!(before, draw(&later));
}

#[test]
fn exact_uniform_edges() {
    for (word, bits) in [
        (0, 0),
        (255, 0),
        (256, 0x3380_0000),
        (0x8000_0000, 0x3f00_0000),
        (0xffff_ffff, 0x3f7f_ffff),
    ] {
        let record = FireDraw {
            seed_sha256: [0; 32],
            word,
        };
        assert_eq!(record.uniform().to_bits(), bits);
    }
}
