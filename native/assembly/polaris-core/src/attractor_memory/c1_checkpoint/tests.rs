//! Prepared component fixtures. No Organism, native logger or births.
use super::*;

fn floats(values: &[f32], capacity: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(capacity);
    out.extend_from_slice(values);
    out
}

fn text(value: &str, capacity: usize) -> String {
    let mut out = String::with_capacity(capacity);
    out.push_str(value);
    out
}

fn row(id: u64, name: &str, embedding: &[f32]) -> Attractor {
    let mut concepts = Vec::with_capacity(3);
    concepts.push(text("origin", 13));
    concepts.push(text("", 7));
    Attractor {
        id, name: text(name, 16), embedding: floats(embedding, 5), strength: 0.5,
        formed_cycle: 17, last_activated_cycle: 80, activation_count: 9,
        distortion_count: 3, source_concepts: concepts, emotional_charge: -0.0,
        identity_anchor: floats(embedding, 6),
    }
}

fn fixture() -> AttractorMemory {
    let mut attractors = Vec::with_capacity(4);
    attractors.push(row(1, "α", &[1.0, -0.0]));
    attractors.push(row(9, "beta", &[0.0, 1.0]));
    let mut codebook = Vec::with_capacity(3);
    codebook.push(floats(&[1.0, -0.0, 0.0, 1.0], 8));
    let mut codes = Vec::with_capacity(4);
    for code in [0, 1] {
        let mut value = Vec::with_capacity(3);
        value.push(code);
        codes.push(value);
    }
    AttractorMemory {
        attractors, max_attractors: 256, similarity_threshold: 0.85,
        distortion_rate: 0.1, strength_growth: 0.1, strength_decay: 0.01,
        next_id: 10, total_distortions: 20, total_new_attractors: 7,
        total_evictions: 5, total_identity_protections: 4,
        safe_distortion_max: 0.3, identity_drift_max: 0.5, noise_floor: 0.3,
        pq_index: Some(PqIndex {
            d_model: 2, m: 1, k: 2, d_sub: 2, codebook, codes, trained_iterations: 5,
        }),
    }
}

fn image(memory: &AttractorMemory) -> C1AttractorImage {
    C1AttractorImage::capture(memory, 1_000_000).unwrap()
}

fn value_offset(bytes: &[u8], name: &str) -> usize {
    let mut marker = vec![113];
    marker.extend_from_slice(&(name.len() as u16).to_le_bytes());
    marker.extend_from_slice(name.as_bytes());
    bytes.windows(marker.len()).position(|window| window == marker.as_slice()).unwrap() + marker.len()
}

// Synthetic corruption of the retained image is possible only inside this
// child test module. The production API cannot construct an image from bytes.
fn rejects_synthetic_image(bytes: Vec<u8>) {
    let synthetic = C1AttractorImage { bytes };
    assert!(synthetic.prepare_restore(synthetic.canonical_bytes(), 1_000_000).is_err());
}

#[test]
fn capture_preserves_live_order_float_bits_and_capacities() {
    let memory = fixture();
    let first = image(&memory);
    assert_eq!(&first.canonical_bytes()[..8], b"C1ATM001");
    assert_eq!(image(&memory).canonical_bytes(), first.canonical_bytes());
    assert_eq!(memory.attractors.iter().map(|row| row.id).collect::<Vec<_>>(), [1, 9]);
    assert_eq!(memory.attractors[0].embedding[1].to_bits(), 0x8000_0000);
    assert!(first.allocated_heap_bytes() >= first.canonical_bytes().len());
    let start = value_offset(first.canonical_bytes(), "attractors");
    assert_eq!(first.canonical_bytes()[start], 12);
    let mut raw = [0; 8];
    raw.copy_from_slice(&first.canonical_bytes()[start + 9..start + 17]);
    assert_eq!(u64::from_le_bytes(raw), memory.attractors.capacity() as u64);
}

#[test]
fn restored_values_and_all_capacities_match_captured_image() {
    let original = fixture();
    let snapshot = image(&original);
    let mut target = fixture();
    target.attractors.swap(0, 1);
    target.pq_index = None;
    let staged = snapshot.prepare_restore(snapshot.canonical_bytes(), 1_000_000).unwrap();
    assert!(staged.allocated_heap_bytes() > 0);
    staged.bind_to(&mut target).commit();
    assert_eq!(image(&target).canonical_bytes(), snapshot.canonical_bytes());
    assert_eq!(target.attractors.capacity(), original.attractors.capacity());
    assert_eq!(target.attractors[0].name.capacity(), original.attractors[0].name.capacity());
    assert_eq!(target.attractors[0].source_concepts[1].capacity(), original.attractors[0].source_concepts[1].capacity());
    assert_eq!(target.attractors[0].emotional_charge.to_bits(), 0x8000_0000);
    assert_eq!(target.pq_index.as_ref().unwrap().codes[1], [1]);
}

#[test]
fn dropping_staging_or_binding_does_not_write_target() {
    let snapshot = image(&fixture());
    let mut target = fixture();
    target.total_evictions += 2;
    let before = image(&target);
    drop(snapshot.prepare_restore(snapshot.canonical_bytes(), 1_000_000).unwrap());
    assert_eq!(image(&target).canonical_bytes(), before.canonical_bytes());
    let staged = snapshot.prepare_restore(snapshot.canonical_bytes(), 1_000_000).unwrap();
    drop(staged.bind_to(&mut target));
    assert_eq!(image(&target).canonical_bytes(), before.canonical_bytes());
}

#[test]
fn foreign_section_rejected_before_parsing_or_staging() {
    let snapshot = image(&fixture());
    let mut foreign = snapshot.canonical_bytes().to_vec();
    foreign[0] ^= 1;
    assert_eq!(snapshot.prepare_restore(&foreign, 1_000_000).err(), Some(C1AttractorCheckpointError::ForeignSection));
    assert_eq!(snapshot.prepare_restore(&foreign[..foreign.len()-1], 1_000_000).err(), Some(C1AttractorCheckpointError::ForeignSection));
}

#[test]
fn changed_capacity_changes_image_even_when_values_are_equal() {
    let mut memory = fixture();
    let before = image(&memory);
    let old_capacity = memory.attractors[0].name.capacity();
    memory.attractors[0].name.reserve_exact(old_capacity + 1);
    assert_eq!(memory.attractors[0].name, "α");
    assert!(memory.attractors[0].name.capacity() > old_capacity);
    assert_ne!(image(&memory).canonical_bytes(), before.canonical_bytes());
}

#[test]
fn every_declared_member_has_an_observable_raw_image_contribution() {
    let mutations: [(&str, fn(&mut AttractorMemory)); 33] = [
        ("AttractorMemory.attractors", |m| m.attractors.swap(0, 1)),
        ("max_attractors", |m| m.max_attractors += 1),
        ("similarity_threshold", |m| m.similarity_threshold += 0.1),
        ("distortion_rate", |m| m.distortion_rate += 0.1),
        ("strength_growth", |m| m.strength_growth += 0.1),
        ("strength_decay", |m| m.strength_decay += 0.1),
        ("next_id", |m| m.next_id += 1),
        ("total_distortions", |m| m.total_distortions += 1),
        ("total_new_attractors", |m| m.total_new_attractors += 1),
        ("total_evictions", |m| m.total_evictions += 1),
        ("total_identity_protections", |m| m.total_identity_protections += 1),
        ("safe_distortion_max", |m| m.safe_distortion_max += 0.1),
        ("identity_drift_max", |m| m.identity_drift_max += 0.1),
        ("noise_floor", |m| m.noise_floor += 0.1),
        ("pq_index", |m| m.pq_index = None),
        ("Attractor.id", |m| m.attractors[0].id += 1),
        ("name", |m| m.attractors[0].name.push('!')),
        ("embedding", |m| m.attractors[0].embedding[0] += 0.1),
        ("strength", |m| m.attractors[0].strength += 0.1),
        ("formed_cycle", |m| m.attractors[0].formed_cycle += 1),
        ("last_activated_cycle", |m| m.attractors[0].last_activated_cycle += 1),
        ("activation_count", |m| m.attractors[0].activation_count += 1),
        ("distortion_count", |m| m.attractors[0].distortion_count += 1),
        ("source_concepts", |m| m.attractors[0].source_concepts[0].push('!')),
        ("emotional_charge", |m| m.attractors[0].emotional_charge = 0.25),
        ("identity_anchor", |m| m.attractors[0].identity_anchor[0] += 0.1),
        ("PqIndex.d_model", |m| m.pq_index.as_mut().unwrap().d_model += 1),
        ("m", |m| m.pq_index.as_mut().unwrap().m += 1),
        ("k", |m| m.pq_index.as_mut().unwrap().k += 1),
        ("d_sub", |m| m.pq_index.as_mut().unwrap().d_sub += 1),
        ("codebook", |m| m.pq_index.as_mut().unwrap().codebook[0][0] += 0.1),
        ("codes", |m| m.pq_index.as_mut().unwrap().codes[0][0] = 1),
        ("trained_iterations", |m| m.pq_index.as_mut().unwrap().trained_iterations += 1),
    ];
    for (label, mutate) in mutations {
        let mut memory = fixture();
        let before = image(&memory);
        mutate(&mut memory);
        assert_ne!(image(&memory).canonical_bytes(), before.canonical_bytes(), "{}", label);
    }
}

#[test]
fn nonfinite_bits_are_exported_but_restore_never_repairs_them() {
    let mut memory = fixture();
    memory.attractors[0].strength = f32::from_bits(0x7fc0_01a5);
    let snapshot = image(&memory);
    let start = value_offset(snapshot.canonical_bytes(), "strength");
    assert_eq!(snapshot.canonical_bytes()[start], 4);
    assert_eq!(&snapshot.canonical_bytes()[start+1..start+5], &0x7fc0_01a5_u32.to_le_bytes());
    assert_eq!(snapshot.prepare_restore(snapshot.canonical_bytes(), 1_000_000).err(), Some(C1AttractorCheckpointError::Nonfinite));
    for mutate in [
        (|m: &mut AttractorMemory| m.similarity_threshold = f32::INFINITY) as fn(&mut AttractorMemory),
        |m| m.attractors[0].embedding[0] = f32::NEG_INFINITY,
        |m| m.attractors[0].identity_anchor[0] = f32::NAN,
        |m| m.pq_index.as_mut().unwrap().codebook[0][0] = f32::INFINITY,
    ] {
        let mut memory = fixture();
        mutate(&mut memory);
        let snapshot = image(&memory);
        assert_eq!(snapshot.prepare_restore(snapshot.canonical_bytes(), 1_000_000).err(), Some(C1AttractorCheckpointError::Nonfinite));
    }
}

#[test]
fn malformed_wire_capacity_length_and_integer_overflow_are_rejected() {
    let snapshot = image(&fixture());
    let start = value_offset(snapshot.canonical_bytes(), "embedding");
    for (offset, value) in [(start+9, 0_u64), (start+9, u64::MAX), (start+1, u64::MAX)] {
        let mut corrupt = snapshot.canonical_bytes().to_vec();
        corrupt[offset..offset+8].copy_from_slice(&value.to_le_bytes());
        rejects_synthetic_image(corrupt);
    }
}

#[test]
fn labels_tags_utf8_truncation_and_trailing_bytes_are_rejected() {
    let snapshot = image(&fixture());
    let original = snapshot.canonical_bytes();
    let mut corrupt = original.to_vec();
    corrupt[0] = b'X';
    rejects_synthetic_image(corrupt);
    let mut corrupt = original.to_vec();
    corrupt[value_offset(original, "name") + 17] = 0xff;
    rejects_synthetic_image(corrupt);
    let mut corrupt = original.to_vec();
    corrupt[value_offset(original, "pq_index") + 1] = 2;
    rejects_synthetic_image(corrupt);
    let mut corrupt = original.to_vec();
    corrupt[value_offset(original, "next_id") - "next_id".len()] = b'X';
    rejects_synthetic_image(corrupt);
    rejects_synthetic_image(original[..original.len()-1].to_vec());
    let mut corrupt = original.to_vec();
    corrupt.push(114);
    rejects_synthetic_image(corrupt);
}

#[test]
fn unsupported_manager_sizes_and_utf8_byte_lengths_are_rejected() {
    for mutate in [
        (|m: &mut AttractorMemory| m.max_attractors = 257) as fn(&mut AttractorMemory),
        |m| m.max_attractors = 1,
        |m| m.attractors[0].name = "é".repeat(513),
    ] {
        let mut memory = fixture();
        mutate(&mut memory);
        let snapshot = image(&memory);
        assert!(snapshot.prepare_restore(snapshot.canonical_bytes(), 1_000_000).is_err());
    }
}

#[test]
fn malformed_pq_shapes_and_codes_are_rejected_without_retraining() {
    let mutations: [fn(&mut PqIndex); 9] = [
        |p| p.m = 0, |p| p.k = 257, |p| p.d_sub = 0, |p| p.d_model = 3,
        |p| { p.codebook.pop(); }, |p| { p.codebook[0].pop(); },
        |p| { p.codes.pop(); }, |p| p.codes[0].clear(), |p| p.codes[0][0] = 2,
    ];
    for mutate in mutations {
        let mut memory = fixture();
        mutate(memory.pq_index.as_mut().unwrap());
        let snapshot = image(&memory);
        assert!(snapshot.prepare_restore(snapshot.canonical_bytes(), 1_000_000).is_err());
    }
}

#[test]
fn image_and_staging_budgets_count_reserved_capacity() {
    let memory = fixture();
    assert_eq!(C1AttractorImage::capture(&memory, 0).err(), Some(C1AttractorCheckpointError::Budget));
    assert_eq!(C1AttractorImage::capture(&memory, 200_000_001).err(), Some(C1AttractorCheckpointError::Budget));
    let snapshot = image(&memory);
    assert_eq!(snapshot.prepare_restore(snapshot.canonical_bytes(), 0).err(), Some(C1AttractorCheckpointError::Budget));
    assert_eq!(snapshot.prepare_restore(snapshot.canonical_bytes(), 500_000_001).err(), Some(C1AttractorCheckpointError::Budget));
    let staged = snapshot.prepare_restore(snapshot.canonical_bytes(), 1_000_000).unwrap();
    let required = staged.allocated_heap_bytes();
    drop(staged);
    assert!(required > 0);
    assert_eq!(snapshot.prepare_restore(snapshot.canonical_bytes(), required-1).err(), Some(C1AttractorCheckpointError::Budget));
    assert_eq!(snapshot.prepare_restore(snapshot.canonical_bytes(), required).unwrap().allocated_heap_bytes(), required);
}

#[test]
fn empty_vectors_and_reserved_empty_strings_survive() {
    let mut memory = fixture();
    memory.pq_index = None;
    memory.attractors[0].embedding = Vec::with_capacity(5);
    memory.attractors[0].identity_anchor = Vec::with_capacity(3);
    let snapshot = image(&memory);
    let mut target = fixture();
    snapshot.prepare_restore(snapshot.canonical_bytes(), 1_000_000).unwrap().bind_to(&mut target).commit();
    assert_eq!(image(&target).canonical_bytes(), snapshot.canonical_bytes());
    assert!(target.attractors[0].embedding.is_empty());
    assert_eq!(target.attractors[0].embedding.capacity(), memory.attractors[0].embedding.capacity());
    assert!(target.attractors[0].source_concepts[1].is_empty());
    assert_eq!(target.attractors[0].source_concepts[1].capacity(), memory.attractors[0].source_concepts[1].capacity());
}

#[test]
fn absent_pq_and_present_pq_with_no_rows_remain_distinct() {
    let mut memory = fixture();
    memory.attractors.clear();
    memory.pq_index.as_mut().unwrap().codes.clear();
    let present = image(&memory);
    memory.pq_index = None;
    let absent = image(&memory);
    assert_ne!(present.canonical_bytes(), absent.canonical_bytes());
    for snapshot in [present, absent] {
        let mut target = fixture();
        snapshot.prepare_restore(snapshot.canonical_bytes(), 1_000_000).unwrap().bind_to(&mut target).commit();
        assert_eq!(image(&target).canonical_bytes(), snapshot.canonical_bytes());
    }
}

// L: live-vs-retained regression fixtures; NOT_RUN until native authorization.
#[test]
fn live_attractor_mismatch_survives_saved_getter_and_real_restore_recovers() {
    let mut memory = fixture();
    let snapshot = image(&memory);
    let retained = snapshot.canonical_bytes().to_vec();
    assert_eq!(snapshot.matches_declared_values(&memory), Ok(()));
    // Equal values/capacities do not establish allocation or owner identity.
    assert_eq!(snapshot.matches_declared_values(&fixture()), Ok(()));
    memory.attractors.swap(0, 1);
    assert_eq!(snapshot.canonical_bytes(), retained.as_slice());
    assert_eq!(snapshot.matches_declared_values(&memory), Err(C1AttractorCheckpointError::BaselineMismatch));
    assert_eq!(memory.attractors[0].id, 9);
    snapshot.prepare_restore(&retained, 1_000_000).unwrap().bind_to(&mut memory).commit();
    assert_eq!(snapshot.matches_declared_values(&memory), Ok(()));
    memory.pq_index.as_mut().unwrap().codes[0][0] = 1;
    assert_eq!(snapshot.matches_declared_values(&memory), Err(C1AttractorCheckpointError::BaselineMismatch));
    assert_eq!(snapshot.canonical_bytes(), retained.as_slice());
}

#[test]
fn live_attractor_nested_values_options_and_reserved_capacity_are_checked() {
    let changes: [fn(&mut AttractorMemory); 5] = [
        |m| m.attractors[0].name.replace_range(.., "ω"),
        |m| m.attractors[0].source_concepts.swap(0, 1),
        |m| m.pq_index.as_mut().unwrap().codebook[0][0] = 0.5,
        |m| m.pq_index = None,
        |m| {
            let previous = m.attractors.capacity();
            m.attractors.reserve_exact(previous + 1);
            assert!(m.attractors.capacity() > previous);
        },
    ];
    for change in changes {
        let mut memory = fixture();
        let snapshot = image(&memory);
        change(&mut memory);
        assert_eq!(snapshot.matches_declared_values(&memory), Err(C1AttractorCheckpointError::BaselineMismatch));
    }
}

#[test]
fn live_attractor_comparison_preserves_float_bits_and_exact_image_extent() {
    for (before, after) in [
        (0x0000_0000, 0x8000_0000),
        (0x7fc0_0001, 0x7fc0_0002),
        (0x7f80_0001, 0x7f80_0002),
    ] {
        let mut memory = fixture();
        memory.attractors[0].emotional_charge = f32::from_bits(before);
        let snapshot = image(&memory);
        assert_eq!(snapshot.matches_declared_values(&memory), Ok(()));
        memory.attractors[0].emotional_charge = f32::from_bits(after);
        assert_eq!(snapshot.matches_declared_values(&memory), Err(C1AttractorCheckpointError::BaselineMismatch));
        assert_eq!(memory.attractors[0].emotional_charge.to_bits(), after);
    }
    let memory = fixture();
    let snapshot = image(&memory);
    let mut truncated = snapshot.canonical_bytes().to_vec();
    truncated.pop();
    let mut trailing = snapshot.canonical_bytes().to_vec();
    trailing.push(0);
    for wire in [Vec::new(), truncated, trailing] {
        let corrupt = C1AttractorImage { bytes: wire };
        assert_eq!(corrupt.matches_declared_values(&memory), Err(C1AttractorCheckpointError::BaselineMismatch));
    }
}

// Current caller-buffer definitions NOT_RUN; existing manual memory fixture only.
#[test]
fn current_attractor_streams_actual_bits_and_counters_not_saved_values() {
    let mut memory = fixture(); let baseline = image(&memory); let saved = baseline.canonical_bytes().to_vec();
    for bits in [0x8000_0000, 0x7fc1_2345, 0x7fa1_2345] {
        memory.noise_floor = f32::from_bits(bits); memory.total_evictions += 1;
        let mut output = vec![0xaa; C1AttractorImage::current_image_bytes(&memory).unwrap()];
        for _ in 0..2 {
            C1AttractorImage::current_image_into(&memory, &mut output).unwrap();
            let offset = value_offset(&output, "noise_floor");
            assert_eq!(output[offset], 4); assert_eq!(&output[offset + 1..offset + 5], &bits.to_le_bytes());
            let offset = value_offset(&output, "total_evictions");
            assert_eq!(output[offset], 3); assert_eq!(&output[offset + 1..offset + 9], &memory.total_evictions.to_le_bytes());
            assert_ne!(output, saved); assert_eq!(baseline.canonical_bytes(), saved.as_slice());
        }
    }
}
#[test]
fn current_attractor_requires_exact_size_after_live_option_changes() {
    let mut memory = fixture(); let saved = image(&memory); memory.pq_index = None;
    let length = C1AttractorImage::current_image_bytes(&memory).unwrap();
    assert_ne!(length, saved.canonical_bytes().len());
    for size in [length - 1, length + 1] {
        let mut output = vec![0xa5; size];
        assert_eq!(C1AttractorImage::current_image_into(&memory, &mut output), Err(C1AttractorCheckpointError::LengthMismatch));
        assert!(output.iter().all(|&byte| byte == 0xa5));
    }
    let mut output = vec![0; length]; C1AttractorImage::current_image_into(&memory, &mut output).unwrap();
    assert_eq!(&output[..8], b"C1ATM001"); assert!(memory.pq_index.is_none());
}

// Prepared raw saved-Vec fixture, NOT_RUN; no native value construction.
#[test]
fn saved_attractor_image_parts_preserve_initialized_bytes_capacity_and_identity() {
    let mut bytes=Vec::with_capacity(41); bytes.extend_from_slice(&[0,0xfe,0x80,0x7f,0,9]);
    let pointer=bytes.as_ptr() as usize; let capacity=bytes.capacity(); let expected=bytes.clone();
    assert!(capacity>bytes.len()); let image=C1AttractorImage { bytes };
    let (slice,cap,identity)=image.saved_control_parts();
    assert_eq!(slice,expected); assert_eq!(cap,capacity); assert_eq!(identity,pointer);
    assert_eq!(image.saved_control_parts(),(slice,cap,identity));
    assert_eq!(image.bytes.as_ptr() as usize,pointer); assert_eq!(image.bytes.capacity(),capacity);
    assert_eq!(image.bytes,expected);
}
