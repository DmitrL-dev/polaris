//! CPU-only regressions using the original public write API, so the same tests
//! can serve as witnesses against the pre-correction implementation.
use ndarray::{array, Array1, Array2};
use polaris_core::hopfield_memory::HopfieldMemory;

fn snapshot(bank: &HopfieldMemory) -> Vec<u8> {
    bincode::serde::encode_to_vec(bank, bincode::config::standard()).unwrap()
}

fn normalized_f32(input: &Array1<f32>) -> Array1<f32> {
    let norm = input.iter().map(|x| x * x).sum::<f32>().sqrt();
    input.mapv(|x| x / norm)
}

fn bits(input: &Array1<f32>) -> Vec<u32> {
    input.iter().map(|x| x.to_bits()).collect()
}

fn assert_unit_finite(row: Array1<f32>) {
    assert!(row.iter().all(|x| x.is_finite()));
    let norm_sq: f64 = row.iter().map(|&x| (x as f64).powi(2)).sum();
    assert!((norm_sq - 1.0).abs() < 2e-6, "norm squared: {norm_sq}");
}

#[test]
fn ordinary_store_and_growth_preserve_original_f32_bits() {
    let input = array![0.3, -0.5, 0.8, 0.1];
    let expected = normalized_f32(&input);
    let mut bank = HopfieldMemory::with_beta(4, 3, 28.0);
    bank.store(input.clone());
    assert_eq!(bits(&bank.memory.row(0).to_owned()), bits(&expected));

    let next = array![-0.4, 0.2, 0.7, 0.9];
    let mut reference = bank.clone();
    let recall = reference.relax_recall(&next, 0.5, 8);
    let xn = normalized_f32(&next);
    let grown = Array1::from_iter((0..4).map(|c| xn[c] + 0.5 * (xn[c] - recall[c])));
    let expected = normalized_f32(&grown);
    bank.grow_attractor(next, 0.5);
    assert_eq!(bits(&bank.memory.row(1).to_owned()), bits(&expected));
    assert_eq!(bank.total_stores, 2);
    assert_eq!(bank.total_retrievals, reference.total_retrievals);

    bank.store(array![1.0, 0.0, 0.0, 0.0]);
    bank.store(input.clone());
    assert_eq!(bank.n_stored, 3);
    assert_eq!(bank.ring_head, 1);
    assert_eq!(
        bits(&bank.memory.row(0).to_owned()),
        bits(&normalized_f32(&input))
    );
}

#[test]
fn finite_extremes_store_and_grow_as_unit_rows() {
    for input in [array![1e20, -1e20], array![f32::MAX, f32::MAX]] {
        let mut bank = HopfieldMemory::new(2, 3);
        bank.store(input.clone());
        assert_eq!(bank.n_stored, 1);
        assert_unit_finite(bank.memory.row(0).to_owned());
        bank.grow_attractor(input, 0.5);
        assert_eq!(bank.n_stored, 2);
        assert_unit_finite(bank.memory.row(1).to_owned());
    }
}

#[test]
fn invalid_and_degenerate_writes_preserve_every_serialized_byte() {
    let soul = array![1.0, 0.0];
    let mut bank = HopfieldMemory::new(2, 3);
    bank.store(soul.clone());
    for input in [
        array![f32::NAN, 1.0],
        array![f32::INFINITY, 1.0],
        array![f32::NEG_INFINITY, 1.0],
        array![0.0, -0.0],
        array![f32::from_bits(1), -f32::from_bits(1)],
        array![1.0],
    ] {
        let before = snapshot(&bank);
        bank.store(input.clone());
        assert_eq!(snapshot(&bank), before);
        bank.grow_attractor(input.clone(), 0.5);
        assert_eq!(snapshot(&bank), before);
        assert!(!bank.grow_attractor_guarded(input, 0.5, &soul));
        assert_eq!(snapshot(&bank), before);
    }
    let mut empty = HopfieldMemory::new(2, 3);
    let before = snapshot(&empty);
    assert!(!empty.grow_attractor_guarded(array![1.0], 0.5, &soul));
    assert_eq!(snapshot(&empty), before);
}

#[test]
fn invalid_gain_and_soul_query_leave_all_state_unchanged() {
    let soul = array![1.0, 0.0];
    let mut bank = HopfieldMemory::new(2, 3);
    bank.store(soul.clone());
    for lam in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let before = snapshot(&bank);
        bank.grow_attractor(array![0.0, 1.0], lam);
        assert_eq!(snapshot(&bank), before);
        assert!(!bank.grow_attractor_guarded(array![0.0, 1.0], lam, &soul));
        assert_eq!(snapshot(&bank), before);
    }
    for query in [
        array![0.0, 0.0],
        array![f32::NAN, 0.0],
        array![f32::INFINITY, 0.0],
        array![1.0],
    ] {
        let before = snapshot(&bank);
        assert!(!bank.grow_attractor_guarded(array![0.0, 1.0], 0.5, &query));
        assert_eq!(snapshot(&bank), before);
    }
}

#[test]
fn malformed_shape_and_active_rows_are_rejected_without_panics_or_changes() {
    let mut base = HopfieldMemory::new(2, 2);
    base.store(array![1.0, 0.0]);
    for defect in 0..8 {
        let mut bank = base.clone();
        match defect {
            0 => bank.d_model = 3,
            1 => bank.max_memories = 0,
            2 => bank.n_stored = 3,
            3 => bank.ring_head = 2,
            4 => bank.memory = Array2::zeros((1, 2)),
            5 => bank.memory = Array2::zeros((2, 1)),
            6 => bank.memory[[0, 0]] = f32::NAN,
            _ => bank.memory.row_mut(0).fill(0.0),
        }
        let before = snapshot(&bank);
        bank.store(array![0.0, 1.0]);
        assert_eq!(snapshot(&bank), before, "defect {defect}");
        bank.grow_attractor(array![0.0, 1.0], 0.5);
        assert_eq!(snapshot(&bank), before, "defect {defect}");
        assert!(!bank.grow_attractor_guarded(array![0.0, 1.0], 0.5, &array![1.0, 0.0]));
        assert_eq!(snapshot(&bank), before, "defect {defect}");
    }
}

#[test]
fn full_capacity_one_never_replaces_protected_contents() {
    let soul = array![1.0, 0.0];
    let mut bank = HopfieldMemory::new(2, 1);
    bank.store(soul.clone());
    let before = snapshot(&bank);
    assert!(!bank.grow_attractor_guarded(array![0.1, 0.99_f32.sqrt()], 0.0, &soul));
    assert_eq!(snapshot(&bank), before);
    assert_eq!(bank.basin_index(&soul), Some(0));
}

#[test]
fn capacity_two_wrap_keeps_actual_protected_row_at_either_index() {
    for protected in 0..2 {
        let soul = array![1.0, 0.0];
        let mut bank = HopfieldMemory::new(2, 2);
        for slot in 0..2 {
            bank.store(if slot == protected {
                soul.clone()
            } else {
                array![0.0, 1.0]
            });
        }
        let row_before = bits(&bank.memory.row(protected).to_owned());
        for attempt in 0..8 {
            let input = if attempt % 2 == 0 {
                array![0.1, 0.99_f32.sqrt()]
            } else {
                array![-0.2, 0.96_f32.sqrt()]
            };
            assert!(bank.grow_attractor_guarded(input.clone(), 0.0, &soul));
            assert_eq!(bits(&bank.memory.row(protected).to_owned()), row_before);
            assert_eq!(
                bits(&bank.memory.row(1 - protected).to_owned()),
                bits(&normalized_f32(&input))
            );
            assert_eq!(bank.basin_index(&soul), Some(protected));
            assert_eq!(bank.ring_head, protected);
            assert_eq!(bank.n_stored, 2);
            assert_eq!(bank.total_stores, 3 + attempt);
        }
    }
}

#[test]
fn rejected_basin_change_restores_unused_rows_ring_and_retrieval_counters() {
    let soul = array![1.0, 0.0];
    for capacity in [2, 3] {
        let mut bank = HopfieldMemory::with_beta(2, capacity, 28.0);
        bank.store(soul.clone());
        bank.store(array![-1.0, 0.0]);
        if capacity == 3 {
            bank.memory.row_mut(2).assign(&array![9.0, 8.0]);
        }
        bank.total_retrievals = 17;
        let before = snapshot(&bank);
        // At beta 28, recall of this exact axis remains the same axis, so
        // positive-gain growth produces a last-wins duplicate in another slot.
        assert!(!bank.grow_attractor_guarded(soul.clone(), 0.5, &soul));
        assert_eq!(snapshot(&bank), before);
    }
}

#[test]
fn finite_extreme_soul_query_uses_its_direction_when_guarding() {
    let mut bank = HopfieldMemory::new(2, 2);
    bank.store(array![1.0, 0.0]);
    bank.store(array![0.0, 1.0]);
    let protected_before = bits(&bank.memory.row(0).to_owned());
    assert!(bank.grow_attractor_guarded(array![0.1, 0.99_f32.sqrt()], 0.0, &array![f32::MAX, 0.0]));
    assert_eq!(bits(&bank.memory.row(0).to_owned()), protected_before);
}
