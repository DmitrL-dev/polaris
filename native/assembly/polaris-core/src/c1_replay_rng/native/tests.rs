//! Prepared native fixtures. These have not been compiled or executed.
use super::*;
use crate::field_cognition::{FieldCognition, FieldPerceptSources};
use rand::Rng;

fn shape() -> FieldPerceptShape {
    FieldPerceptShape {
        height: 2,
        width: 2,
        state_channels: 4,
    }
}

fn config(steps: usize, gain: f32) -> FieldForwardConfig {
    FieldForwardConfig {
        effective_settle_steps: steps,
        effective_input_gain_bits: gain.to_bits(),
        effective_microcycles: 1,
    }
}

fn state_bits(nca: &NCAReasoning) -> Vec<u32> {
    nca.grid.iter().map(|x| x.to_bits()).collect()
}

fn seed() -> Array1<f32> {
    Array1::from_vec(vec![0.1, -0.3, 0.6, 0.2])
}

fn adapter() -> C1PrimaryForward {
    C1PrimaryForward::new(94, shape(), 1_000_000).unwrap()
}

#[test]
fn pinned_vectors_pass_through_rand_standard_f32() {
    let data: serde_json::Value = serde_json::from_str(include_str!("../vectors.json")).unwrap();
    for row in data["rows"].as_array().unwrap() {
        let cells = row["cells"].as_u64().unwrap() as usize;
        let used = row["settle"].as_u64().unwrap() as usize * cells
            + row["cell"].as_u64().unwrap() as usize;
        let mut records = Vec::new();
        let mut rng = SegmentRng {
            cycle: row["cycle"].as_u64().unwrap(),
            micro: row["micro"].as_u64().unwrap() as u32,
            segment: row["segment"].as_u64().unwrap() as u32,
            cells,
            max_draws: used + 1,
            used,
            records: &mut records,
        };
        let actual: f32 = rng.gen();
        assert_eq!(
            u64::from(actual.to_bits()),
            row["uniform_f32_bits"].as_u64().unwrap()
        );
        assert_eq!(
            u64::from(records[0].word),
            row["word_u32"].as_u64().unwrap()
        );
    }
}

#[test]
fn unsupported_rng_methods_and_overconsumption_never_return_fallback() {
    for which in 0..4 {
        let mut records = Vec::new();
        let mut rng = SegmentRng {
            cycle: 94,
            micro: 0,
            segment: 0,
            cells: 4,
            max_draws: 0,
            used: 0,
            records: &mut records,
        };
        let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match which {
            0 => {
                rng.next_u32();
            }
            1 => {
                rng.next_u64();
            }
            2 => {
                rng.fill_bytes(&mut [0u8; 4]);
            }
            _ => {
                let _ = rng.try_fill_bytes(&mut [0u8; 4]);
            }
        }))
        .unwrap_err();
        let reason = err.downcast_ref::<RngAdapterViolation>().unwrap();
        assert_eq!(
            reason,
            if which == 0 {
                &RngAdapterViolation::ExcessWord
            } else {
                &RngAdapterViolation::UnsupportedMethod
            }
        );
        assert!(records.is_empty());
    }
}

struct WordTape {
    words: Vec<u32>,
    at: usize,
}
impl RngCore for WordTape {
    fn next_u32(&mut self) -> u32 {
        let word = self.words[self.at];
        self.at += 1;
        word
    }
    fn next_u64(&mut self) -> u64 {
        panic!("unexpected native u64")
    }
    fn fill_bytes(&mut self, _: &mut [u8]) {
        panic!("unexpected native fill")
    }
    fn try_fill_bytes(&mut self, _: &mut [u8]) -> Result<(), rand::Error> {
        panic!("unexpected native fill")
    }
}

#[test]
fn addressed_segment_matches_native_loop_with_the_same_fixed_words() {
    let mut native = NCAReasoning::new(2, 2, 4, 0.5);
    native.seed_query(&seed());
    let mut replayed = native.clone();
    let words = (0..6)
        .flat_map(|step| {
            (0..4).map(move |cell| draw(&FireAddress::new(94, 0, 0, step, cell, 4).unwrap()).word)
        })
        .collect();
    let mut tape = WordTape { words, at: 0 };
    let steps = native.run_until_convergence(&mut tape, 6);
    let mut replay = adapter();
    replay
        .prepare(&replayed, config(6, 0.0), shape(), &seed())
        .unwrap();
    replay.settle(&mut replayed, 0, 0, 6).unwrap();
    replay.finish().unwrap();
    assert_eq!(state_bits(&native), state_bits(&replayed));
    assert_eq!(native.total_steps, replayed.total_steps);
    assert_eq!(native.cpu_steps_taken, replayed.cpu_steps_taken);
    assert_eq!(native.total_convergences, replayed.total_convergences);
    assert_eq!(
        native.last_settle_residual.to_bits(),
        replayed.last_settle_residual.to_bits()
    );
    assert_eq!(
        native.last_settle_residual_rms.to_bits(),
        replayed.last_settle_residual_rms.to_bits()
    );
    assert_eq!(replay.records().len(), steps * 4);
    assert_eq!(tape.at, replay.records().len());
}

#[test]
fn early_convergence_records_only_consumed_words() {
    let mut nca = NCAReasoning::new(2, 2, 4, 0.5);
    nca.grid.fill(0.0);
    nca.update_w.fill(0.0);
    let mut replay = adapter();
    replay
        .prepare(&nca, config(6, 0.0), shape(), &seed())
        .unwrap();
    replay.settle(&mut nca, 0, 0, 6).unwrap();
    replay.finish().unwrap();
    assert_eq!(nca.total_steps, 2);
    assert_eq!(replay.records().len(), 8);
    assert_eq!(replay.records().last().unwrap().address.settle, 1);
}

#[test]
fn wrong_segment_poison_prevents_later_valid_call() {
    let mut nca = NCAReasoning::new(2, 2, 4, 0.5);
    let before = state_bits(&nca);
    let mut replay = adapter();
    replay
        .prepare(&nca, config(10, 0.2), shape(), &seed())
        .unwrap();
    assert_eq!(
        replay.settle(&mut nca, 0, 1, 2),
        Err(C1NativeError::Schedule)
    );
    assert_eq!(replay.settle(&mut nca, 0, 0, 2), Err(C1NativeError::State));
    assert_eq!(state_bits(&nca), before);
    assert!(replay.records().is_empty());
}

#[test]
fn frozen_mask_and_geometry_rejected_before_native_transition() {
    let mut nca = NCAReasoning::new(2, 2, 4, 0.5);
    let mut replay = adapter();
    nca.frozen_fire_rolls = Some(vec![0.0; 4]);
    assert_eq!(
        replay.prepare(&nca, config(6, 0.0), shape(), &seed()),
        Err(C1NativeError::FrozenMask)
    );
    assert!(!replay.completed());
    assert_eq!(nca.total_steps, 0);
    let mut other = adapter();
    nca.frozen_fire_rolls = None;
    nca.width = 3;
    assert_eq!(
        other.prepare(&nca, config(6, 0.0), shape(), &seed()),
        Err(C1NativeError::Geometry)
    );
    assert!(other.records().is_empty());
}

#[test]
fn trace_budget_and_invalid_schedule_poison_before_work() {
    let nca = NCAReasoning::new(2, 2, 4, 0.5);
    let mut small = C1PrimaryForward::new(94, shape(), 1).unwrap();
    assert_eq!(
        small.prepare(&nca, config(6, 0.0), shape(), &seed()),
        Err(C1NativeError::TraceBudget)
    );
    assert_eq!(small.ensure_fresh(), Err(C1NativeError::State));
    for cfg in [config(0, 0.0), config(257, 0.0), config(6, f32::NAN)] {
        assert_eq!(
            adapter().prepare(&nca, cfg, shape(), &seed()),
            Err(C1NativeError::Schedule)
        );
    }
    assert_eq!(nca.total_steps, 0);
}

#[test]
fn counter_overflow_rejected_and_incomplete_finish_not_passed() {
    let mut nca = NCAReasoning::new(2, 2, 4, 0.5);
    nca.total_steps = u64::MAX;
    let mut replay = adapter();
    replay
        .prepare(&nca, config(6, 0.0), shape(), &seed())
        .unwrap();
    assert_eq!(
        replay.settle(&mut nca, 0, 0, 6),
        Err(C1NativeError::CounterOverflow)
    );
    assert_eq!(replay.finish(), Err(C1NativeError::State));
    let mut incomplete = adapter();
    incomplete
        .prepare(&nca, config(6, 0.0), shape(), &seed())
        .unwrap();
    assert_eq!(incomplete.finish(), Err(C1NativeError::State));
}

#[test]
fn actual_field_forward_uses_five_segments_and_cannot_reuse_adapter() {
    let mut field = FieldCognition::new(2, 4, 0.5);
    field.settle_steps = 10;
    field.input_gain = 0.2;
    let mut replay = adapter();
    let result = field
        .forward_c1_with_receipt(&seed(), 1, FieldPerceptSources::default(), &mut replay)
        .unwrap();
    assert_eq!(result.percept.config().effective_settle_steps, 10);
    assert!(replay.completed());
    assert_eq!(replay.config(), Some(config(10, 0.2)));
    assert_eq!(replay.records().len(), 40); // five segments, two steps, four cells
    for segment in 0..5 {
        assert_eq!(
            replay
                .records()
                .iter()
                .filter(|r| r.address.segment == segment)
                .count(),
            8
        );
    }
    assert!(matches!(
        field.forward_c1_with_receipt(&seed(), 1, FieldPerceptSources::default(), &mut replay),
        Err(C1NativeError::State)
    ));
}

#[test]
fn binary_trace_has_explicit_36_byte_little_endian_layout() {
    let address = FireAddress::new(94, 2, 3, 4, 7, 8).unwrap();
    let record = FireRecord {
        address,
        word: 0x12345678,
        float_bits: 0x3f000000,
    };
    let bytes = record.encode();
    assert_eq!(bytes.len(), 36);
    assert_eq!(&bytes[0..8], &[94, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(&bytes[8..20], &[2, 0, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0]);
    assert_eq!(&bytes[20..28], &[7, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(&bytes[28..36], &[0x78, 0x56, 0x34, 0x12, 0, 0, 0, 0x3f]);
}

#[test]
fn preprocessing_unwind_leaves_adapter_reserved_and_not_reusable() {
    let mut replay = adapter();
    let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        replay.begin_forward().unwrap();
        panic!("synthetic preprocessing failure");
    }));
    assert!(failed.is_err());
    assert_eq!(replay.begin_forward(), Err(C1NativeError::State));
    assert!(!replay.completed());
    assert!(replay.records().is_empty());
}

// These are adapter fixtures, not a live Organism, checkpoint or sham experiment.
#[test]
fn lifecycle_admission_rejects_wrong_cycle_and_poisoned_token() {
    let mut replay = adapter();
    assert_eq!(replay.admit_cycle(95, shape()), Err(C1NativeError::Schedule));
    assert_eq!(replay.begin_forward(), Err(C1NativeError::State));
    assert!(replay.records().is_empty());
}

#[test]
fn lifecycle_admission_rejects_wrong_geometry_and_poisoned_token() {
    let mut replay = adapter();
    let mut wrong = shape();
    wrong.width += 1;
    assert_eq!(replay.admit_cycle(94, wrong), Err(C1NativeError::Geometry));
    assert_eq!(replay.begin_forward(), Err(C1NativeError::State));
    assert!(replay.records().is_empty());
}

#[test]
fn lifecycle_cannot_admit_a_token_twice() {
    let mut replay = adapter();
    replay.admit_cycle(94, shape()).unwrap();
    assert_eq!(replay.admit_cycle(94, shape()), Err(C1NativeError::State));
    assert_eq!(replay.begin_forward(), Err(C1NativeError::State));
}

#[test]
fn admitted_token_starts_actual_forward_once_and_completes_cycle() {
    let mut field = FieldCognition::new(2, 4, 0.5);
    field.settle_steps = 10;
    field.input_gain = 0.2;
    let mut replay = adapter();
    replay.admit_cycle(94, shape()).unwrap();
    assert!(!replay.completed());
    let result = field
        .forward_c1_with_receipt(&seed(), 1, FieldPerceptSources::default(), &mut replay)
        .unwrap();
    assert_eq!(result.percept.config().effective_settle_steps, 10);
    replay.check_cycle_finished(94).unwrap();
    assert!(replay.completed());
    assert_eq!(replay.records().len(), 40);
    assert_eq!(replay.admit_cycle(94, shape()), Err(C1NativeError::State));
}

#[test]
fn admitted_but_skipped_forward_cannot_complete_cycle() {
    let mut replay = adapter();
    replay.admit_cycle(94, shape()).unwrap();
    assert_eq!(replay.check_cycle_finished(94), Err(C1NativeError::State));
    assert_eq!(replay.begin_forward(), Err(C1NativeError::State));
}

#[test]
fn finished_forward_cannot_complete_a_different_cycle() {
    let mut field = FieldCognition::new(2, 4, 0.5);
    field.settle_steps = 10;
    field.input_gain = 0.2;
    let mut replay = adapter();
    replay.admit_cycle(94, shape()).unwrap();
    field
        .forward_c1_with_receipt(&seed(), 1, FieldPerceptSources::default(), &mut replay)
        .unwrap();
    assert_eq!(replay.check_cycle_finished(95), Err(C1NativeError::Schedule));
    assert!(!replay.completed());
}
