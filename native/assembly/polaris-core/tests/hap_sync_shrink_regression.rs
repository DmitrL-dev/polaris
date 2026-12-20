//! Regression for the surviving HAP dimension-change subscriber.
//!
//! The dense Mamba/LTC/router modules were removed by THE CUT. Reintroducing
//! them just to compile their constructor tests would not test production.
//! SensoryCortex remains in the runtime, so retain its actual shrink/grow and
//! next-forward contracts, including the original 1127 -> 1015 incident.
use ndarray::Array1;
use polaris_core::sensory_cortex::SensoryCortex;

#[test]
fn hap_sync_handles_dynamic_shrink_1127_to_1015_no_panic() {
    let mut cortex = SensoryCortex::new(1127, 64);
    cortex.resize(1015);
    assert_eq!(cortex.d_model, 1015);
    assert_eq!(cortex.embedding.ncols(), 1015);
    assert_eq!(cortex.prediction_head.nrows(), 1015);
    let logits = Array1::<f32>::from_elem(1015, 0.1).dot(&cortex.prediction_head);
    assert_eq!(logits.len(), cortex.vocab_size());
}

#[test]
fn prediction_head_pad_or_truncate_on_shrink() {
    let mut cortex = SensoryCortex::new(128, 32);
    let vocab = cortex.prediction_head.ncols();
    for r in 0..96 {
        for c in 0..vocab {
            cortex.prediction_head[[r, c]] = r as f32 * 10.0 + c as f32 * 0.1;
        }
    }
    cortex.resize(96);
    assert_eq!(cortex.prediction_head.dim(), (96, vocab));
    for r in 0..96 {
        for c in 0..vocab {
            assert_eq!(
                cortex.prediction_head[[r, c]],
                r as f32 * 10.0 + c as f32 * 0.1
            );
        }
    }
}

#[test]
fn forward_pass_survives_repeated_shrink_and_regrowth() {
    let mut cortex = SensoryCortex::new(256, 64);
    for next in [200, 150, 100, 64, 87, 256] {
        cortex.resize(next);
        assert_eq!(cortex.d_model, next);
        assert_eq!(cortex.embedding.ncols(), next);
        assert_eq!(cortex.prediction_head.nrows(), next);
        let logits = Array1::<f32>::from_elem(next, 0.1).dot(&cortex.prediction_head);
        assert_eq!(logits.len(), cortex.vocab_size());
        assert!(logits.iter().all(|v| v.is_finite()));
    }
}
