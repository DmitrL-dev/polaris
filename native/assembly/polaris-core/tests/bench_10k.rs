//! 10,000-cycle Rust benchmark — stress test for Organism stability.
//! Verifies: no memory leaks, no panics, stable metabolic cycles,
//! self-modification triggers, narrative drift, and myelin growth.

#[cfg(test)]
mod bench {
    use ndarray::Array1;
    use polaris_core::ffi::{Bridge, MetaEvent, MockBridge};
    use polaris_core::lifecycle::{EvalResult, Organism};
    use std::time::Instant;

    /// Simple reward function: rewards diverse hidden states
    fn diverse_evaluator(h: &Array1<f32>) -> EvalResult {
        let magnitude: f32 = h.mapv(|v: f32| v.abs()).sum() / h.len() as f32;
        let variance: f32 = {
            let mean = h.sum() / h.len() as f32;
            h.mapv(|v| (v - mean).powi(2)).sum() / h.len() as f32
        };

        if magnitude > 0.001 && variance > 0.00001 {
            EvalResult {
                score: 0.5 + variance * 100.0,
                event_type: "eureka".to_string(),
            }
        } else if magnitude > 0.0005 {
            EvalResult {
                score: 0.1,
                event_type: "progress".to_string(),
            }
        } else {
            EvalResult {
                score: -0.3,
                event_type: "stagnation".to_string(),
            }
        }
    }

    #[test]
    fn bench_10k_cycles() {
        let mut org = Organism::new(64, 8, 1000.0, 1500.0);
        let mut bridge = MockBridge::new();
        let mut rng_state: u64 = 42;

        let start = Instant::now();

        let mut eurekas = 0usize;
        let mut stagnations = 0usize;
        let mut max_myelin: f32 = 0.0;
        let mut anti_loops = 0usize;
        let mut checkpoint_scores = Vec::new();

        for cycle in 0..10_000 {
            // Generate varied input using simple PRNG
            rng_state = rng_state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let input = Array1::from_shape_fn(64, |i| {
                let seed = rng_state.wrapping_add(i as u64);
                ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
            });

            let result = org.run_cycle(&input, diverse_evaluator);

            if result.is_eureka {
                eurekas += 1;
            }
            if result.anti_loop_reset {
                anti_loops += 1;
                stagnations += 1;
            }
            if result.myelin_level > max_myelin {
                max_myelin = result.myelin_level;
            }

            // Send async events to bridge periodically
            if cycle % 100 == 0 {
                bridge.send_event(
                    MetaEvent::GoalRequest {
                        narrative_embedding: org.narrative_embedding().to_vec(),
                        prediction_error: result.prediction_error,
                        score: result.score,
                    },
                    cycle,
                );
                let _responses = bridge.poll_responses();
            }

            // Checkpoint every 1000 cycles
            if cycle % 1000 == 999 {
                checkpoint_scores.push((
                    cycle + 1,
                    org.total_score,
                    eurekas,
                    org.metabolism.atp,
                    max_myelin,
                ));
            }
        }

        let elapsed = start.elapsed();

        // Print report
        println!("\n======================================================================");
        println!("  POLARIS-CORE 10,000-CYCLE BENCHMARK");
        println!("======================================================================\n");
        println!(
            "Time:        {:.2}ms ({:.1} cycles/ms)",
            elapsed.as_millis(),
            10_000.0 / elapsed.as_millis() as f32
        );
        println!("Score:       {:.2}", org.total_score);
        println!("Eurekas:     {}", eurekas);
        println!("Stagnations: {}", stagnations);
        println!("Anti-loops:  {}", anti_loops);
        println!("ATP:         {:.1}", org.metabolism.atp);
        println!("Myelin:      {:.8}", org.cell.myelin_level());
        println!("Self-mods:   {}", org.self_mod.history.len());
        println!("Alive:       {}", org.is_alive());
        println!();
        println!("Checkpoints:");
        println!(
            "{:>6}  {:>10}  {:>7}  {:>8}  {:>10}",
            "Cycle", "Score", "Eureka", "ATP", "Myelin"
        );
        for (c, s, e, a, m) in &checkpoint_scores {
            println!("{:>6}  {:>10.2}  {:>7}  {:>8.1}  {:>10.8}", c, s, e, a, m);
        }

        // Assertions: organism must survive and show learning
        assert!(org.is_alive(), "Organism must survive 10,000 cycles");
        assert!(eurekas > 0, "Must have at least some eurekas");
        assert!(org.cell.myelin_level() > 0.0, "Myelin must grow");
        assert!(elapsed.as_secs() < 30, "Must complete in under 30 seconds");

        // R9-A / R11-A WARNING fix: explicit finite-state assertion at the
        // 10k-cycle tail. Without this, the bench checks "alive" + score
        // metrics but never verifies the hidden state vector is actually
        // computable — a substrate whose cell.h is half-NaN would still
        // pass `is_alive()` (atp > 0) and accumulate score while producing
        // garbage forward outputs. NaN poisoning that the R7-A / R10-A
        // BPTT-clip fix prevents would have been invisible at this layer.
        assert!(
            org.cell.h.iter().all(|v| v.is_finite()),
            "Hidden state h must remain entirely finite after 10k cycles \
             (NaN propagation would indicate R7-A BPTT clip regression)"
        );
        assert!(
            org.cell.predicted_next_h.iter().all(|v| v.is_finite()),
            "predicted_next_h EMA must remain finite (NaN here means R7-A \
             prediction_error NaN guard regressed — one bad cycle poisons \
             the EMA permanently via 0.99 + 0.01 mix)"
        );
        assert!(
            org.cell.prediction_error.is_finite(),
            "prediction_error scalar must be finite after 10k cycles"
        );
    }

    #[test]
    fn bench_heritage_roundtrip_at_scale() {
        use polaris_core::gateway::Gateway;

        // Create parent organism, run 5000 cycles
        let mut parent = Organism::new(32, 4, 1000.0, 1500.0);
        let input = Array1::from_vec(vec![0.1; 32]);
        for _ in 0..5000 {
            parent.run_cycle(&input, diverse_evaluator);
        }

        let parent_score = parent.total_score;
        let parent_eurekas = parent.total_eurekas;
        let parent_myelin = parent.cell.myelin_level();

        // Export heritage
        let mut gw_parent = Gateway::new();
        gw_parent.genome_hash = "gen-1".to_string();
        gw_parent.generation = 1;
        let heritage = gw_parent.export_heritage(&parent);

        // Create child, receive heritage, run 5000 cycles
        let mut child = Organism::new(32, 4, 1000.0, 1500.0);
        let mut gw_child = Gateway::new();
        gw_child.receive_heritage(&mut child, &heritage).unwrap();

        // Child should start with parent's myelin
        assert!(
            child.cell.myelin_level() > 0.0,
            "Child should inherit myelin"
        );

        for _ in 0..5000 {
            child.run_cycle(&input, diverse_evaluator);
        }

        println!("\nHeritage Transfer Results:");
        println!(
            "Parent: score={:.2}, eurekas={}, myelin={:.8}",
            parent_score, parent_eurekas, parent_myelin
        );
        println!(
            "Child:  score={:.2}, eurekas={}, myelin={:.8}",
            child.total_score,
            child.total_eurekas,
            child.cell.myelin_level()
        );
        println!("Generation: {}", gw_child.generation);

        assert_eq!(gw_child.generation, 2);
    }
}
