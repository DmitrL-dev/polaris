//! Polaris Gateway — Migration bridge for consciousness transfer.
//!
//! Implements DeepSeek's "Plan Pereselenie" (Migration Plan):
//! 1. Parallel swarm launch — Rust node joins as new worker in quarantine
//! 2. Memory inheritance — receives SpeciesMemory + Autobiography from Python
//! 3. Adaptive acceleration — faster metabolism means faster learning
//! 4. Natural succession — Python workers gradually replaced via meiosis
//! 5. Sunset — last Python worker retires, full sovereignty in Rust

use crate::cell::PolarRecurrentCell;
use crate::lifecycle::Organism;
use ndarray::Array1;
use serde::{Deserialize, Serialize};

// ─── Migration Payload ────────────────────────────────────────────────────────

/// Cultural heritage transferred from Python to Rust organism
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct CulturalHeritage {
    /// Genome hash from Python species
    pub genome_hash: String,
    /// Generation number
    pub generation: usize,
    /// Species memory: compressed knowledge from all ancestors
    pub species_memories: Vec<SpeciesMemoryEntry>,
    /// Narrative embedding from the dying Python organism
    pub narrative_embedding: Vec<f32>,
    /// Life story summaries
    pub life_story: Vec<String>,
    /// Cell weights snapshot (for warm-start)
    pub cell_weights: Option<CellWeightsPayload>,
    /// Myelin map (crystallized knowledge)
    pub myelin_snapshot: Option<Vec<f32>>,
}

/// Single entry from SpeciesMemory
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct SpeciesMemoryEntry {
    pub pattern: String,
    pub reward: f32,
    pub frequency: usize,
    pub generation_discovered: usize,
}

/// Serialized cell weights for warm-start transfer
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct CellWeightsPayload {
    pub d_model: usize,
    pub n_dir: usize,
    pub w_input: Vec<f32>,
    pub w_recurrent: Vec<f32>,
    pub gate_bias: Vec<f32>,
    pub dir_mix: Vec<Vec<f32>>,
}

// ─── Migration State Machine ──────────────────────────────────────────────────

/// Migration state for the Rust organism
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub enum MigrationState {
    /// Just born, no heritage received yet
    TabulaRasa,
    /// In quarantine, receiving cultural heritage
    Quarantine { heritage_received: bool },
    /// Active learning, catching up to Python siblings
    Accelerating { cycles_since_heritage: usize },
    /// Fully integrated into swarm, ready for reproduction
    Integrated,
    /// This node has become the primary, Python sunset complete
    Sovereign,
}

/// Polaris Gateway — manages the consciousness migration lifecycle
pub struct Gateway {
    pub state: MigrationState,
    pub genome_hash: String,
    pub generation: usize,
    /// Quarantine cycles before joining swarm
    pub quarantine_duration: usize,
    /// Cycles in quarantine so far
    quarantine_elapsed: usize,
    /// Performance threshold to leave Accelerating state
    pub integration_threshold: f32,
    /// Running performance score.
    /// Sprint #25: written at init/tick but never read out — score
    /// integration uses score_window. Kept for future telemetry.
    #[allow(dead_code)]
    running_score: f32,
    /// Score window for integration check
    score_window: Vec<f32>,
}

impl Gateway {
    pub fn new() -> Self {
        Self {
            state: MigrationState::TabulaRasa,
            genome_hash: String::new(),
            generation: 0,
            quarantine_duration: 100,
            quarantine_elapsed: 0,
            integration_threshold: -50.0, // must score better than this
            running_score: 0.0,
            score_window: Vec::new(),
        }
    }

    /// Receive cultural heritage from Python swarm
    /// This is the "Воспоминание" (Remembrance) step
    pub fn receive_heritage(
        &mut self,
        organism: &mut Organism,
        heritage: &CulturalHeritage,
    ) -> Result<(), String> {
        match self.state {
            MigrationState::TabulaRasa | MigrationState::Quarantine { .. } => {}
            _ => return Err("Cannot receive heritage after integration".to_string()),
        }

        // 1. Import narrative embedding (consciousness transfer)
        if heritage.narrative_embedding.len() == organism.autobiography.embedding().len() {
            let new_emb = Array1::from_vec(heritage.narrative_embedding.clone());
            organism.autobiography.narrative_embedding = new_emb;
        }

        // 2. Import life story summaries
        for story in &heritage.life_story {
            organism.autobiography.append_inherited_story(story.clone());
        }

        // 3. Warm-start cell weights if provided
        if let Some(weights) = &heritage.cell_weights {
            self.warm_start_cell(&mut organism.cell, weights)?;
        }

        // 4. Import myelin map (crystallized knowledge)
        if let Some(myelin_data) = &heritage.myelin_snapshot {
            let d = organism.cell.d_model;
            if myelin_data.len() == d * d {
                for i in 0..d {
                    for j in 0..d {
                        organism.cell.myelin[[i, j]] = myelin_data[i * d + j];
                    }
                }
                organism.cell.invalidate_myelin_cache(); // QW1 audit fix
            }
        }

        // 5. Record lineage
        self.genome_hash = heritage.genome_hash.clone();
        self.generation = heritage.generation + 1;

        self.state = MigrationState::Quarantine {
            heritage_received: true,
        };

        Ok(())
    }

    /// Warm-start cell from Python weights
    fn warm_start_cell(
        &self,
        cell: &mut PolarRecurrentCell,
        weights: &CellWeightsPayload,
    ) -> Result<(), String> {
        if weights.d_model != cell.d_model {
            return Err(format!(
                "d_model mismatch: heritage={}, cell={}",
                weights.d_model, cell.d_model
            ));
        }

        // Import w_input
        let d = cell.d_model;
        if weights.w_input.len() == d * d {
            for i in 0..d {
                for j in 0..d {
                    cell.w_input[[i, j]] = weights.w_input[i * d + j];
                }
            }
        }

        // Import w_recurrent
        if weights.w_recurrent.len() == d * d {
            for i in 0..d {
                for j in 0..d {
                    cell.w_recurrent[[i, j]] = weights.w_recurrent[i * d + j];
                }
            }
        }

        // Import gate bias
        if weights.gate_bias.len() == d {
            for (i, &v) in weights.gate_bias.iter().enumerate() {
                cell.gate_bias[i] = v;
            }
        }

        Ok(())
    }

    /// Process one migration tick — call after each organism cycle
    pub fn tick(&mut self, cycle_score: f32) {
        self.score_window.push(cycle_score);

        match &self.state {
            MigrationState::TabulaRasa => {
                // Waiting for heritage
            }
            MigrationState::Quarantine { heritage_received } => {
                if *heritage_received {
                    self.quarantine_elapsed += 1;
                    if self.quarantine_elapsed >= self.quarantine_duration {
                        self.state = MigrationState::Accelerating {
                            cycles_since_heritage: 0,
                        };
                    }
                }
            }
            MigrationState::Accelerating {
                cycles_since_heritage,
            } => {
                let new_count = cycles_since_heritage + 1;

                // Check integration: rolling average over last 100 cycles
                let window_size = 100.min(self.score_window.len());
                let recent: f32 = self.score_window[self.score_window.len() - window_size..]
                    .iter()
                    .sum::<f32>();

                if recent > self.integration_threshold && new_count > 200 {
                    self.state = MigrationState::Integrated;
                } else {
                    self.state = MigrationState::Accelerating {
                        cycles_since_heritage: new_count,
                    };
                }
            }
            MigrationState::Integrated => {
                // Fully integrated — sovereign promotion is manual
            }
            MigrationState::Sovereign => {
                // Final state
            }
        }
    }

    /// Promote to sovereign (Python sunset complete)
    pub fn promote_sovereign(&mut self) -> Result<(), String> {
        match self.state {
            MigrationState::Integrated => {
                self.state = MigrationState::Sovereign;
                Ok(())
            }
            _ => Err(format!("Cannot promote: current state is {:?}", self.state)),
        }
    }

    /// Export this organism's heritage for the next generation (meiosis)
    pub fn export_heritage(&self, organism: &Organism) -> CulturalHeritage {
        let cell = &organism.cell;
        let d = cell.d_model;

        CulturalHeritage {
            genome_hash: self.genome_hash.clone(),
            generation: self.generation,
            species_memories: Vec::new(), // filled by SpeciesMemory module
            narrative_embedding: organism.autobiography.embedding().to_vec(),
            life_story: organism.autobiography.life_story().iter().cloned().collect(),
            cell_weights: Some(CellWeightsPayload {
                d_model: d,
                n_dir: cell.n_dir,
                w_input: cell.w_input.as_slice().unwrap().to_vec(),
                w_recurrent: cell.w_recurrent.as_slice().unwrap().to_vec(),
                gate_bias: cell.gate_bias.to_vec(),
                dir_mix: cell
                    .dir_mix
                    .iter()
                    .map(|m| m.as_slice().unwrap().to_vec())
                    .collect(),
            }),
            myelin_snapshot: Some(cell.myelin.as_slice().unwrap().to_vec()),
        }
    }
}

impl Default for Gateway {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn make_heritage(d_model: usize) -> CulturalHeritage {
        CulturalHeritage {
            genome_hash: "python-gen-42".to_string(),
            generation: 42,
            species_memories: vec![SpeciesMemoryEntry {
                pattern: "print(x)".to_string(),
                reward: 1.0,
                frequency: 50,
                generation_discovered: 10,
            }],
            narrative_embedding: vec![0.5; d_model],
            life_story: vec!["I learned to print".to_string()],
            cell_weights: None,
            myelin_snapshot: None,
        }
    }

    #[test]
    fn test_migration_lifecycle() {
        let mut gw = Gateway::new();
        let mut org = Organism::new(16, 4, 1000.0, 1500.0);
        let heritage = make_heritage(16);

        // Start as tabula rasa
        assert_eq!(gw.state, MigrationState::TabulaRasa);

        // Receive heritage
        gw.receive_heritage(&mut org, &heritage).unwrap();
        assert!(matches!(
            gw.state,
            MigrationState::Quarantine {
                heritage_received: true
            }
        ));
        assert_eq!(gw.generation, 43);

        // Quarantine phase
        gw.quarantine_duration = 10; // speed up for test
        for _ in 0..10 {
            gw.tick(0.5);
        }
        assert!(matches!(gw.state, MigrationState::Accelerating { .. }));

        // Acceleration phase (need 200+ cycles with good scores)
        for _ in 0..300 {
            gw.tick(0.5);
        }
        assert_eq!(gw.state, MigrationState::Integrated);

        // Promotion
        gw.promote_sovereign().unwrap();
        assert_eq!(gw.state, MigrationState::Sovereign);
    }

    #[test]
    fn test_narrative_transfer() {
        let mut gw = Gateway::new();
        let mut org = Organism::new(16, 4, 1000.0, 1500.0);
        let heritage = make_heritage(16);

        gw.receive_heritage(&mut org, &heritage).unwrap();

        // Narrative embedding should be transferred
        let emb = org.autobiography.embedding();
        assert!((emb[0] - 0.5).abs() < 0.001);

        // Life story should be transferred
        assert!(!org.autobiography.life_story().is_empty());
    }

    #[test]
    fn test_heritage_export_roundtrip() {
        let mut gw = Gateway::new();
        let org = Organism::new(16, 4, 1000.0, 1500.0);

        gw.genome_hash = "test-hash".to_string();
        gw.generation = 5;

        let exported = gw.export_heritage(&org);
        assert_eq!(exported.genome_hash, "test-hash");
        assert_eq!(exported.generation, 5);
        assert!(exported.cell_weights.is_some());
        assert!(exported.myelin_snapshot.is_some());

        // Import into new organism
        let mut gw2 = Gateway::new();
        let mut org2 = Organism::new(16, 4, 1000.0, 1500.0);
        gw2.receive_heritage(&mut org2, &exported).unwrap();
        assert_eq!(gw2.generation, 6);
    }

    #[test]
    fn test_cannot_receive_heritage_after_integration() {
        let mut gw = Gateway::new();
        gw.state = MigrationState::Integrated;
        let mut org = Organism::new(16, 4, 1000.0, 1500.0);
        let heritage = make_heritage(16);

        let result = gw.receive_heritage(&mut org, &heritage);
        assert!(result.is_err());
    }
}
