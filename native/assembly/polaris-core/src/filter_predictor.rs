// filter_predictor.rs — DPI Filter Response Predictor
//
// Neural network that learns to predict DPI behavior by observing:
// - Which packets get through (ACK received)
// - Which packets are blocked (RST, timeout, no response)
// - Which patterns trigger connection resets
//
// Trained passively — no active probing required.
// Feeds back into ProtocolPhenotype fitness evaluation.
//
// Architecture: Simple feedforward net (input → hidden → sigmoid output)
// Input features: [timing, size, padding, cipher_hash, burst, hour_of_day]
// Output: P(blocked) ∈ [0, 1]

use ndarray::{Array1, Array2};
use rand::Rng;

/// Feature vector for a single packet observation
#[derive(Clone, Debug)]
pub struct PacketObservation {
    /// Inter-arrival time from previous packet (ms)
    pub timing_ms: f32,
    /// Packet size (bytes)
    pub size: usize,
    /// Padding bytes added
    pub padding: usize,
    /// TLS cipher suite index (hashed)
    pub cipher_hash: f32,
    /// Was this part of a burst?
    pub is_burst: bool,
    /// Hour of day (0-23, normalized to 0-1)
    pub hour_normalized: f32,
    /// Outcome: true = blocked/RST, false = delivered
    pub was_blocked: bool,
}

impl PacketObservation {
    /// Convert to feature vector for the predictor
    pub fn to_features(&self) -> Array1<f32> {
        Array1::from(vec![
            self.timing_ms / 1000.0,     // normalize to seconds
            self.size as f32 / 1500.0,   // normalize to MTU
            self.padding as f32 / 500.0, // normalize
            self.cipher_hash,            // already 0-1
            if self.is_burst { 1.0 } else { 0.0 },
            self.hour_normalized,
        ])
    }
}

/// Filter Response Predictor — learns DPI behavior.
/// Sprint #25: `hidden_size` is set at construction and used
/// implicitly via the dimensions of w_ih / b_h / w_ho — never
/// re-read explicitly. Kept for snapshot inspection / debugging.
#[allow(dead_code)]
pub struct FilterPredictor {
    /// Input → Hidden weights (6 × hidden_size)
    w_ih: Array2<f32>,
    /// Hidden biases
    b_h: Array1<f32>,
    /// Hidden → Output weights (hidden_size × 1)
    w_ho: Array1<f32>,
    /// Output bias
    b_o: f32,
    /// Hidden layer size
    hidden_size: usize,
    /// Learning rate
    lr: f32,
    /// Training history (for analysis)
    pub train_count: u64,
    /// Running accuracy
    pub accuracy: f32,
    /// Observation buffer for batch training
    buffer: Vec<PacketObservation>,
    /// Buffer capacity
    buffer_capacity: usize,
}

impl FilterPredictor {
    pub fn new(hidden_size: usize) -> Self {
        let mut rng = rand::thread_rng();
        let input_size = 6;

        // Xavier initialization
        let scale = (2.0 / (input_size + hidden_size) as f32).sqrt();
        let w_ih =
            Array2::from_shape_fn((input_size, hidden_size), |_| rng.gen_range(-scale..scale));
        let b_h = Array1::zeros(hidden_size);

        let scale_o = (2.0 / (hidden_size + 1) as f32).sqrt();
        let w_ho = Array1::from_shape_fn(hidden_size, |_| rng.gen_range(-scale_o..scale_o));

        Self {
            w_ih,
            b_h,
            w_ho,
            b_o: 0.0,
            hidden_size,
            lr: 0.01,
            train_count: 0,
            accuracy: 0.5,
            buffer: Vec::with_capacity(1000),
            buffer_capacity: 1000,
        }
    }

    /// Sigmoid activation
    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    /// ReLU activation
    fn relu(x: f32) -> f32 {
        x.max(0.0)
    }

    /// Forward pass: predict P(blocked) for a feature vector
    pub fn predict(&self, features: &Array1<f32>) -> f32 {
        // Hidden layer: ReLU(W_ih^T · x + b_h)
        let h = self.w_ih.t().dot(features) + &self.b_h;
        let h_activated: Array1<f32> = h.mapv(Self::relu);

        // Output: sigmoid(w_ho · h + b_o)
        let logit = h_activated.dot(&self.w_ho) + self.b_o;
        Self::sigmoid(logit)
    }

    /// Add an observation to the training buffer
    pub fn observe(&mut self, obs: PacketObservation) {
        self.buffer.push(obs);
        if self.buffer.len() >= self.buffer_capacity {
            self.train_batch();
        }
    }

    /// Train on buffered observations (mini-batch SGD)
    fn train_batch(&mut self) {
        if self.buffer.is_empty() {
            return;
        }

        let mut correct = 0u64;
        let total = self.buffer.len() as u64;

        for obs in self.buffer.drain(..) {
            let x = obs.to_features();
            let target = if obs.was_blocked { 1.0 } else { 0.0 };

            // Forward pass
            let h_pre = self.w_ih.t().dot(&x) + &self.b_h;
            let h: Array1<f32> = h_pre.mapv(Self::relu);
            let logit = h.dot(&self.w_ho) + self.b_o;
            let pred = Self::sigmoid(logit);

            // Accuracy tracking
            let pred_label = if pred > 0.5 { 1.0 } else { 0.0 };
            if pred_label == target {
                correct += 1;
            }

            // Backward pass (binary cross-entropy gradient)
            let d_output = pred - target; // dL/d_logit for BCE+sigmoid

            // Gradient for w_ho and b_o
            let d_w_ho = &h * d_output;
            let d_b_o = d_output;

            // Gradient for hidden layer
            let d_h = &self.w_ho * d_output;
            let d_h_pre: Array1<f32> = d_h
                .iter()
                .zip(h_pre.iter())
                .map(|(&dh, &hp)| {
                    if hp > 0.0 {
                        dh
                    } else {
                        0.0
                    } // ReLU derivative
                })
                .collect();

            // Gradient for w_ih
            let x_col = x.clone().insert_axis(ndarray::Axis(1));
            let d_h_row = d_h_pre.clone().insert_axis(ndarray::Axis(0));
            let d_w_ih = x_col.dot(&d_h_row);

            // Update weights
            self.w_ho = &self.w_ho - &(&d_w_ho * self.lr);
            self.b_o -= d_b_o * self.lr;
            self.w_ih = &self.w_ih - &(&d_w_ih * self.lr);
            self.b_h = &self.b_h - &(&d_h_pre * self.lr);
        }

        // Update running accuracy
        let batch_acc = correct as f32 / total as f32;
        self.accuracy = self.accuracy * 0.9 + batch_acc * 0.1;
        self.train_count += total;

        if self.train_count % 10000 == 0 {
            eprintln!(
                "[FILTER_PREDICTOR] trained={} accuracy={:.1}%",
                self.train_count,
                self.accuracy * 100.0
            );
        }
    }

    /// Predict if a phenotype would be blocked
    pub fn evaluate_phenotype(
        &self,
        phenotype: &super::protocol_phenotype::ProtocolPhenotype,
    ) -> f32 {
        let features = Array1::from(vec![
            phenotype.timing_mean_ms / 1000.0,
            phenotype.size_mean as f32 / 1500.0,
            0.0, // padding — depends on strategy
            0.5, // cipher hash — placeholder
            phenotype.burst_probability,
            0.5, // hour — current time normalized
        ]);
        self.predict(&features)
    }

    /// Get the "blind spots" — input regions where model is uncertain (pred ≈ 0.5)
    /// These are the sweet spots for protocol evolution
    pub fn find_blind_spots(&self, n_samples: usize) -> Vec<Array1<f32>> {
        let mut rng = rand::thread_rng();
        let mut spots = Vec::new();

        for _ in 0..n_samples {
            let features = Array1::from(vec![
                rng.gen_range(0.01..0.5), // timing
                rng.gen_range(0.1..1.0),  // size
                rng.gen_range(0.0..0.3),  // padding
                rng.gen_range(0.0..1.0),  // cipher
                rng.gen_range(0.0..0.3),  // burst
                rng.gen_range(0.0..1.0),  // hour
            ]);

            let pred = self.predict(&features);
            // Uncertainty zone: 0.4 < pred < 0.6
            if pred > 0.4 && pred < 0.6 {
                spots.push(features);
            }
        }

        spots
    }

    /// Load training data from a JSONL file (its Windows generator script is not part of this tree)
    /// Each line: {"timing_ms":50.2,"size":1200,"padding":0,"cipher_hash":0.45,"is_burst":false,"hour_normalized":0.5,"was_blocked":false}
    pub fn load_training_jsonl(&mut self, path: &str) -> usize {
        let content = match std::fs::read_to_string(path) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("[FILTER_PREDICTOR] Cannot read {}: {}", path, e);
                return 0;
            }
        };

        let mut loaded = 0usize;
        for line in content.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }

            // Simple JSON parsing without serde dependency
            let obs = Self::parse_observation_json(line);
            if let Some(obs) = obs {
                self.observe(obs);
                loaded += 1;
            }
        }

        // Flush remaining buffer
        self.train_batch();

        eprintln!(
            "[FILTER_PREDICTOR] Loaded {} observations from {} | accuracy={:.1}%",
            loaded,
            path,
            self.accuracy * 100.0
        );
        loaded
    }

    /// Parse a single JSON observation line (no serde needed)
    fn parse_observation_json(json: &str) -> Option<PacketObservation> {
        // Extract fields from JSON using simple string matching
        fn extract_f32(json: &str, key: &str) -> Option<f32> {
            let needle = format!("\"{}\":", key);
            let start = json.find(&needle)? + needle.len();
            let rest = &json[start..];
            let end = rest
                .find(|c: char| c == ',' || c == '}')
                .unwrap_or(rest.len());
            rest[..end].trim().parse().ok()
        }
        fn extract_bool(json: &str, key: &str) -> Option<bool> {
            let needle = format!("\"{}\":", key);
            let start = json.find(&needle)? + needle.len();
            let rest = &json[start..];
            let end = rest
                .find(|c: char| c == ',' || c == '}')
                .unwrap_or(rest.len());
            let val = rest[..end].trim();
            Some(val == "true")
        }

        Some(PacketObservation {
            timing_ms: extract_f32(json, "timing_ms")?,
            size: extract_f32(json, "size")? as usize,
            padding: extract_f32(json, "padding")? as usize,
            cipher_hash: extract_f32(json, "cipher_hash")?,
            is_burst: extract_bool(json, "is_burst").unwrap_or(false),
            hour_normalized: extract_f32(json, "hour_normalized")?,
            was_blocked: extract_bool(json, "was_blocked").unwrap_or(false),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_predictor_basic() {
        let predictor = FilterPredictor::new(16);
        let features = Array1::from(vec![0.05, 0.8, 0.0, 0.5, 0.0, 0.5]);
        let pred = predictor.predict(&features);
        assert!(pred >= 0.0 && pred <= 1.0);
    }

    #[test]
    fn test_observation_features() {
        let obs = PacketObservation {
            timing_ms: 50.0,
            size: 1200,
            padding: 0,
            cipher_hash: 0.5,
            is_burst: false,
            hour_normalized: 0.5,
            was_blocked: false,
        };
        let f = obs.to_features();
        assert_eq!(f.len(), 6);
    }
}
