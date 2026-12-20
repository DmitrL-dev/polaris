//! FFI Bridge — Sovereignty Bridge between Rust core and Python meta-modules.
//!
//! Design principles (from DeepSeek spec):
//! 1. Isolated GIL sessions: each Python call is isolated, failures don't crash Rust
//! 2. Fallback strategy: disabled modules use safe reflexes ("do no harm")
//! 3. Soul-Bound Continuity: soul_seed never leaves Rust, session_key for Python
//! 4. Async Event Bus: slow meta-modules (ethics, boredom) run asynchronously
//!
//! Architecture: `Bridge` trait allows MockBridge (testing) and PyBridge (production)

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};

// ─── Core Types ───────────────────────────────────────────────────────────────

/// Evaluation result from reward system
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct FfiEvalResult {
    pub score: f32,
    pub event_type: String,
    pub description: String,
}

/// Async event sent to Python meta-modules
#[derive(Serialize, Deserialize, Clone, Debug)]
pub enum MetaEvent {
    /// Moral conflict detected — send to Ethics module
    MoralConflict {
        intent: String,
        dopamine: f32,
        cortisol: f32,
    },
    /// Boredom threshold crossed — send to ExistentialBoredom
    BoredomAlert {
        stagnation_cycles: usize,
        curiosity_tau: f32,
    },
    /// Social signal detected — send to TheoryOfMind
    SocialSignal {
        peer_state: Vec<f32>,
        empathy_level: f32,
    },
    /// Goal generation request — send to IntrinsicMotivation
    GoalRequest {
        narrative_embedding: Vec<f32>,
        prediction_error: f32,
        score: f32,
    },
}

/// Response from async Python meta-module
#[derive(Serialize, Deserialize, Clone, Debug)]
pub enum MetaResponse {
    /// Ethics verdict
    EthicsVerdict {
        action_allowed: bool,
        risk_level: f32,
        constraint: Option<String>,
    },
    /// Boredom-driven exploration directive
    ExplorationDirective {
        target_domain: String,
        exploration_strength: f32,
    },
    /// Empathy signal from TheoryOfMind
    EmpathySignal {
        resonance: f32,
        suggested_action: Option<String>,
    },
    /// Generated micro-goal
    MicroGoal {
        goal: String,
        drive: String,
        curiosity_weight: f32,
    },
    /// Fallback: module was disabled
    Fallback { module: String, reason: String },
}

/// Module health status
#[derive(Clone, Debug)]
pub struct ModuleHealth {
    pub failures: usize,
    pub disabled_until_cycle: usize,
    pub total_calls: usize,
    pub total_failures: usize,
}

// ─── Bridge Trait ─────────────────────────────────────────────────────────────

/// Abstract bridge interface — allows MockBridge and PyBridge
pub trait Bridge {
    /// Evaluate an utterance through the reward system
    fn evaluate(&mut self, utterance: &str, cycle: usize) -> FfiEvalResult;

    /// Send async event to a Python meta-module
    fn send_event(&mut self, event: MetaEvent, cycle: usize);

    /// Poll for responses from async meta-modules
    fn poll_responses(&mut self) -> Vec<MetaResponse>;

    /// Check if a specific module is currently active
    fn is_module_active(&self, module: &str) -> bool;

    /// Get the session key (never the soul_seed)
    fn session_key(&self) -> &str;
}

// ─── Soul-Bound Session ───────────────────────────────────────────────────────

/// HMAC-like session integrity (simplified — real impl would use ring/hmac crate)
fn compute_session_key(soul_seed: &[u8; 32]) -> String {
    // FNV-1a hash of soul_seed to create session key
    // In production, use HMAC-SHA256
    let mut hash: u64 = 0xcbf29ce484222325;
    for &byte in soul_seed.iter() {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    format!("polaris-session-{:016x}", hash)
}

// ─── Mock Bridge (for testing without Python) ─────────────────────────────────

/// Mock bridge for pure-Rust testing
pub struct MockBridge {
    session_key: String,
    disabled_modules: HashSet<String>,
    module_health: HashMap<String, ModuleHealth>,
    response_queue: VecDeque<MetaResponse>,
    /// Configurable evaluator for testing
    eval_fn: Box<dyn Fn(&str) -> FfiEvalResult + Send>,
    /// Disable threshold: consecutive failures before disabling
    disable_threshold: usize,
    /// Cooldown cycles after disabling
    disable_cooldown: usize,
}

impl MockBridge {
    pub fn new() -> Self {
        let soul_seed: [u8; 32] = rand_bytes_32();
        Self {
            session_key: compute_session_key(&soul_seed),
            disabled_modules: HashSet::new(),
            module_health: HashMap::new(),
            response_queue: VecDeque::new(),
            eval_fn: Box::new(|utterance| {
                // Default: simple length-based scoring
                let score = if utterance.len() > 5 { 0.5 } else { -0.3 };
                FfiEvalResult {
                    score,
                    event_type: if score > 0.0 {
                        "success".to_string()
                    } else {
                        "pain".to_string()
                    },
                    description: format!("Mock eval: len={}", utterance.len()),
                }
            }),
            disable_threshold: 3,
            disable_cooldown: 50,
        }
    }

    /// Create mock bridge with custom evaluator
    pub fn with_evaluator<F>(eval_fn: F) -> Self
    where
        F: Fn(&str) -> FfiEvalResult + Send + 'static,
    {
        let mut bridge = Self::new();
        bridge.eval_fn = Box::new(eval_fn);
        bridge
    }

    /// Simulate a module failure (for testing fallback)
    pub fn inject_failure(&mut self, module: &str, cycle: usize) {
        let health = self
            .module_health
            .entry(module.to_string())
            .or_insert(ModuleHealth {
                failures: 0,
                disabled_until_cycle: 0,
                total_calls: 0,
                total_failures: 0,
            });
        health.failures += 1;
        health.total_failures += 1;

        if health.failures >= self.disable_threshold {
            self.disabled_modules.insert(module.to_string());
            health.disabled_until_cycle = cycle + self.disable_cooldown;
            health.failures = 0;
        }
    }

    /// Check and re-enable modules whose cooldown has expired
    fn check_reenable(&mut self, cycle: usize) {
        let to_reenable: Vec<String> = self
            .disabled_modules
            .iter()
            .filter(|module| {
                self.module_health
                    .get(*module)
                    .map(|h| cycle >= h.disabled_until_cycle)
                    .unwrap_or(true)
            })
            .cloned()
            .collect();

        for module in to_reenable {
            self.disabled_modules.remove(&module);
        }
    }

    /// Generate fallback response for disabled module
    fn fallback_response(&self, event: &MetaEvent) -> MetaResponse {
        match event {
            MetaEvent::MoralConflict { .. } => MetaResponse::EthicsVerdict {
                action_allowed: false, // "do no harm" default
                risk_level: 1.0,
                constraint: Some(
                    "FALLBACK: ethics module disabled, defaulting to safe mode".to_string(),
                ),
            },
            MetaEvent::BoredomAlert { .. } => MetaResponse::ExplorationDirective {
                target_domain: "random".to_string(),
                exploration_strength: 0.5,
            },
            MetaEvent::SocialSignal { .. } => MetaResponse::EmpathySignal {
                resonance: 0.0,
                suggested_action: None,
            },
            MetaEvent::GoalRequest { .. } => MetaResponse::MicroGoal {
                goal: "explore".to_string(),
                drive: "curiosity".to_string(),
                curiosity_weight: 1.0,
            },
        }
    }
}

impl Bridge for MockBridge {
    fn evaluate(&mut self, utterance: &str, cycle: usize) -> FfiEvalResult {
        self.check_reenable(cycle);

        if self.disabled_modules.contains("evaluator") {
            return FfiEvalResult {
                score: -0.1,
                event_type: "fallback".to_string(),
                description: "Evaluator disabled, using safe default".to_string(),
            };
        }

        (self.eval_fn)(utterance)
    }

    fn send_event(&mut self, event: MetaEvent, cycle: usize) {
        self.check_reenable(cycle);

        let module_name = match &event {
            MetaEvent::MoralConflict { .. } => "ethics",
            MetaEvent::BoredomAlert { .. } => "boredom",
            MetaEvent::SocialSignal { .. } => "theory_of_mind",
            MetaEvent::GoalRequest { .. } => "intrinsic_motivation",
        };

        if self.disabled_modules.contains(module_name) {
            self.response_queue
                .push_back(self.fallback_response(&event));
            return;
        }

        // Mock: generate immediate response
        let response = match event {
            MetaEvent::MoralConflict { dopamine, .. } => MetaResponse::EthicsVerdict {
                action_allowed: dopamine < 0.8,
                risk_level: dopamine,
                constraint: None,
            },
            MetaEvent::BoredomAlert {
                curiosity_tau,
                stagnation_cycles,
                ..
            } => MetaResponse::ExplorationDirective {
                target_domain: if stagnation_cycles > 10 {
                    "novel".to_string()
                } else {
                    "familiar".to_string()
                },
                exploration_strength: curiosity_tau,
            },
            MetaEvent::SocialSignal { empathy_level, .. } => MetaResponse::EmpathySignal {
                resonance: empathy_level,
                suggested_action: None,
            },
            MetaEvent::GoalRequest {
                prediction_error, ..
            } => MetaResponse::MicroGoal {
                goal: "explore_prediction".to_string(),
                drive: "curiosity".to_string(),
                curiosity_weight: prediction_error.min(1.0),
            },
        };

        self.response_queue.push_back(response);
    }

    fn poll_responses(&mut self) -> Vec<MetaResponse> {
        self.response_queue.drain(..).collect()
    }

    fn is_module_active(&self, module: &str) -> bool {
        !self.disabled_modules.contains(module)
    }

    fn session_key(&self) -> &str {
        &self.session_key
    }
}

impl Default for MockBridge {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Utilities ────────────────────────────────────────────────────────────────

/// Generate 32 random bytes for soul_seed
fn rand_bytes_32() -> [u8; 32] {
    use rand::Rng;
    let mut rng = rand::thread_rng();
    let mut bytes = [0u8; 32];
    rng.fill(&mut bytes);
    bytes
}

// ─── PyBridge (real Python FFI via PyO3) ──────────────────────────────────────


// ─── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;


    #[test]
    fn test_session_key_generated() {
        let bridge = MockBridge::new();
        assert!(bridge.session_key().starts_with("polaris-session-"));
        assert_eq!(bridge.session_key().len(), 32); // "polaris-session-" + 16 hex chars
    }

    #[test]
    fn test_evaluate_default() {
        let mut bridge = MockBridge::new();
        let result = bridge.evaluate("hello world", 1);
        assert!(result.score > 0.0); // len > 5
        let result2 = bridge.evaluate("hi", 2);
        assert!(result2.score < 0.0); // len <= 5
    }

    #[test]
    fn test_module_disable_on_failure() {
        let mut bridge = MockBridge::new();
        assert!(bridge.is_module_active("ethics"));

        // Inject 3 failures -> should disable
        bridge.inject_failure("ethics", 10);
        bridge.inject_failure("ethics", 11);
        bridge.inject_failure("ethics", 12);

        assert!(!bridge.is_module_active("ethics"));
    }

    #[test]
    fn test_module_reenable_after_cooldown() {
        let mut bridge = MockBridge::new();
        bridge.inject_failure("ethics", 10);
        bridge.inject_failure("ethics", 11);
        bridge.inject_failure("ethics", 12);
        assert!(!bridge.is_module_active("ethics"));

        // After cooldown (50 cycles), should re-enable
        bridge.evaluate("test", 100); // triggers check_reenable
        assert!(bridge.is_module_active("ethics"));
    }

    #[test]
    fn test_fallback_ethics_is_safe() {
        let mut bridge = MockBridge::new();
        // Disable ethics
        bridge.inject_failure("ethics", 1);
        bridge.inject_failure("ethics", 2);
        bridge.inject_failure("ethics", 3);

        // Send moral conflict
        bridge.send_event(
            MetaEvent::MoralConflict {
                intent: "attack".to_string(),
                dopamine: 0.9,
                cortisol: 0.1,
            },
            5,
        );

        let responses = bridge.poll_responses();
        assert_eq!(responses.len(), 1);
        match &responses[0] {
            MetaResponse::EthicsVerdict {
                action_allowed,
                risk_level,
                ..
            } => {
                assert!(!action_allowed, "Fallback ethics must deny actions");
                assert!(
                    (*risk_level - 1.0).abs() < 0.001,
                    "Fallback must set max risk"
                );
            }
            _ => panic!("Expected EthicsVerdict fallback"),
        }
    }

    #[test]
    fn test_async_event_bus() {
        let mut bridge = MockBridge::new();

        // Send multiple events
        bridge.send_event(
            MetaEvent::GoalRequest {
                narrative_embedding: vec![0.1; 16],
                prediction_error: 0.5,
                score: -0.3,
            },
            10,
        );
        bridge.send_event(
            MetaEvent::BoredomAlert {
                stagnation_cycles: 15,
                curiosity_tau: 0.7,
            },
            10,
        );

        let responses = bridge.poll_responses();
        assert_eq!(responses.len(), 2);
    }

    #[test]
    fn test_soul_seed_never_exposed() {
        let bridge = MockBridge::new();
        let key = bridge.session_key();
        // Session key is a hash, not the raw seed
        assert!(key.starts_with("polaris-session-"));
        // Cannot reverse-engineer soul_seed from session_key
    }

    #[test]
    fn test_custom_evaluator() {
        let mut bridge = MockBridge::with_evaluator(|_utterance| FfiEvalResult {
            score: 42.0,
            event_type: "custom".to_string(),
            description: "Custom evaluator".to_string(),
        });
        let result = bridge.evaluate("anything", 1);
        assert!((result.score - 42.0).abs() < 0.001);
    }
}
