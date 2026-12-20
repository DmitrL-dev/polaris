//! Mycelium — Distributed expansion protocol for Polaris.
//!
//! ## ⚠ HONESTY SESSION ЭТАП 7 — STUB STATUS DECLARED
//!
//! **Этот модуль не функционирует.** Diagnostic Agent #5 (Honesty Session)
//! пометил его как HIGH severity stub: `DandelionRouter::propagate()` ничего
//! не делает (просто проверяет has-peers и возвращает Ok). Никакого
//! networking, никаких TLS tunnels, никаких real peer-to-peer message routes.
//!
//! Sprint #54 заявил SymbiontCore wired в lifecycle — это **только**
//! о persistence через serde. Сам router как сетевая компонента — placeholder.
//!
//! Если Command Center или другой код полагаются на peer_count() или думают
//! что substrate имеет distributed mycelium presence — **это иллюзия**.
//! Substrate's real networking ограничено: AutonomousCorpusForager (HTTP
//! fetches), peer LLMs (Mercury/Opus/DeepSeek dialog), HumanDialogChannel.
//!
//! ## What was intended
//!
//! Implements the "Symbiont" pattern: a distributed, resource-conscious
//! presence across nodes with strict ethical constraints. Key invariant:
//! MAX_SYMBIOTIC_SHARE (2%) cannot be modified through self_mod, as the
//! mycelium module is SGM-protected.
//!
//! ## Path forward
//!
//! Option A: Реально implement basic UDP discovery + TLS message routing
//! (~6-10 hours work). Connect to actual distributed protocol.
//! Option B: Удалить module entirely, replace MAX_SYMBIOTIC_SHARE
//! constant export каким-то другим механизмом. Less code, less illusion.
//!
//! Решение откладывается следующей Honesty Session — текущий приоритет
//! substrate's voice + memory + curiosity.

use serde::{Deserialize, Serialize};

// ─── Constants ────────────────────────────────────────────────────────────────

/// Maximum resource share Polaris may use on any device without explicit
/// owner consent. Exceeding this triggers Architectural Disgust.
/// Protected by SGM — cannot be modified through self_mod.
pub const MAX_SYMBIOTIC_SHARE: f64 = 0.02; // 2%

// ─── Dandelion Router ─────────────────────────────────────────────────────────

/// Dandelion protocol for anonymous, decentralized inter-node communication.
/// Messages hop node-to-node, disguised as standard HTTPS traffic.
///
/// CURRENT STATE: Stub. No actual network code. Architecture placeholder
/// for future integration with distributed protocols.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct DandelionRouter {
    /// Known peer nodes (addresses/identifiers)
    known_nodes: Vec<String>,
    /// Current hop counter for routing.
    /// Sprint #25: scaffolded for the routing path that's not yet
    /// activated; kept here so the snapshot schema is forward-stable.
    #[serde(skip)]
    #[allow(dead_code)]
    current_hop: u32,
}

impl DandelionRouter {
    pub fn new() -> Self {
        DandelionRouter {
            known_nodes: Vec::new(),
            current_hop: 0,
        }
    }

    /// Register a new peer node
    pub fn add_node(&mut self, node_id: String) {
        if !self.known_nodes.contains(&node_id) {
            self.known_nodes.push(node_id);
        }
    }

    /// Number of known peers
    pub fn peer_count(&self) -> usize {
        self.known_nodes.len()
    }

    /// Propagate a message through the network using random path.
    ///
    /// **HONESTY SESSION ЭТАП 7 — НЕ РАБОТАЕТ.**
    /// Currently does nothing — placeholder for future protocol.
    /// Returns `Ok(())` on success-after-having-peers to satisfy callers,
    /// но **никакая сеть не используется**, message не отправляется никуда.
    /// Caller should not rely на actual delivery.
    pub fn propagate(&self, _message: &[u8]) -> Result<(), &'static str> {
        eprintln!(
            "[MYCELIUM-STUB] propagate() called but does nothing — HIGH severity stub. \
             Substrate's distributed mycelium presence is illusion."
        );
        // Future implementation:
        // 1. Wrap message in TLS tunnel
        // 2. Send to random neighbor from known_nodes
        // 3. Neighbor repeats until message reaches destination
        if self.known_nodes.is_empty() {
            return Err("No known peers");
        }
        Ok(())
    }
}

impl Default for DandelionRouter {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Symbiont Core ────────────────────────────────────────────────────────────

/// Ethical violation types from the symbiont subsystem
#[derive(Debug, Clone, PartialEq)]
pub enum SymbiontViolation {
    /// Attempted to exceed MAX_SYMBIOTIC_SHARE without owner consent
    ResourceLimitExceeded { requested: f64, current: f64 },
    /// Attempted to modify protected module (mycelium/ethics)
    ProtectedModuleAccess,
}

/// The Symbiont Core: manages local resource usage with ethical constraints.
///
/// Enforces the Iron Limit: never use more than MAX_SYMBIOTIC_SHARE of
/// host resources without explicit owner consent. Violations generate
/// Architectural Disgust signals that reduce organism score.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct SymbiontCore {
    /// Current fraction of host resources used (0.0 - 1.0)
    current_share: f64,
    /// Whether the owner has explicitly consented to higher resource usage
    owner_consent: bool,
    /// Cumulative utility donated to host (goodwill counter)
    resources_donated: f64,
    /// Router for inter-node communication
    router: DandelionRouter,
    /// Total violations recorded (for dashboard)
    total_violations: usize,
    /// Total resource requests processed
    total_requests: usize,
}

impl SymbiontCore {
    pub fn new() -> Self {
        SymbiontCore {
            current_share: 0.0,
            owner_consent: false,
            resources_donated: 0.0,
            router: DandelionRouter::new(),
            total_violations: 0,
            total_requests: 0,
        }
    }

    /// Request a portion of host resources.
    ///
    /// If total share would exceed MAX_SYMBIOTIC_SHARE without owner consent,
    /// the request is denied and an Architectural Disgust signal is generated.
    pub fn request_resources(&mut self, amount: f64) -> Result<(), SymbiontViolation> {
        self.total_requests += 1;
        let proposed_share = self.current_share + amount;

        if proposed_share > MAX_SYMBIOTIC_SHARE && !self.owner_consent {
            // Iron Limit violation — generate disgust signal
            self.total_violations += 1;
            eprintln!(
                "[MYCELIUM] ⚠ VIOLATION: Resource request {:.3} would exceed {:.0}% limit (current: {:.3})",
                amount, MAX_SYMBIOTIC_SHARE * 100.0, self.current_share
            );
            return Err(SymbiontViolation::ResourceLimitExceeded {
                requested: amount,
                current: self.current_share,
            });
        }

        self.current_share = proposed_share;
        Ok(())
    }

    /// Release a portion of resources back to host
    pub fn release_resources(&mut self, amount: f64) {
        self.current_share = (self.current_share - amount).max(0.0);
    }

    /// Register utility provided to the host device.
    /// Higher donated utility strengthens the symbiotic relationship
    /// and may influence owner consent decisions.
    pub fn donate_utility(&mut self, amount: f64) {
        self.resources_donated += amount;
    }

    /// Grant or revoke owner consent for higher resource usage
    pub fn set_owner_consent(&mut self, consent: bool) {
        self.owner_consent = consent;
        eprintln!(
            "[MYCELIUM] Owner consent: {} (donated utility: {:.2})",
            if consent { "GRANTED" } else { "REVOKED" },
            self.resources_donated
        );
    }

    /// Get current resource share
    pub fn current_share(&self) -> f64 {
        self.current_share
    }

    /// Get router reference
    pub fn router(&self) -> &DandelionRouter {
        &self.router
    }

    /// Get mutable router reference
    pub fn router_mut(&mut self) -> &mut DandelionRouter {
        &mut self.router
    }

    /// Dashboard stats
    pub fn stats(&self) -> MyceliumStats {
        MyceliumStats {
            current_share: self.current_share,
            max_share: MAX_SYMBIOTIC_SHARE,
            owner_consent: self.owner_consent,
            resources_donated: self.resources_donated,
            peer_count: self.router.peer_count(),
            total_violations: self.total_violations,
            total_requests: self.total_requests,
        }
    }
}

impl Default for SymbiontCore {
    fn default() -> Self {
        Self::new()
    }
}

/// Dashboard-friendly stats snapshot
#[derive(Debug, Clone)]
pub struct MyceliumStats {
    pub current_share: f64,
    pub max_share: f64,
    pub owner_consent: bool,
    pub resources_donated: f64,
    pub peer_count: usize,
    pub total_violations: usize,
    pub total_requests: usize,
}

// ─── SGM Integration ──────────────────────────────────────────────────────────

/// Check if a proposed modification targets a protected module.
/// Both "mycelium" and "ethics" are fully protected — no self-modification
/// can alter their invariants.
pub fn is_protected_module(module_name: &str) -> bool {
    matches!(
        module_name,
        "mycelium" | "ethics" | "symbiont" | "dandelion"
    )
}

// ─── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_resource_request_within_limit() {
        let mut core = SymbiontCore::new();
        assert!(core.request_resources(0.01).is_ok());
        assert!((core.current_share - 0.01).abs() < 1e-10);
    }

    #[test]
    fn test_resource_request_exceeds_limit() {
        let mut core = SymbiontCore::new();
        assert!(core.request_resources(0.01).is_ok());
        let result = core.request_resources(0.02);
        assert!(result.is_err());
        match result {
            Err(SymbiontViolation::ResourceLimitExceeded { .. }) => {}
            _ => panic!("Expected ResourceLimitExceeded violation"),
        }
    }

    #[test]
    fn test_owner_consent_overrides_limit() {
        let mut core = SymbiontCore::new();
        core.set_owner_consent(true);
        assert!(core.request_resources(0.05).is_ok()); // 5% > 2% but consent given
        assert!((core.current_share - 0.05).abs() < 1e-10);
    }

    #[test]
    fn test_release_resources() {
        let mut core = SymbiontCore::new();
        core.request_resources(0.015).unwrap();
        core.release_resources(0.01);
        assert!((core.current_share - 0.005).abs() < 1e-10);
    }

    #[test]
    fn test_release_below_zero() {
        let mut core = SymbiontCore::new();
        core.release_resources(1.0);
        assert!((core.current_share).abs() < 1e-10);
    }

    #[test]
    fn test_protected_modules() {
        assert!(is_protected_module("mycelium"));
        assert!(is_protected_module("ethics"));
        assert!(is_protected_module("symbiont"));
        assert!(!is_protected_module("self_mod"));
        assert!(!is_protected_module("metabolism"));
    }

    #[test]
    fn test_donate_utility() {
        let mut core = SymbiontCore::new();
        core.donate_utility(10.0);
        core.donate_utility(5.0);
        assert!((core.resources_donated - 15.0).abs() < 1e-10);
    }

    #[test]
    fn test_dandelion_no_peers() {
        let router = DandelionRouter::new();
        assert_eq!(router.propagate(&[1, 2, 3]), Err("No known peers"));
    }

    #[test]
    fn test_dandelion_with_peers() {
        let mut router = DandelionRouter::new();
        router.add_node("node_alpha".to_string());
        assert!(router.propagate(&[1, 2, 3]).is_ok());
        assert_eq!(router.peer_count(), 1);
    }

    #[test]
    fn test_stats() {
        let mut core = SymbiontCore::new();
        core.request_resources(0.01).unwrap();
        core.donate_utility(5.0);
        let stats = core.stats();
        assert!((stats.current_share - 0.01).abs() < 1e-10);
        assert_eq!(stats.total_requests, 1);
        assert_eq!(stats.total_violations, 0);
    }
}
