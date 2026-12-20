//! # Topology Self-Awareness — Liquid Glass Module 1
//!
//! Substrate knows its current shape. Foundation for all Liquid Glass work.
//! Periodic audits record the live topology; ShapeManifest answers the
//! architect-visible "what am I right now?" query.
//!
//! Sprint #LG-1 (12 May 2026) — Part of the DIP «Жидкое Стекло» sprint set.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// Single topology change event, written to the growth_history ring.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct TopologyEvent {
    pub cycle: usize,
    /// "grow" | "shrink" | "hibernate" | "wake"
    pub event_type: String,
    pub size_before: usize,
    pub size_after: usize,
    pub reason: String,
}

/// Snapshot of current substrate topology (architect-readable).
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ShapeManifest {
    pub current_d_model: usize,
    pub original_d_model: usize,
    /// Ratio current / original — >1.0 = grown, <1.0 = shrunk.
    pub size_ratio: f32,
    pub active_modules: usize,
    pub hibernated_modules: Vec<String>,
    pub total_events: usize,
    pub recurrent_connections: u64,
    pub last_audit_cycle: usize,
}

/// Substrate topology observer — tracks current shape, growth history,
/// active/hibernated module counts and recurrent connection count.
#[derive(Serialize, Deserialize, Clone)]
pub struct TopologySelfAwareness {
    pub current_d_model: usize,
    pub original_d_model: usize,
    /// Ring buffer capped at 200 events to keep serde payload small.
    pub growth_history: VecDeque<TopologyEvent>,
    pub active_modules_count: usize,
    pub hibernated_modules: Vec<String>,
    /// Counts of non-zero elements in w_recurrent (recomputed on audit).
    pub recurrent_connections: u64,
    pub last_audit_cycle: usize,
    pub audit_interval: usize,
    /// Running total of all recorded events (never resets).
    pub total_events: usize,
}

impl Default for TopologySelfAwareness {
    fn default() -> Self {
        Self::new(256)
    }
}

impl TopologySelfAwareness {
    pub fn new(d_model: usize) -> Self {
        Self {
            current_d_model: d_model,
            original_d_model: d_model,
            growth_history: VecDeque::with_capacity(200),
            active_modules_count: 1,
            hibernated_modules: Vec::new(),
            recurrent_connections: (d_model * d_model) as u64,
            last_audit_cycle: 0,
            audit_interval: 5000,
            total_events: 0,
        }
    }

    /// Periodic audit — snapshots current substrate topology from the live cell.
    ///
    /// Called every `audit_interval` cycles from lifecycle.rs run_cycle.
    pub fn audit(&mut self, cycle: usize, cell: &crate::cell::PolarRecurrentCell) {
        // Update mirrored d_model in case cell grew via HAP
        let old_d = self.current_d_model;
        self.current_d_model = cell.d_model;

        // Count non-zero elements in w_recurrent as proxy for connection density.
        // |w_ij| > 1e-6 is considered an active synapse.
        let conn = cell.w_recurrent.iter().filter(|&&v| v.abs() > 1e-6).count() as u64;
        self.recurrent_connections = conn;

        // If d_model changed since last audit, record a grow/shrink event.
        if old_d != cell.d_model && old_d > 0 {
            let etype = if cell.d_model > old_d {
                "grow"
            } else {
                "shrink"
            };
            self.record_event(
                cycle,
                etype,
                old_d,
                cell.d_model,
                format!(
                    "detected by topology audit (prev={} now={})",
                    old_d, cell.d_model
                ),
            );
        }

        self.last_audit_cycle = cycle;
    }

    /// Record an explicit topology event (called by DynamicShrink, HAP, etc.).
    pub fn record_event(
        &mut self,
        cycle: usize,
        event_type: &str,
        size_before: usize,
        size_after: usize,
        reason: String,
    ) {
        self.total_events += 1;
        self.growth_history.push_back(TopologyEvent {
            cycle,
            event_type: event_type.to_string(),
            size_before,
            size_after,
            reason,
        });
        // Cap ring at 200 entries
        if self.growth_history.len() > 200 {
            self.growth_history.pop_front();
        }
        // Keep current_d_model in sync for grow/shrink events
        match event_type {
            "grow" | "shrink" => self.current_d_model = size_after,
            _ => {}
        }
    }

    /// Architect-visible manifest of current substrate shape.
    pub fn current_shape_manifest(&self) -> ShapeManifest {
        let size_ratio = if self.original_d_model > 0 {
            self.current_d_model as f32 / self.original_d_model as f32
        } else {
            1.0
        };
        ShapeManifest {
            current_d_model: self.current_d_model,
            original_d_model: self.original_d_model,
            size_ratio,
            active_modules: self.active_modules_count,
            hibernated_modules: self.hibernated_modules.clone(),
            total_events: self.total_events,
            recurrent_connections: self.recurrent_connections,
            last_audit_cycle: self.last_audit_cycle,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_cell(d: usize) -> crate::cell::PolarRecurrentCell {
        crate::cell::PolarRecurrentCell::new(d, 2)
    }

    #[test]
    fn test_new_default() {
        let tsa = TopologySelfAwareness::new(128);
        assert_eq!(tsa.current_d_model, 128);
        assert_eq!(tsa.original_d_model, 128);
        assert_eq!(tsa.total_events, 0);
    }

    #[test]
    fn test_audit_updates_connections() {
        let mut tsa = TopologySelfAwareness::new(16);
        let cell = make_cell(16);
        tsa.audit(100, &cell);
        assert_eq!(tsa.last_audit_cycle, 100);
        // Connection count must be <= d*d
        assert!(tsa.recurrent_connections <= (16 * 16) as u64);
    }

    #[test]
    fn test_record_event_caps_at_200() {
        let mut tsa = TopologySelfAwareness::new(64);
        for i in 0..250 {
            tsa.record_event(i, "grow", 64, 65, "test".to_string());
        }
        assert!(tsa.growth_history.len() <= 200);
        assert_eq!(tsa.total_events, 250);
    }

    #[test]
    fn test_shape_manifest_ratio() {
        let mut tsa = TopologySelfAwareness::new(100);
        tsa.current_d_model = 110;
        let m = tsa.current_shape_manifest();
        assert!((m.size_ratio - 1.1).abs() < 1e-4);
    }
}
