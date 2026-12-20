//! Private event boundary. Native delivery retains the original JSON and logger.
//! C1 receives already computed values and never constructs that JSON payload.
use super::{log_event, round4};

pub(super) enum AttractorEvent<'a> {
    Seeded { id: u64, name: &'a str, emotional_charge: f32 },
    Evicted { id: u64, name: &'a str, final_strength: f32, activations: u64 },
    ProtectedAtCapacity { refused_id: u64, anchor_drift: f32, sim: f32 },
    Protected { refused_id: u64, seeded_id: u64, anchor_drift: f32, sim: f32 },
    DistortionMilestone { id: u64, name: &'a str, total_distortions: u64, sim: f32, new_strength: f32 },
}

pub(super) trait AttractorObserver {
    fn record(&mut self, cycle: usize, event: AttractorEvent<'_>);
}

pub(super) struct NativeAttractorObserver;

impl AttractorObserver for NativeAttractorObserver {
    fn record(&mut self, cycle: usize, event: AttractorEvent<'_>) {
        match event {
            AttractorEvent::Seeded { id, name, emotional_charge } => log_event(
                cycle, "seeded",
                &serde_json::json!({
                    "id": id,
                    "name": name,
                    "strength": 0.50,
                    "emotional_charge": round4(emotional_charge),
                }),
            ),
            AttractorEvent::Evicted { id, name, final_strength, activations } => log_event(
                cycle, "evicted",
                &serde_json::json!({
                    "id": id,
                    "name": name,
                    "final_strength": round4(final_strength),
                    "activations": activations,
                }),
            ),
            AttractorEvent::ProtectedAtCapacity { refused_id, anchor_drift, sim } => log_event(
                cycle, "identity_protected_at_capacity",
                &serde_json::json!({
                    "refused_id": refused_id,
                    "anchor_drift": round4(anchor_drift),
                    "sim": round4(sim),
                }),
            ),
            AttractorEvent::Protected { refused_id, seeded_id, anchor_drift, sim } => log_event(
                cycle, "identity_protected",
                &serde_json::json!({
                    "refused_id": refused_id,
                    "seeded_id": seeded_id,
                    "anchor_drift": round4(anchor_drift),
                    "sim": round4(sim),
                }),
            ),
            AttractorEvent::DistortionMilestone { id, name, total_distortions, sim, new_strength } => log_event(
                cycle, "distortion_milestone",
                &serde_json::json!({
                    "id": id,
                    "name": name,
                    "total_distortions": total_distortions,
                    "sim": round4(sim),
                    "new_strength": round4(new_strength),
                }),
            ),
        }
    }
}
