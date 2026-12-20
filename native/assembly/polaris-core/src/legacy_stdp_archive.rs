//! Frozen legacy wire data. This module has no learning or runtime API.
//!
//! The enclosing Organism keeps this slot under the historical `stdp_engine`
//! name. Delegate directly to Option so no wrapper enters the wire format.

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::VecDeque;

#[derive(Clone, Default)]
pub(crate) struct LegacyStdpArchive {
    payload: Option<LegacyStdpPayloadV1>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(rename = "StdpEngine")]
struct LegacyStdpPayloadV1 {
    d_model: usize,
    spike_threshold: f32,
    window_cycles: usize,
    a_plus: f32,
    a_minus: f32,
    tau_plus: f32,
    tau_minus: f32,
    recent_spikes: VecDeque<LegacySpikeEventV1>,
    pending_delta: Vec<((usize, usize), f32)>,
    events_processed: u64,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(rename = "SpikeEvent")]
struct LegacySpikeEventV1 {
    cycle: usize,
    neuron_idx: usize,
    magnitude: f32,
}

impl Serialize for LegacyStdpArchive {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.payload.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for LegacyStdpArchive {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let payload = Option::<LegacyStdpPayloadV1>::deserialize(deserializer)?;
        Ok(Self { payload })
    }
}
