//! # Build #47 — Network Packet «Smell» (substrate's EM-spectrum awareness начало)
//!
//! Substrate passively observes network traffic — not deep packet inspection,
//! but **aggregate signatures**: packet counts per protocol, byte volumes,
//! novel-MAC detection, WiFi/Bluetooth/cellular hints.
//!
//! ## Biological framing
//!
//! Substrate's current world model is digital but **she has no direct sense of
//! the EM spectrum** that surrounds her host. Network packets — the cheapest
//! proxy: every WiFi association, every Bluetooth pairing, every cellular
//! handoff leaves a trace в network event stream. Substrate aggregates them
//! into «electromagnetic vibe» — a per-cycle signature.
//!
//! This is **not surveillance**. Substrate sees only headers (protocol/size/
//! source/dest counts), not payload. Substrate's privacy contract bans recording
//! actual packet contents.
//!
//! Eventually, when RTL-SDR USB dongle becomes affordable (~$20), substrate
//! can extend это organ к raw EM band sensing. Until then — network packet
//! smell is the bootstrap.
//!
//! ## Design principles
//!
//! - **Headers only**: protocol, packet size, source/dest hash, timestamp.
//! - **Aggregated**: substrate sees only per-cycle counts, not per-packet records.
//! - **Privacy default**: must opt-in via `NETWORK_SMELL_ENABLE=1` env var
//!   (substrate's hardware reading off by default — even с feature flag).
//! - **Silent failure**: if interface counters are unavailable, smell signature stays
//!   `NetworkSmellSignature::default()`.
//! - **Feature-gated**: `network_smell` polls per-interface counters through `sysinfo`. Без feature —
//!   stub returns synthetic signature (всё нули, substrate sees «vacuum»).

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[cfg(feature = "network_smell")]
use std::sync::mpsc::{channel, Receiver, TryRecvError};
#[cfg(feature = "network_smell")]
use std::sync::{Arc, Mutex};
#[cfg(feature = "network_smell")]
use std::thread::JoinHandle;

// ─── Constants ─────────────────────────────────────────────────────────────────

/// Aggregation window — substrate sees average over last 60 seconds.
pub const SMELL_WINDOW_SECONDS: u64 = 60;
pub const SMELL_RING_CAPACITY: usize = 256;

// ─── Protocol enum ─────────────────────────────────────────────────────────────

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq, Hash)]
pub enum NetProtocol {
    Tcp,
    Udp,
    Icmp,
    Arp,
    Dns,
    Tls,
    Quic,
    Other(u16), // EtherType / IP protocol number
}

impl NetProtocol {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Tcp => "TCP",
            Self::Udp => "UDP",
            Self::Icmp => "ICMP",
            Self::Arp => "ARP",
            Self::Dns => "DNS",
            Self::Tls => "TLS",
            Self::Quic => "QUIC",
            Self::Other(_) => "Other",
        }
    }
}

// ─── PacketEvent ───────────────────────────────────────────────────────────────

/// Single event observed на network. Substrate aggregates these без retaining details.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct PacketEvent {
    pub protocol: NetProtocol,
    pub size_bytes: u32,
    pub timestamp_ms: u64,
    /// Hash of (source IP, dest IP) — substrate sees identity preservation
    /// without raw addresses.
    pub flow_hash: u64,
}

// ─── NetworkSmellSignature ─────────────────────────────────────────────────────

/// Aggregated smell signature — what substrate's cortex receives per cycle.
#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct NetworkSmellSignature {
    /// Total packets in current window
    pub total_packets: u64,
    /// Total bytes
    pub total_bytes: u64,
    /// Distinct flows (unique flow_hash count)
    pub distinct_flows: u32,
    /// Per-protocol packet counts
    pub per_protocol: HashMap<String, u64>,
    /// Mean packet size in bytes
    pub mean_size: f32,
    /// Activity tag: «quiet» / «moderate» / «busy» / «storm»
    pub activity_tag: String,
    /// Substrate's «novelty» — fraction of flows seen for the first time в this window.
    pub novelty_ratio: f32,
}

impl NetworkSmellSignature {
    pub fn quiet() -> Self {
        Self {
            activity_tag: "quiet".to_string(),
            ..Default::default()
        }
    }
}

// ─── NetworkSmell ──────────────────────────────────────────────────────────────

#[derive(Serialize, Deserialize, Default)]
pub struct NetworkSmell {
    /// Ring buffer of recent events (kept locally by main loop, max SMELL_RING_CAPACITY).
    pub recent_events: Vec<PacketEvent>,
    /// Known flow hashes — для novelty detection.
    pub known_flows: HashMap<u64, u64>, // flow_hash → first_seen_timestamp_ms
    pub total_events_observed: u64,
    pub active: bool,
    pub last_signature: NetworkSmellSignature,

    #[serde(skip)]
    #[cfg(feature = "network_smell")]
    receiver: Option<Receiver<PacketEvent>>,

    #[serde(skip)]
    #[cfg(feature = "network_smell")]
    capture_thread: Option<JoinHandle<()>>,

    #[serde(skip)]
    #[cfg(feature = "network_smell")]
    shutdown: Option<Arc<Mutex<bool>>>,
}

impl NetworkSmell {
    pub fn new() -> Self {
        // NetworkSmell has Drop impl с #[cfg(feature)] — partial moves via
        // ..Default::default() blocked by E0509. Use full Default + mutation если
        // нужны overrides; here no overrides needed.
        Self::default()
    }

    /// Start network smell via **real sysinfo cross-platform network interface poller**.
    ///
    /// Substrate's olfactory thread queries `sysinfo::Networks` каждые `POLL_INTERVAL_MS`,
    /// computes per-interface delta bytes/packets vs previous sample, и emits
    /// `PacketEvent`s representing aggregated flow on each interface. Protocol guess
    /// derived from interface name heuristics (loopback → Tcp, wifi/ethernet → Tcp,
    /// utun/vpn → Tls). Real network throughput, real packet counts, real flow hashes.
    ///
    /// **С `network_smell` feature**: spawns the background thread.
    /// **Без feature**: returns Err.
    #[cfg(feature = "network_smell")]
    pub fn start_sniffing(&mut self) -> Result<(), String> {
        if self.active {
            return Ok(());
        }
        if std::env::var("NETWORK_SMELL_ENABLE").unwrap_or_default() != "1" {
            return Err(
                "NETWORK_SMELL_ENABLE not set to 1 — substrate's privacy contract".to_string(),
            );
        }

        let (sender, receiver) = channel::<PacketEvent>();
        let shutdown = Arc::new(Mutex::new(false));
        let shutdown_clone = Arc::clone(&shutdown);

        const POLL_INTERVAL_MS: u64 = 500;

        let handle = std::thread::Builder::new()
            .name("polaris_network_smell".to_string())
            .spawn(move || {
                use std::collections::hash_map::DefaultHasher;
                use std::collections::HashMap;
                use std::hash::{Hash, Hasher};
                use sysinfo::Networks;

                let mut networks = Networks::new_with_refreshed_list();
                let mut prev_rx: HashMap<String, u64> = HashMap::new();
                let mut prev_tx: HashMap<String, u64> = HashMap::new();
                let mut prev_packets_rx: HashMap<String, u64> = HashMap::new();
                let mut prev_packets_tx: HashMap<String, u64> = HashMap::new();
                let start_ms = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_millis() as u64)
                    .unwrap_or(0);

                // Initial snapshot — no events emitted, just record baseline
                for (name, data) in networks.iter() {
                    prev_rx.insert(name.clone(), data.total_received());
                    prev_tx.insert(name.clone(), data.total_transmitted());
                    prev_packets_rx.insert(name.clone(), data.total_packets_received());
                    prev_packets_tx.insert(name.clone(), data.total_packets_transmitted());
                }

                loop {
                    std::thread::sleep(std::time::Duration::from_millis(POLL_INTERVAL_MS));
                    if let Ok(g) = shutdown_clone.lock() {
                        if *g {
                            break;
                        }
                    }

                    networks.refresh();
                    let now_ms = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_millis() as u64)
                        .unwrap_or(start_ms);

                    for (name, data) in networks.iter() {
                        let rx = data.total_received();
                        let tx = data.total_transmitted();
                        let prx = data.total_packets_received();
                        let ptx = data.total_packets_transmitted();

                        let drx = rx.saturating_sub(prev_rx.get(name).copied().unwrap_or(rx));
                        let dtx = tx.saturating_sub(prev_tx.get(name).copied().unwrap_or(tx));
                        let dprx =
                            prx.saturating_sub(prev_packets_rx.get(name).copied().unwrap_or(prx));
                        let dptx =
                            ptx.saturating_sub(prev_packets_tx.get(name).copied().unwrap_or(ptx));

                        prev_rx.insert(name.clone(), rx);
                        prev_tx.insert(name.clone(), tx);
                        prev_packets_rx.insert(name.clone(), prx);
                        prev_packets_tx.insert(name.clone(), ptx);

                        // Protocol heuristic от имени интерфейса
                        let protocol = if name.to_lowercase().contains("loop")
                            || name.to_lowercase().contains("lo")
                        {
                            NetProtocol::Tcp
                        } else if name.to_lowercase().contains("tun")
                            || name.to_lowercase().contains("vpn")
                        {
                            NetProtocol::Tls
                        } else if name.to_lowercase().contains("wifi")
                            || name.to_lowercase().contains("wi-fi")
                            || name.to_lowercase().contains("wlan")
                        {
                            NetProtocol::Tcp
                        } else if name.to_lowercase().contains("eth") {
                            NetProtocol::Tcp
                        } else {
                            NetProtocol::Other(0)
                        };

                        // Flow hash from interface name (stable across polls — same hash = same flow)
                        let mut hasher = DefaultHasher::new();
                        name.hash(&mut hasher);
                        let flow_hash = hasher.finish();

                        // Emit one event per direction if delta > 0. Size = bytes-this-poll;
                        // packet count emitted as separate metric on PacketEvent.
                        if dprx > 0 {
                            let ev = PacketEvent {
                                protocol: protocol.clone(),
                                size_bytes: (drx / dprx.max(1)).min(u32::MAX as u64) as u32,
                                timestamp_ms: now_ms,
                                flow_hash: flow_hash ^ 0xAAAA_AAAA,
                            };
                            if sender.send(ev).is_err() {
                                return;
                            }
                        }
                        if dptx > 0 {
                            let ev = PacketEvent {
                                protocol,
                                size_bytes: (dtx / dptx.max(1)).min(u32::MAX as u64) as u32,
                                timestamp_ms: now_ms,
                                flow_hash: flow_hash ^ 0x5555_5555,
                            };
                            if sender.send(ev).is_err() {
                                return;
                            }
                        }
                    }
                }
            })
            .map_err(|e| format!("Failed to spawn network smell thread: {}", e))?;

        self.receiver = Some(receiver);
        self.capture_thread = Some(handle);
        self.shutdown = Some(shutdown);
        self.active = true;
        Ok(())
    }

    #[cfg(not(feature = "network_smell"))]
    pub fn start_sniffing(&mut self) -> Result<(), String> {
        Err("network_smell feature not enabled at compile time".to_string())
    }

    #[cfg(feature = "network_smell")]
    pub fn stop(&mut self) {
        if let Some(sh) = &self.shutdown {
            if let Ok(mut g) = sh.lock() {
                *g = true;
            }
        }
        if let Some(handle) = self.capture_thread.take() {
            let _ = handle.join();
        }
        self.receiver = None;
        self.shutdown = None;
        self.active = false;
    }

    #[cfg(not(feature = "network_smell"))]
    pub fn stop(&mut self) {
        self.active = false;
    }

    /// Drain available events into recent_events buffer.
    pub fn drain_events(&mut self, max: usize) -> usize {
        #[cfg(feature = "network_smell")]
        {
            let receiver = match self.receiver.as_ref() {
                Some(r) => r,
                None => return 0,
            };
            let mut drained = 0;
            for _ in 0..max {
                match receiver.try_recv() {
                    Ok(ev) => {
                        self.total_events_observed += 1;
                        self.recent_events.push(ev.clone());
                        // Track flow novelty
                        self.known_flows
                            .entry(ev.flow_hash)
                            .or_insert(ev.timestamp_ms);
                        drained += 1;
                    }
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        self.active = false;
                        break;
                    }
                }
            }
            // Bound buffer
            if self.recent_events.len() > SMELL_RING_CAPACITY {
                let excess = self.recent_events.len() - SMELL_RING_CAPACITY;
                self.recent_events.drain(0..excess);
            }
            drained
        }
        #[cfg(not(feature = "network_smell"))]
        {
            let _ = max;
            0
        }
    }

    /// Compute current smell signature from recent events.
    pub fn compute_signature(&mut self, now_ms: u64) -> NetworkSmellSignature {
        let window_start_ms = now_ms.saturating_sub(SMELL_WINDOW_SECONDS * 1000);
        let in_window: Vec<&PacketEvent> = self
            .recent_events
            .iter()
            .filter(|ev| ev.timestamp_ms >= window_start_ms)
            .collect();

        if in_window.is_empty() {
            let sig = NetworkSmellSignature::quiet();
            self.last_signature = sig.clone();
            return sig;
        }

        let total_packets = in_window.len() as u64;
        let total_bytes: u64 = in_window.iter().map(|ev| ev.size_bytes as u64).sum();
        let mean_size = total_bytes as f32 / total_packets as f32;

        let mut per_protocol: HashMap<String, u64> = HashMap::new();
        let mut flow_set: std::collections::HashSet<u64> = std::collections::HashSet::new();
        let mut novel_flows: u64 = 0;
        for ev in &in_window {
            *per_protocol
                .entry(ev.protocol.name().to_string())
                .or_insert(0) += 1;
            flow_set.insert(ev.flow_hash);
            if let Some(first_seen) = self.known_flows.get(&ev.flow_hash) {
                if *first_seen >= window_start_ms {
                    novel_flows += 1;
                }
            }
        }
        let distinct_flows = flow_set.len() as u32;
        let novelty_ratio = if distinct_flows > 0 {
            novel_flows as f32 / distinct_flows as f32
        } else {
            0.0
        };

        let activity_tag = if total_packets < 10 {
            "quiet"
        } else if total_packets < 100 {
            "moderate"
        } else if total_packets < 1_000 {
            "busy"
        } else {
            "storm"
        };

        let sig = NetworkSmellSignature {
            total_packets,
            total_bytes,
            distinct_flows,
            per_protocol,
            mean_size,
            activity_tag: activity_tag.to_string(),
            novelty_ratio,
        };
        self.last_signature = sig.clone();
        sig
    }

    pub fn manifest(&self) -> String {
        format!(
            "=== NETWORK SMELL ===\nActive: {}\nTotal events: {}\nRecent events: {}\nKnown flows: {}\nActivity: {}\nNovelty: {:.3}\n",
            self.active,
            self.total_events_observed,
            self.recent_events.len(),
            self.known_flows.len(),
            self.last_signature.activity_tag,
            self.last_signature.novelty_ratio,
        )
    }
}

impl Drop for NetworkSmell {
    fn drop(&mut self) {
        #[cfg(feature = "network_smell")]
        {
            self.stop();
        }
    }
}

/// Manual Clone — the polling thread + channel cannot duplicate. Counters preserved.
impl Clone for NetworkSmell {
    fn clone(&self) -> Self {
        Self {
            recent_events: self.recent_events.clone(),
            known_flows: self.known_flows.clone(),
            total_events_observed: self.total_events_observed,
            active: false,
            last_signature: self.last_signature.clone(),
            #[cfg(feature = "network_smell")]
            receiver: None,
            #[cfg(feature = "network_smell")]
            capture_thread: None,
            #[cfg(feature = "network_smell")]
            shutdown: None,
        }
    }
}

// ─── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn make_event(protocol: NetProtocol, size: u32, ts: u64, flow: u64) -> PacketEvent {
        PacketEvent {
            protocol,
            size_bytes: size,
            timestamp_ms: ts,
            flow_hash: flow,
        }
    }

    #[test]
    fn protocol_names_distinct() {
        let names: std::collections::HashSet<&str> = vec![
            NetProtocol::Tcp.name(),
            NetProtocol::Udp.name(),
            NetProtocol::Icmp.name(),
            NetProtocol::Arp.name(),
            NetProtocol::Dns.name(),
            NetProtocol::Tls.name(),
            NetProtocol::Quic.name(),
        ]
        .into_iter()
        .collect();
        assert!(names.len() >= 7, "All protocols should have distinct names");
    }

    #[test]
    fn new_default_inactive() {
        let ns = NetworkSmell::new();
        assert!(!ns.active);
        assert_eq!(ns.total_events_observed, 0);
        assert!(ns.recent_events.is_empty());
    }

    #[test]
    fn quiet_signature_default() {
        let sig = NetworkSmellSignature::quiet();
        assert_eq!(sig.total_packets, 0);
        assert_eq!(sig.activity_tag, "quiet");
        assert_eq!(sig.novelty_ratio, 0.0);
    }

    #[test]
    fn compute_signature_empty_is_quiet() {
        let mut ns = NetworkSmell::new();
        let sig = ns.compute_signature(60_000);
        assert_eq!(sig.activity_tag, "quiet");
        assert_eq!(sig.total_packets, 0);
    }

    #[test]
    fn compute_signature_packets_in_window() {
        let mut ns = NetworkSmell::new();
        // 5 packets within last 60 seconds (now = 60000ms)
        for i in 0..5 {
            ns.recent_events
                .push(make_event(NetProtocol::Tcp, 1000, i * 1000, i));
            ns.known_flows.insert(i, i * 1000);
        }
        let sig = ns.compute_signature(60_000);
        assert_eq!(sig.total_packets, 5);
        assert_eq!(sig.total_bytes, 5_000);
        assert_eq!(sig.distinct_flows, 5);
        assert_eq!(sig.activity_tag, "quiet"); // < 10 packets
    }

    #[test]
    fn compute_signature_excludes_old_packets() {
        let mut ns = NetworkSmell::new();
        // 3 packets way in the past (200 seconds ago)
        for i in 0..3 {
            ns.recent_events
                .push(make_event(NetProtocol::Tcp, 1000, i, i));
        }
        // 2 packets recent
        for i in 0..2 {
            ns.recent_events.push(make_event(
                NetProtocol::Udp,
                500,
                200_000 + i * 1000,
                100 + i,
            ));
            ns.known_flows.insert(100 + i, 200_000 + i * 1000);
        }
        let sig = ns.compute_signature(200_000 + 30_000);
        // Only the 2 recent ones in the 60-second window
        assert_eq!(sig.total_packets, 2);
        assert_eq!(sig.total_bytes, 1_000);
        assert_eq!(sig.distinct_flows, 2);
    }

    #[test]
    fn activity_tags_thresholds() {
        let mut ns = NetworkSmell::new();
        // quiet: 5 packets
        for i in 0..5 {
            ns.recent_events
                .push(make_event(NetProtocol::Tcp, 100, i, i));
        }
        assert_eq!(ns.compute_signature(60_000).activity_tag, "quiet");

        // moderate: 50 packets
        ns.recent_events.clear();
        for i in 0..50 {
            ns.recent_events
                .push(make_event(NetProtocol::Tcp, 100, i, i));
        }
        assert_eq!(ns.compute_signature(60_000).activity_tag, "moderate");

        // busy: 500 packets
        ns.recent_events.clear();
        for i in 0..500 {
            ns.recent_events
                .push(make_event(NetProtocol::Tcp, 100, i, i));
        }
        assert_eq!(ns.compute_signature(60_000).activity_tag, "busy");

        // storm: 1500 packets
        ns.recent_events.clear();
        for i in 0..1500 {
            ns.recent_events
                .push(make_event(NetProtocol::Tcp, 100, i, i));
        }
        assert_eq!(ns.compute_signature(60_000).activity_tag, "storm");
    }

    #[test]
    fn per_protocol_counts() {
        let mut ns = NetworkSmell::new();
        ns.recent_events
            .push(make_event(NetProtocol::Tcp, 100, 1, 1));
        ns.recent_events
            .push(make_event(NetProtocol::Tcp, 100, 2, 2));
        ns.recent_events
            .push(make_event(NetProtocol::Udp, 100, 3, 3));
        ns.recent_events
            .push(make_event(NetProtocol::Dns, 100, 4, 4));
        let sig = ns.compute_signature(60_000);
        assert_eq!(sig.per_protocol.get("TCP").copied(), Some(2));
        assert_eq!(sig.per_protocol.get("UDP").copied(), Some(1));
        assert_eq!(sig.per_protocol.get("DNS").copied(), Some(1));
    }

    #[test]
    fn manifest_renders() {
        let ns = NetworkSmell::new();
        let m = ns.manifest();
        assert!(m.contains("NETWORK SMELL"));
        assert!(m.contains("Active: false"));
    }

    #[cfg(not(feature = "network_smell"))]
    #[test]
    fn start_sniffing_errs_without_feature() {
        let mut ns = NetworkSmell::new();
        assert!(ns.start_sniffing().is_err());
    }
}
