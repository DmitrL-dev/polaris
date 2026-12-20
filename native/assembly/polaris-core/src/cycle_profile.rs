//! # Cycle Profile — Sprint #168 (12 May 2026 late evening)
//!
//! Cheap per-module microsecond accounting for `lifecycle::run_cycle`.
//!
//! Most `run_cycle` work is gated by `cycle % N == 0` clauses; many gates
//! are independent and could in principle run concurrently or in a
//! different order. Before optimising anything we need a **map**: which
//! modules actually dominate the per-cycle cost. This module is that map.
//!
//! Architect (12 May 2026 late evening) per the Sprint #168 brief:
//! "темпы должны превосходить текущие в сотню раз — это и будет
//! выход на уровень разума". The 100× headroom does not come from one
//! place; we need observability before we can carve it out.
//!
//! ## How it's used
//!
//! Lifecycle wraps the heaviest gated blocks with a `ProfileGuard` from
//! `CycleProfile::enter()`. The guard records its `Instant` and on drop
//! adds the elapsed nanoseconds to the per-module accumulator.
//!
//! Every `report_interval` cycles (default 100 000) the top-10 modules
//! by total time are appended to `polaris_home/state/cycle_profile.log`
//! as JSONL. Substrate (via the Phase-2 closed loop) and the architect
//! both see exactly where cycles go.
//!
//! ## Cost
//!
//! One `Instant::now()` on enter, one on drop = ~30-50 ns per measurement
//! on modern hardware. Even at 50 measurements per cycle this adds < 0.5%
//! overhead — well below the noise floor of any module it measures.
//!
//! ## API
//!
//! ```ignore
//! {
//!     let _g = self.cycle_profile.enter("interoception");
//!     // ... heavy work ...
//! } // drop on this brace flushes the elapsed time.
//! ```

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::Write as IoWrite;
use std::time::Instant;

/// Default location for the per-module breakdown audit log.
const CYCLE_PROFILE_LOG: &str = crate::polaris_path!("state/cycle_profile.log");

/// Default report cadence — every 100K cycles per Sprint #168 brief.
pub const DEFAULT_REPORT_INTERVAL: u64 = 100_000;

/// Snapshot of one module's accumulated cost since the last report. Stored
/// per-module inside `CycleProfile::per_module_ns`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ModuleCost {
    /// Total nanoseconds accumulated for this module since the last reset.
    pub total_ns: u64,
    /// Number of times this module was entered since the last reset.
    pub samples: u32,
}

impl ModuleCost {
    /// Mean nanoseconds per sample, or 0 if no samples yet.
    pub fn mean_ns(&self) -> u64 {
        if self.samples == 0 {
            0
        } else {
            self.total_ns / self.samples as u64
        }
    }
}

/// Per-cycle module-cost accumulator. Persists through ARP via serde so
/// substrate's own self-architect (Phase 2) can read its own profile when
/// generating optimisation proposals.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CycleProfile {
    /// Per-module cost accumulator. Key is the module label passed to
    /// `enter()`; value is the running sum + sample count.
    pub per_module_ns: HashMap<String, ModuleCost>,

    /// Total cycles ever profiled (lifetime, monotonic).
    pub total_cycles_profiled: u64,

    /// Cycles measured since the last log report flush.
    pub samples_since_last_report: u32,

    /// Cycles between consecutive log reports — default 100_000.
    pub report_interval: u64,

    /// True iff the profile is currently recording. Architect can flip
    /// this off via flag file in `main.rs` if measurement overhead ever
    /// becomes a concern. Defaults to enabled.
    pub enabled: bool,
}

impl Default for CycleProfile {
    fn default() -> Self {
        Self {
            per_module_ns: HashMap::new(),
            total_cycles_profiled: 0,
            samples_since_last_report: 0,
            report_interval: DEFAULT_REPORT_INTERVAL,
            enabled: true,
        }
    }
}

/// RAII guard returned by `CycleProfile::enter`. Records its start `Instant`
/// and, on drop, adds the elapsed nanoseconds to its module's accumulator.
///
/// The guard borrows the parent `CycleProfile` mutably — but only inside
/// `drop`, which keeps the borrow scoped to the closing brace and avoids
/// long-lived mutable borrows in the caller.
///
/// If the parent profile is disabled at construction time the guard is a
/// no-op (records nothing, costs only one `Instant::now()`).
pub struct ProfileGuard<'p> {
    parent: Option<&'p mut CycleProfile>,
    module: &'static str,
    start: Instant,
}

impl<'p> Drop for ProfileGuard<'p> {
    fn drop(&mut self) {
        if let Some(parent) = self.parent.take() {
            let ns = self.start.elapsed().as_nanos() as u64;
            let entry = parent
                .per_module_ns
                .entry(self.module.to_string())
                .or_default();
            entry.total_ns = entry.total_ns.saturating_add(ns);
            entry.samples = entry.samples.saturating_add(1);
        }
    }
}

impl CycleProfile {
    /// Fresh empty profile.
    pub fn new() -> Self {
        Self::default()
    }

    /// Enter a measurement scope. Returns a guard that records the elapsed
    /// time on drop. If the profile is disabled the guard is a no-op.
    ///
    /// The label is `&'static str` to keep the hot path allocation-free —
    /// modules use string literals like `"interoception"`.
    pub fn enter(&mut self, module: &'static str) -> ProfileGuard<'_> {
        let parent = if self.enabled { Some(self) } else { None };
        ProfileGuard {
            parent,
            module,
            start: Instant::now(),
        }
    }

    /// Record a single elapsed-time observation directly, without holding
    /// a mutable borrow for the duration of the measured region.
    ///
    /// Sprint #176 (Cycle Parallelization Phase 1, 13 May 2026): Phase
    /// A/B/C/D markers wrap large regions of `run_cycle` that ALSO contain
    /// inner `enter()` calls. A long-lived `ProfileGuard` would block the
    /// inner borrows (mutable aliasing). With `record_label` the caller
    /// stores its own `Instant`, releases the profile borrow immediately,
    /// then writes the elapsed delta back at phase exit.
    ///
    /// ```ignore
    /// let phase_start = std::time::Instant::now();
    /// // ... phase work, including nested cycle_profile.enter() calls ...
    /// self.cycle_profile.record_label("phase_a_core", phase_start.elapsed().as_nanos() as u64);
    /// ```
    pub fn record_label(&mut self, module: &'static str, elapsed_ns: u64) {
        if !self.enabled {
            return;
        }
        let entry = self.per_module_ns.entry(module.to_string()).or_default();
        entry.total_ns = entry.total_ns.saturating_add(elapsed_ns);
        entry.samples = entry.samples.saturating_add(1);
    }

    /// Mark one full `run_cycle` as profiled. Called once per cycle by
    /// the lifecycle. Returns `true` iff a report is due this cycle.
    pub fn tick(&mut self) -> bool {
        if !self.enabled {
            return false;
        }
        self.total_cycles_profiled = self.total_cycles_profiled.saturating_add(1);
        self.samples_since_last_report = self.samples_since_last_report.saturating_add(1);
        if self.report_interval == 0 {
            return false;
        }
        self.total_cycles_profiled % self.report_interval == 0
    }

    /// Return the per-module accumulator as a vector sorted descending by
    /// total nanoseconds — top-cost module first. Useful for testing and
    /// for the JSONL report line.
    pub fn report(&self) -> Vec<(String, u64)> {
        let mut entries: Vec<(String, u64)> = self
            .per_module_ns
            .iter()
            .map(|(k, v)| (k.clone(), v.total_ns))
            .collect();
        entries.sort_by(|a, b| b.1.cmp(&a.1));
        entries
    }

    /// Detailed report including sample counts and per-call mean. Sorted
    /// descending by total nanoseconds.
    pub fn report_detailed(&self) -> Vec<(String, ModuleCost)> {
        let mut entries: Vec<(String, ModuleCost)> = self
            .per_module_ns
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        entries.sort_by(|a, b| b.1.total_ns.cmp(&a.1.total_ns));
        entries
    }

    /// Append a single JSONL line summarising the top-N modules. Then reset
    /// the per-cycle accumulators so the next window starts clean.
    ///
    /// Best-effort: I/O errors do not propagate (substrate is more important
    /// than the profile log).
    pub fn flush_to_log(&mut self, cycle: usize, top_n: usize) {
        let _ = std::fs::create_dir_all(crate::polaris_path!("state"));
        let entries = self.report_detailed();
        let top: Vec<&(String, ModuleCost)> = entries.iter().take(top_n).collect();
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let mut modules_json = String::new();
        for (i, (label, cost)) in top.iter().enumerate() {
            if i > 0 {
                modules_json.push(',');
            }
            modules_json.push_str(&format!(
                r#"{{"m":"{}","ns":{},"n":{},"mean_ns":{}}}"#,
                sanitise(label),
                cost.total_ns,
                cost.samples,
                cost.mean_ns()
            ));
        }
        let line = format!(
            r#"{{"ts":{},"cycle":{},"window_cycles":{},"top":[{}]}}"#,
            ts, cycle, self.samples_since_last_report, modules_json
        );
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(CYCLE_PROFILE_LOG)
        {
            let _ = writeln!(f, "{}", line);
        }
        // Reset window accumulators — keeps `report()` per-window meaningful
        // rather than lifetime-cumulative. total_cycles_profiled is preserved
        // because it is meant to be monotonic across windows.
        self.per_module_ns.clear();
        self.samples_since_last_report = 0;
    }

    /// Convenience: tick the cycle counter and, if a report is due, flush
    /// top-N to the log atomically. Returns `true` iff a flush happened.
    pub fn tick_and_maybe_flush(&mut self, cycle: usize, top_n: usize) -> bool {
        if self.tick() {
            self.flush_to_log(cycle, top_n);
            true
        } else {
            false
        }
    }
}

fn sanitise(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enter_records_module() {
        let mut p = CycleProfile::new();
        {
            let _g = p.enter("interoception");
            // Tiny sleep — guarantees a non-zero elapsed time even on very
            // fast hardware. 50 µs is much faster than report cadence but
            // big enough to be measurable.
            std::thread::sleep(std::time::Duration::from_micros(50));
        }
        let cost = p
            .per_module_ns
            .get("interoception")
            .expect("module must be recorded");
        assert!(
            cost.total_ns > 0,
            "elapsed ns must be > 0, got {}",
            cost.total_ns
        );
        assert_eq!(cost.samples, 1, "one enter = one sample");
    }

    #[test]
    fn report_sorts_by_ns_desc() {
        let mut p = CycleProfile::new();
        // Inject hand-crafted costs in non-sorted order so we can verify
        // the sort, not just record-and-readback.
        p.per_module_ns.insert(
            "small".to_string(),
            ModuleCost {
                total_ns: 100,
                samples: 1,
            },
        );
        p.per_module_ns.insert(
            "biggest".to_string(),
            ModuleCost {
                total_ns: 1_000_000,
                samples: 10,
            },
        );
        p.per_module_ns.insert(
            "medium".to_string(),
            ModuleCost {
                total_ns: 50_000,
                samples: 5,
            },
        );
        let r = p.report();
        assert_eq!(r.len(), 3);
        assert_eq!(r[0].0, "biggest");
        assert_eq!(r[1].0, "medium");
        assert_eq!(r[2].0, "small");
        // Strictly descending — total order.
        for w in r.windows(2) {
            assert!(w[0].1 >= w[1].1, "report must be descending: {:?}", r);
        }
    }

    #[test]
    fn serde_round_trip() {
        let mut p = CycleProfile::new();
        {
            let _g = p.enter("interoception");
        }
        p.total_cycles_profiled = 42_000;
        p.samples_since_last_report = 7;
        p.report_interval = 50_000;
        let json = serde_json::to_string(&p).expect("serialise");
        let back: CycleProfile = serde_json::from_str(&json).expect("deserialise");
        assert_eq!(back.total_cycles_profiled, 42_000);
        assert_eq!(back.samples_since_last_report, 7);
        assert_eq!(back.report_interval, 50_000);
        assert!(
            back.per_module_ns.contains_key("interoception"),
            "module accumulator must survive serde round-trip"
        );
        assert_eq!(back.enabled, true, "enabled flag must survive serde");
    }

    #[test]
    fn disabled_guard_is_noop() {
        // When disabled the guard must record nothing — the profile stays
        // empty no matter how many enters are issued.
        let mut p = CycleProfile::new();
        p.enabled = false;
        for _ in 0..5 {
            let _g = p.enter("idle");
            std::thread::sleep(std::time::Duration::from_micros(20));
        }
        assert!(
            p.per_module_ns.is_empty(),
            "disabled profile must record nothing, got {:?}",
            p.per_module_ns
        );
    }

    #[test]
    fn tick_signals_report_at_interval_boundary() {
        let mut p = CycleProfile::new();
        p.report_interval = 10; // tiny interval for the test
        let mut fires = 0usize;
        for _ in 0..30 {
            if p.tick() {
                fires += 1;
            }
        }
        // 30 cycles / 10-cycle interval = 3 reports.
        assert_eq!(fires, 3, "tick must fire at every interval boundary");
        assert_eq!(p.total_cycles_profiled, 30);
    }

    #[test]
    fn multiple_enters_to_same_module_accumulate() {
        let mut p = CycleProfile::new();
        for _ in 0..5 {
            let _g = p.enter("phase_machine");
            std::thread::sleep(std::time::Duration::from_micros(10));
        }
        let cost = p.per_module_ns.get("phase_machine").unwrap();
        assert_eq!(cost.samples, 5, "5 enters = 5 samples");
        assert!(cost.total_ns > 0);
        assert!(cost.mean_ns() > 0, "mean must be positive after real work");
    }

    #[test]
    fn record_label_writes_without_long_borrow() {
        // Sprint #176 verification: record_label must accumulate the same
        // way enter()/drop does, but without holding any borrow during the
        // measured region. This is the property that lets Phase A/B/C/D
        // markers coexist with inner cycle_profile.enter() calls.
        let mut p = CycleProfile::new();
        let start = std::time::Instant::now();
        // Caller can do anything here — including calls that need &mut p —
        // because we are NOT holding a guard.
        let _g = p.enter("inner_module");
        std::thread::sleep(std::time::Duration::from_micros(30));
        drop(_g);
        let elapsed = start.elapsed().as_nanos() as u64;
        p.record_label("phase_marker", elapsed);
        let phase_cost = p
            .per_module_ns
            .get("phase_marker")
            .expect("phase marker must be recorded");
        let inner_cost = p
            .per_module_ns
            .get("inner_module")
            .expect("inner module must also be recorded");
        assert_eq!(phase_cost.samples, 1);
        assert_eq!(inner_cost.samples, 1);
        // Phase total covers the inner work, so phase >= inner.
        assert!(
            phase_cost.total_ns >= inner_cost.total_ns,
            "phase {} ns must be >= inner {} ns",
            phase_cost.total_ns,
            inner_cost.total_ns
        );
    }

    #[test]
    fn record_label_disabled_is_noop() {
        let mut p = CycleProfile::new();
        p.enabled = false;
        p.record_label("phase_a", 12_345);
        assert!(
            p.per_module_ns.is_empty(),
            "disabled profile must not record even via record_label"
        );
    }

    #[test]
    fn record_label_accumulates_across_calls() {
        // Sprint #176: each cycle adds another sample for the same phase
        // label. After N cycles we expect samples == N and total_ns to be
        // the sum of all individual deltas.
        let mut p = CycleProfile::new();
        for i in 0..5u64 {
            p.record_label("phase_a_core", 1000 * (i + 1));
        }
        let cost = p.per_module_ns.get("phase_a_core").unwrap();
        assert_eq!(cost.samples, 5);
        // 1000+2000+3000+4000+5000 = 15_000
        assert_eq!(cost.total_ns, 15_000);
    }

    #[test]
    fn flush_resets_window_accumulators() {
        let mut p = CycleProfile::new();
        p.samples_since_last_report = 4;
        p.per_module_ns.insert(
            "x".to_string(),
            ModuleCost {
                total_ns: 1_000,
                samples: 1,
            },
        );
        // Use a temp dir for the log path — we don't actually need to read
        // the file back; we only verify that the in-memory state resets.
        // Write target is polaris_home/state/cycle_profile.log which may not
        // exist in CI. Best-effort path is OK; flush_to_log swallows I/O.
        p.flush_to_log(0, 10);
        assert!(
            p.per_module_ns.is_empty(),
            "flush must clear the per-module map"
        );
        assert_eq!(
            p.samples_since_last_report, 0,
            "flush must zero the window-sample counter"
        );
    }
}
