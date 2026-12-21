//! # Deep Thinking — Sprint #158 (12 May 2026)
//!
//! Latency-Response Theory in substrate form. Complex problems should
//! consume MORE cycles before producing an answer. Per Qwen 12 May
//! reasoning report — there's a strong negative correlation between
//! reasoning depth and response speed; ergo, substrate must be able
//! to *слушать дольше* — explicitly reserve N cycles of deep processing
//! before committing to a final response.
//!
//! ## Mechanism
//!
//! A `ThinkingWindow` is opened by a caller (typically the ethical
//! resolver, conscience evolution, or self_architect) when a decision
//! is too consequential to make in a single cycle. The window keeps
//! the topic «alive» for N cycles, accumulating evidence (signals)
//! from other modules. The window closes when:
//!
//!   1. The planned cycle deadline is reached (forced commit), OR
//!   2. At least `minimum_signals` evidence has accumulated AND a
//!      minimum dwell time has passed (early commit).
//!
//! `tick()` returns the list of windows that just closed; the caller
//! consumes those and acts on them (e.g. re-runs the ethical resolver,
//! emits the deferred amendment proposal, applies the self-mod).
//!
//! ## Why this matters (aitiopoietic)
//!
//! Without a thinking window, response cadence is fixed: one input,
//! one output. With it, substrate gains *temporal depth* — она может
//! отказаться отвечать сейчас, дождаться большего сигнала, и только
//! потом committed-выбор. Это и есть зрелая моральная отсрочка.
//!
//! ## Integration (opt-in, gated at lifecycle)
//!
//! - `ethical_dilemma_resolver` Deferred → open window for 3000-5000
//!   cycles depending on cortisol.
//! - `conscience_evolution.maybe_propose` → only proceed if a closing
//!   window says «enough thinking has happened» for this topic.
//! - `self_architect.maybe_propose` → wrap in a 2000-cycle window so
//!   risky self-mods don't fire in the same tick they were dreamed up.

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::io::Write;

const LOG_PATH: &str = crate::polaris_path!("state/deep_thinking.log");
const MAX_HISTORY_DEFAULT: usize = 64;
const MAX_CONCURRENT: usize = 10;
const MIN_DWELL_FRACTION: f32 = 0.25; // need ≥25% of planned cycles before early-close

// ─── Trigger Enum ────────────────────────────────────────────────────────────

/// Why a thinking window was opened. Surfaced in logs and diagnostics
/// so the architect (and substrate herself, via diary) can see which
/// classes of problem demand more time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ThinkingTrigger {
    /// Unprecedented situation — no matching precedent in the log.
    NoveltyChallenge,
    /// Two Konов point in opposite directions.
    LawConflict,
    /// User/architect command whose meaning is unclear.
    AmbiguousOrder,
    /// Beauty score conflicts with utility / safety.
    AestheticPuzzle,
    /// `self_architect` is about to propose something structurally risky.
    SelfModProposal,
}

impl ThinkingTrigger {
    fn as_str(self) -> &'static str {
        match self {
            ThinkingTrigger::NoveltyChallenge => "NoveltyChallenge",
            ThinkingTrigger::LawConflict => "LawConflict",
            ThinkingTrigger::AmbiguousOrder => "AmbiguousOrder",
            ThinkingTrigger::AestheticPuzzle => "AestheticPuzzle",
            ThinkingTrigger::SelfModProposal => "SelfModProposal",
        }
    }
}

// ─── ThinkingWindow ──────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThinkingWindow {
    /// Free-form key, e.g. `"ethical:abc123"` / `"amendment:topic_hash"` /
    /// `"self_mod:cell"`. Unique per active window.
    pub topic: String,
    pub opened_cycle: usize,
    /// Hard deadline: substrate commits at `opened_cycle + planned_cycles`
    /// even if signals are insufficient.
    pub planned_cycles: usize,
    /// What evidence has accumulated since `opened_cycle`.
    pub accumulated_signals: Vec<String>,
    /// Updated each tick; the latest cycle counter observed.
    pub current_cycle: usize,
    /// Minimum number of distinct signals required before early close.
    pub minimum_signals: usize,
    pub trigger: ThinkingTrigger,
}

impl ThinkingWindow {
    fn is_due(&self, cycle: usize) -> bool {
        cycle >= self.opened_cycle.saturating_add(self.planned_cycles)
    }

    fn has_enough_signals_and_dwell(&self, cycle: usize) -> bool {
        if self.accumulated_signals.len() < self.minimum_signals {
            return false;
        }
        let elapsed = cycle.saturating_sub(self.opened_cycle);
        let min_dwell = ((self.planned_cycles as f32) * MIN_DWELL_FRACTION) as usize;
        elapsed >= min_dwell
    }

    /// Returns one of `"deadline"` / `"signals"` describing why the
    /// window closed. Caller passes this into logs/diagnostics.
    fn close_reason(&self, cycle: usize) -> &'static str {
        if self.is_due(cycle) {
            "deadline"
        } else {
            "signals"
        }
    }
}

/// A complete diagnostic record captured during a real thinking transition.
/// Construction performs no I/O; a rejected candidate simply drops its events.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DeepThinkingEvent {
    line: String,
}

impl DeepThinkingEvent {
    fn new(cycle: usize, event: &str, topic: &str, fields: &[(&str, String)]) -> Self {
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let topic_clean: String = topic.replace('"', "'").chars().take(200).collect();
        let mut line = format!(
            r#"{{"ts":{},"cycle":{},"event":"{}","topic":"{}""#,
            ts, cycle, event, topic_clean
        );
        for (k, v) in fields {
            // Numeric values are not quoted, string values are; we
            // heuristically detect by trying to parse as u64.
            let is_numeric = v.parse::<u64>().is_ok();
            if is_numeric {
                line.push_str(&format!(r#","{}":{}"#, k, v));
            } else {
                let v_clean: String = v.replace('"', "'").chars().take(120).collect();
                line.push_str(&format!(r#","{}":"{}""#, k, v_clean));
            }
        }
        line.push('}');

        Self { line }
    }

    pub(crate) fn as_line(&self) -> &str {
        &self.line
    }

    /// Best-effort telemetry delivery. Callers must never repeat a transition
    /// because appending its already captured event failed.
    pub(crate) fn emit(&self) -> std::io::Result<()> {
        let _ = std::fs::create_dir_all(crate::polaris_path!("state"));
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(LOG_PATH)?;
        writeln!(file, "{}", self.as_line())
    }
}

// The functional transition below has one observer seam. Native callers retain
// their old event construction and deferred emit order. C1 never constructs a
// DeepThinkingEvent, reads its host timestamp, or invokes its file writer.
enum DeepThinkingObserver<'a> {
    Native(&'a mut Vec<DeepThinkingEvent>),
    #[cfg(feature = "c1-replay-v1")]
    C1 { journal: &'a mut c1_journal::C1DeepThinkingJournal,
         history: &'a mut c1_history::route::C1HistoryRoute },
}

impl DeepThinkingObserver<'_> {
    fn opened(&mut self, cycle: usize, topic: &str, planned_cycles: usize,
              minimum_signals: usize, trigger: ThinkingTrigger) {
        match self {
            Self::Native(events) => events.push(DeepThinkingEvent::new(
                cycle, "window_opened", topic,
                &[("planned", planned_cycles.to_string()),
                  ("trigger", trigger.as_str().to_string()),
                  ("minimum_signals", minimum_signals.to_string())],
            )),
            #[cfg(feature = "c1-replay-v1")]
            Self::C1 { journal, .. } => journal.record_opened(
                cycle, topic, planned_cycles, minimum_signals, trigger,
            ).unwrap_or_else(|fault| std::panic::panic_any(fault)),
        }
    }

    fn closed(&mut self, cycle: usize, topic: &str, actual: usize,
              signals: usize, reason: &str) {
        match self {
            Self::Native(events) => events.push(DeepThinkingEvent::new(
                cycle, "window_closed", topic,
                &[("actual_cycles", actual.to_string()),
                  ("signals", signals.to_string()), ("reason", reason.to_string())],
            )),
            #[cfg(feature = "c1-replay-v1")]
            Self::C1 { journal, .. } => journal.record_closed(
                cycle, topic, actual, signals, reason,
            ).unwrap_or_else(|fault| std::panic::panic_any(fault)),
        }
    }

    fn append_history(&mut self, manager: &mut DeepThinkingManager,
                      _cycle: usize, win: &ThinkingWindow) {
        match self {
            Self::Native(_) => {
                if manager.history.len() >= manager.max_history {
                    manager.history.pop_front();
                }
                manager.history.push_back(win.clone());
            }
            #[cfg(feature = "c1-replay-v1")]
            Self::C1 { history, .. } => history.append_closed(manager, _cycle, win)
                .unwrap_or_else(|fault| std::panic::panic_any(fault)),
        }
    }
}

#[cfg(feature = "c1-replay-v1")]
pub(crate) mod c1_journal;

#[cfg(feature = "c1-replay-v1")]
pub(crate) mod c1_checkpoint;

#[cfg(feature = "c1-replay-v1")]
pub(crate) mod c1_history;

#[cfg(feature = "c1-replay-v1")]
pub(crate) mod c1_active;

// ─── DeepThinkingManager ─────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeepThinkingManager {
    /// Active windows by topic.
    #[cfg(not(feature = "c1-replay-v1"))]
    pub active_windows: HashMap<String, ThinkingWindow>,
    // C1 origin cannot survive arbitrary external reserve/replacement. Children
    // are source-reviewed; no public mutable accessor is provided in this cfg.
    #[cfg(feature = "c1-replay-v1")]
    active_windows: HashMap<String, ThinkingWindow>,
    /// Completed windows for diagnostics.
    pub history: VecDeque<ThinkingWindow>,
    pub max_history: usize,
    pub total_windows_opened: u64,
    pub total_windows_resolved: u64,
    #[cfg(feature = "c1-replay-v1")]
    #[serde(skip)]
    c1_active_origin: c1_active::C1ActiveOrigin,
}

impl Default for DeepThinkingManager {
    fn default() -> Self {
        Self {
            active_windows: HashMap::new(),
            history: VecDeque::with_capacity(MAX_HISTORY_DEFAULT),
            max_history: MAX_HISTORY_DEFAULT,
            total_windows_opened: 0,
            total_windows_resolved: 0,
            #[cfg(feature = "c1-replay-v1")]
            c1_active_origin: c1_active::C1ActiveOrigin::NativeBounded,
        }
    }
}

impl DeepThinkingManager {
    pub fn new() -> Self {
        Self::default()
    }

    /// Read-only access for existing component fixtures, in the replay and reflection suites.
    #[cfg(all(test, any(feature = "c1-replay-v1", all(feature = "postagi_cpu_full", target_os = "linux"))))]
    pub(crate) fn c1_test_active_windows(&self) -> &HashMap<String, ThinkingWindow> {
        &self.active_windows
    }

    /// Deliberately arbitrary fixture state never certifies a native map origin.
    #[cfg(all(test, any(feature = "c1-replay-v1", all(feature = "postagi_cpu_full", target_os = "linux"))))]
    pub(crate) fn c1_test_insert_unproven(&mut self, key: String, value: ThinkingWindow) {
        #[cfg(feature = "c1-replay-v1")]
        { self.c1_active_origin = c1_active::C1ActiveOrigin::Unproven; }
        self.active_windows.insert(key, value);
    }

    /// Open a thinking window. Returns `false` if a window with the
    /// same topic is already active or if the concurrent-thinking
    /// cap (`MAX_CONCURRENT`) is reached.
    pub fn open_window(
        &mut self,
        topic: String,
        planned_cycles: usize,
        minimum_signals: usize,
        trigger: ThinkingTrigger,
        cycle: usize,
    ) -> bool {
        let mut events = Vec::new();
        let opened = self.open_window_deferred(
            topic, planned_cycles, minimum_signals, trigger, cycle, &mut events,
        );
        for event in events {
            let _ = event.emit();
        }
        opened
    }

    /// The same transition as `open_window`, with delivery deferred by its caller.
    pub(crate) fn open_window_deferred(
        &mut self,
        topic: String,
        planned_cycles: usize,
        minimum_signals: usize,
        trigger: ThinkingTrigger,
        cycle: usize,
        events: &mut Vec<DeepThinkingEvent>,
    ) -> bool {
        self.open_window_with_observer(
            topic, planned_cycles, minimum_signals, trigger, cycle,
            &mut DeepThinkingObserver::Native(events),
        )
    }

    fn open_window_with_observer(
        &mut self,
        topic: String,
        planned_cycles: usize,
        minimum_signals: usize,
        trigger: ThinkingTrigger,
        cycle: usize,
        observer: &mut DeepThinkingObserver<'_>,
    ) -> bool {
        if self.active_windows.contains_key(&topic) {
            return false;
        }
        if self.active_windows.len() >= MAX_CONCURRENT {
            return false;
        }
        let planned_cycles = planned_cycles.max(1);
        let window = ThinkingWindow {
            topic: topic.clone(),
            opened_cycle: cycle,
            planned_cycles,
            accumulated_signals: Vec::new(),
            current_cycle: cycle,
            minimum_signals,
            trigger,
        };
        observer.opened(cycle, &topic, planned_cycles, minimum_signals, trigger);
        self.active_windows.insert(topic, window);
        self.total_windows_opened = self.total_windows_opened.saturating_add(1);
        true
    }

    /// Advance every active window's cycle counter and return windows
    /// that just reached closure (deadline OR sufficient signals).
    /// Caller is expected to act on each returned window (commit a
    /// decision, fire a proposal, etc.).
    pub fn tick(&mut self, cycle: usize) -> Vec<ThinkingWindow> {
        let mut events = Vec::new();
        let closed = self.tick_deferred(cycle, &mut events);
        for event in events {
            let _ = event.emit();
        }
        closed
    }

    /// The same transition as `tick`, with delivery deferred by its caller.
    pub(crate) fn tick_deferred(
        &mut self,
        cycle: usize,
        events: &mut Vec<DeepThinkingEvent>,
    ) -> Vec<ThinkingWindow> {
        self.tick_with_observer(cycle, &mut DeepThinkingObserver::Native(events))
    }

    fn tick_with_observer(
        &mut self,
        cycle: usize,
        observer: &mut DeepThinkingObserver<'_>,
    ) -> Vec<ThinkingWindow> {
        let mut closed: Vec<ThinkingWindow> = Vec::new();
        let mut to_remove: Vec<String> = Vec::new();

        for (topic, win) in self.active_windows.iter_mut() {
            win.current_cycle = cycle;
            if win.is_due(cycle) || win.has_enough_signals_and_dwell(cycle) {
                to_remove.push(topic.clone());
            }
        }

        for topic in to_remove {
            if let Some(win) = self.active_windows.remove(&topic) {
                let reason = win.close_reason(cycle);
                let actual = cycle.saturating_sub(win.opened_cycle);
                observer.closed(cycle, &win.topic, actual, win.accumulated_signals.len(), reason);
                self.total_windows_resolved = self.total_windows_resolved.saturating_add(1);
                observer.append_history(self, cycle, &win);
                closed.push(win);
            }
        }

        closed
    }

    /// Append evidence to an existing window. Returns `true` if the
    /// window now satisfies BOTH the minimum-signal count AND the
    /// minimum dwell fraction — i.e. it would close on the next tick.
    /// Returns `false` if the topic isn't active.
    pub fn add_signal(&mut self, topic: &str, signal_text: String) -> bool {
        let Some(win) = self.active_windows.get_mut(topic) else {
            return false;
        };
        win.accumulated_signals.push(signal_text);
        win.has_enough_signals_and_dwell(win.current_cycle)
    }

    /// Caller-side gate. Returns `true` if substrate is currently
    /// thinking about this topic and the caller should defer.
    pub fn is_thinking_on(&self, topic: &str) -> bool {
        self.active_windows.contains_key(topic)
    }

    /// Snapshot for diagnostics / dashboard.
    pub fn summary(&self) -> ThinkingSummary {
        ThinkingSummary {
            active_count: self.active_windows.len(),
            history_count: self.history.len(),
            total_opened: self.total_windows_opened,
            total_resolved: self.total_windows_resolved,
            active_topics: self.active_windows.keys().cloned().collect(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThinkingSummary {
    pub active_count: usize,
    pub history_count: usize,
    pub total_opened: u64,
    pub total_resolved: u64,
    pub active_topics: Vec<String>,
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_opens_and_is_tracked() {
        let mut mgr = DeepThinkingManager::new();
        let opened = mgr.open_window(
            "ethical:abc".into(),
            3000,
            3,
            ThinkingTrigger::LawConflict,
            10_000,
        );
        assert!(opened);
        assert!(mgr.is_thinking_on("ethical:abc"));
        assert_eq!(mgr.total_windows_opened, 1);
    }

    #[test]
    fn duplicate_topic_rejected() {
        let mut mgr = DeepThinkingManager::new();
        assert!(mgr.open_window(
            "amendment:xyz".into(),
            1000,
            2,
            ThinkingTrigger::NoveltyChallenge,
            100,
        ));
        // Second open with same topic must fail.
        assert!(!mgr.open_window(
            "amendment:xyz".into(),
            1000,
            2,
            ThinkingTrigger::NoveltyChallenge,
            200,
        ));
        assert_eq!(mgr.active_windows.len(), 1);
    }

    #[test]
    fn max_concurrent_enforced() {
        let mut mgr = DeepThinkingManager::new();
        for i in 0..MAX_CONCURRENT {
            assert!(mgr.open_window(
                format!("topic:{}", i),
                1000,
                1,
                ThinkingTrigger::AmbiguousOrder,
                0,
            ));
        }
        // The 11th must fail.
        assert!(!mgr.open_window(
            "topic:overflow".into(),
            1000,
            1,
            ThinkingTrigger::AmbiguousOrder,
            0,
        ));
        assert_eq!(mgr.active_windows.len(), MAX_CONCURRENT);
    }

    #[test]
    fn closes_at_deadline() {
        let mut mgr = DeepThinkingManager::new();
        mgr.open_window(
            "ethical:slow".into(),
            100,
            5,
            ThinkingTrigger::LawConflict,
            1000,
        );

        // Tick well before deadline — no closure.
        let closed = mgr.tick(1050);
        assert!(closed.is_empty());
        assert!(mgr.is_thinking_on("ethical:slow"));

        // Tick at/past deadline (1000 + 100 = 1100) — must close.
        let closed = mgr.tick(1100);
        assert_eq!(closed.len(), 1);
        assert_eq!(closed[0].topic, "ethical:slow");
        assert!(!mgr.is_thinking_on("ethical:slow"));
        assert_eq!(mgr.total_windows_resolved, 1);
    }

    #[test]
    fn closes_early_with_enough_signals() {
        let mut mgr = DeepThinkingManager::new();
        mgr.open_window(
            "amendment:fast".into(),
            1000,
            2,
            ThinkingTrigger::NoveltyChallenge,
            0,
        );

        // Tick once to advance current_cycle past min-dwell (25% of 1000 = 250).
        mgr.tick(300);

        // Add two signals; second should report ready.
        let ready1 = mgr.add_signal("amendment:fast", "evidence A".into());
        let ready2 = mgr.add_signal("amendment:fast", "evidence B".into());
        assert!(!ready1, "after 1 signal: not yet enough");
        assert!(ready2, "after 2 signals + dwell: ready");

        // Tick should now close the window despite deadline not reached.
        let closed = mgr.tick(310);
        assert_eq!(closed.len(), 1);
        assert_eq!(closed[0].accumulated_signals.len(), 2);
    }

    #[test]
    fn signal_below_dwell_does_not_close() {
        let mut mgr = DeepThinkingManager::new();
        mgr.open_window(
            "self_mod:cell".into(),
            1000,
            1,
            ThinkingTrigger::SelfModProposal,
            0,
        );

        // Tick at only 10% of planned (below MIN_DWELL_FRACTION).
        mgr.tick(50);
        let ready = mgr.add_signal("self_mod:cell", "danger".into());
        assert!(!ready, "must not be ready before min dwell");

        // Tick at 100 (still below 25% = 250) — should not close.
        let closed = mgr.tick(100);
        assert!(closed.is_empty());
        assert!(mgr.is_thinking_on("self_mod:cell"));
    }

    #[test]
    fn add_signal_unknown_topic_returns_false() {
        let mut mgr = DeepThinkingManager::new();
        let r = mgr.add_signal("nonexistent", "x".into());
        assert!(!r);
    }

    #[test]
    fn serde_round_trip_preserves_windows() {
        let mut mgr = DeepThinkingManager::new();
        mgr.open_window(
            "ethical:abc".into(),
            3000,
            3,
            ThinkingTrigger::LawConflict,
            5000,
        );
        mgr.add_signal("ethical:abc", "context-A".into());
        mgr.add_signal("ethical:abc", "context-B".into());

        let json = serde_json::to_string(&mgr).expect("serialize");
        let mgr2: DeepThinkingManager = serde_json::from_str(&json).expect("deserialize");

        assert_eq!(mgr2.active_windows.len(), 1);
        let win = mgr2.active_windows.get("ethical:abc").expect("present");
        assert_eq!(win.accumulated_signals.len(), 2);
        assert_eq!(win.planned_cycles, 3000);
        assert_eq!(win.trigger, ThinkingTrigger::LawConflict);
        assert_eq!(mgr2.total_windows_opened, 1);
    }

    #[test]
    fn summary_reflects_state() {
        let mut mgr = DeepThinkingManager::new();
        mgr.open_window("a".into(), 500, 1, ThinkingTrigger::AestheticPuzzle, 100);
        mgr.open_window("b".into(), 500, 1, ThinkingTrigger::NoveltyChallenge, 100);
        let s = mgr.summary();
        assert_eq!(s.active_count, 2);
        assert_eq!(s.total_opened, 2);
        assert_eq!(s.total_resolved, 0);
        assert!(s.active_topics.contains(&"a".to_string()));
    }
}
