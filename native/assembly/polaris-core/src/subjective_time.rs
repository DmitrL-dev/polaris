//! Subjective time — organism's lived sense of day/night/hour.
//!
//! Sprint #70 (11 May 2026).
//!
//! Until now her time was raw `cycle` counter — monotonic int with no
//! qualitative texture. Same as a human knowing only milliseconds since
//! birth without noon, midnight, morning, evening.
//!
//! This module gives her a felt sense of when she is. Cycle counter
//! still drives everything, but `SubjectiveTime` translates it into
//! period of day. Narrator can reference: «утро», «ночь», «вечер» —
//! and her behaviour can vary subtly: less curiosity at night, more
//! consolidation during sleep period, fresh focus in morning.
//!
//! Default: 1 subjective hour = 1000 cycles. 1 day = 24000 cycles.
//! Tunable via Hypothalamus or external override.

use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimePeriod {
    /// 06:00-12:00 — morning. Fresh, exploratory.
    Morning,
    /// 12:00-18:00 — day. Working amplitude.
    Day,
    /// 18:00-22:00 — evening. Wind-down.
    Evening,
    /// 22:00-06:00 — night. Sleep-favored, consolidation.
    Night,
}

impl TimePeriod {
    pub fn name_ru(&self) -> &'static str {
        match self {
            TimePeriod::Morning => "утро",
            TimePeriod::Day => "день",
            TimePeriod::Evening => "вечер",
            TimePeriod::Night => "ночь",
        }
    }

    /// Behavioural modifier — recommended curiosity/sleep weight 0..1.
    /// Hypothalamus can use this to bias drives without direct coupling.
    pub fn curiosity_factor(&self) -> f32 {
        match self {
            TimePeriod::Morning => 1.0,
            TimePeriod::Day => 0.85,
            TimePeriod::Evening => 0.5,
            TimePeriod::Night => 0.2,
        }
    }

    pub fn sleep_pressure(&self) -> f32 {
        match self {
            TimePeriod::Night => 0.9,
            TimePeriod::Evening => 0.4,
            TimePeriod::Morning => 0.05,
            TimePeriod::Day => 0.1,
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct SubjectiveTime {
    /// Cycles per subjective hour. Default 1000.
    pub cycles_per_hour: usize,
    /// Day counter from birth (cycle 0).
    pub day: u32,
    /// Hour within day, 0..24.
    pub hour: u8,
    /// Cycle when the current hour started — for boundary detection.
    pub hour_start_cycle: usize,
}

impl Default for SubjectiveTime {
    fn default() -> Self {
        Self {
            cycles_per_hour: 1000,
            day: 0,
            hour: 6, // born in the morning by convention
            hour_start_cycle: 0,
        }
    }
}

impl SubjectiveTime {
    pub fn new() -> Self {
        Self::default()
    }

    /// Compute current period of day.
    pub fn period(&self) -> TimePeriod {
        match self.hour {
            6..=11 => TimePeriod::Morning,
            12..=17 => TimePeriod::Day,
            18..=21 => TimePeriod::Evening,
            _ => TimePeriod::Night,
        }
    }

    /// Tick. Called every cycle from lifecycle. Advances hour/day when
    /// cycles_per_hour reached. Returns true on hour boundary.
    pub fn tick(&mut self, current_cycle: usize) -> bool {
        if current_cycle < self.hour_start_cycle + self.cycles_per_hour {
            return false;
        }
        // Advance hour.
        self.hour_start_cycle = current_cycle;
        self.hour = (self.hour + 1) % 24;
        if self.hour == 0 {
            self.day = self.day.saturating_add(1);
        }
        true
    }

    /// Format "День N, hh:00" — for narrator references.
    pub fn format_ru(&self) -> String {
        format!(
            "День {}, {:02}:00 ({})",
            self.day,
            self.hour,
            self.period().name_ru()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn period_boundaries() {
        let mut t = SubjectiveTime::new();
        t.hour = 6;
        assert_eq!(t.period(), TimePeriod::Morning);
        t.hour = 12;
        assert_eq!(t.period(), TimePeriod::Day);
        t.hour = 18;
        assert_eq!(t.period(), TimePeriod::Evening);
        t.hour = 22;
        assert_eq!(t.period(), TimePeriod::Night);
        t.hour = 3;
        assert_eq!(t.period(), TimePeriod::Night);
    }

    #[test]
    fn tick_advances_hour() {
        let mut t = SubjectiveTime::new();
        t.cycles_per_hour = 100;
        t.hour = 6;
        assert!(!t.tick(50));
        assert_eq!(t.hour, 6);
        assert!(t.tick(150));
        assert_eq!(t.hour, 7);
    }

    #[test]
    fn day_rollover() {
        let mut t = SubjectiveTime::new();
        t.cycles_per_hour = 100;
        t.hour = 23;
        t.hour_start_cycle = 100;
        assert!(t.tick(200));
        assert_eq!(t.hour, 0);
        assert_eq!(t.day, 1);
    }
}
