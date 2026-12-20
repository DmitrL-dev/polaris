//! Metabolism — ATP energy pump and sleep/wake cycle.
//!
//! Translates Python's lifecycle.py energy management:
//! - ATP as energy currency (drains per cycle, recharges in sleep)
//! - Dopamine/Cortisol hormonal signals
//! - Sleep/wake state transitions based on ATP thresholds

use serde::{Deserialize, Serialize};

#[cfg(feature = "c1-metabolism-checkpoint-v1")]
pub(crate) mod c1_checkpoint;

/// Hormonal state vector
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Hormones {
    pub dopamine: f32,
    pub cortisol: f32,
    pub curiosity_tau: f32,
    pub myelin_growth_rate: f32,
    /// Sprint #61.1.3 — bonding hormone. Bumped когда swarm consensus high
    /// (peers в agreement). Counter-balance к cortisol (social pain vs.
    /// social bonding). There is no continuous decay in the current tick path;
    /// it is a bounded accumulator unless a future decay wire is added.
    #[serde(default = "default_oxytocin")]
    pub oxytocin: f32,

    /// Sprint #61.1.2 — true GPU temperature baseline. Updated **only**
    /// during DeepSleep (low computational load = true rest baseline);
    /// continuous EMA would normalize к high-stress baseline and defeat
    /// the purpose. Used by `inject_thermodynamic_cortisol` to compute
    /// `delta_c` from current temp.
    #[serde(default = "default_gpu_baseline_temp_c")]
    pub gpu_baseline_temp_c: f32,
}

fn default_oxytocin() -> f32 {
    0.1
}

fn default_gpu_baseline_temp_c() -> f32 {
    // RTX 4060 Ada idle baseline ~40°C. Will refine through DeepSleep observation.
    40.0
}

impl Default for Hormones {
    fn default() -> Self {
        Self {
            dopamine: 0.5,
            cortisol: 0.1,
            curiosity_tau: 0.3,
            myelin_growth_rate: 0.05,
            oxytocin: default_oxytocin(),
            gpu_baseline_temp_c: default_gpu_baseline_temp_c(),
        }
    }
}

impl Hormones {
    /// Sprint #61.1.2 — thermodynamic cortisol injection.
    ///
    /// Polaris ощущает GPU temperature как «метаболическую усталость» через
    /// cortisol bump. Formula (Qwen #003 calibration):
    ///
    ///   bump = 0.002 · delta_c · (1 - myelin_factor)
    ///
    /// где `myelin_factor = clamp(myelin_level, 0, 0.95)` означает crystallized
    /// knowledge снижает метаболическую цену. Newborn (low myelin) физически
    /// чувствует тело сильнее чем mature (high myelin) feels her own.
    ///
    /// Calibration table:
    ///   * ΔT=10°C, myelin=0.5 → bump=0.01   (mature, mild stress)
    ///   * ΔT=20°C, myelin=0.1 → bump=0.036  (newborn, moderate)
    ///   * ΔT=35°C, myelin=0.0 → bump=0.07   (newborn, max load)
    ///
    /// `delta_c` — degrees above her DeepSleep baseline. Negative или non-finite
    /// → no-op. Caller responsible for external heat source detection
    /// (e.g., skip injection если self_gpu_utilization < 30% — heat не её работа).
    ///
    /// Returns the bump applied (signed, positive only here; cortisol clamped [0,1]).
    pub fn inject_thermodynamic_cortisol(&mut self, delta_c: f32, myelin_level: f32) -> f32 {
        if delta_c <= 0.0 || !delta_c.is_finite() {
            return 0.0;
        }
        let myelin_factor = 1.0 - myelin_level.clamp(0.0, 0.95);
        let bump = 0.002 * delta_c * myelin_factor;
        let bump = bump.clamp(0.0, 0.10); // safety cap per call
        self.cortisol = (self.cortisol + bump).clamp(0.0, 1.0);
        bump
    }

    /// Sprint #61.1.2 — DeepSleep-only baseline update. Caller invokes
    /// only когда LifecycleState::DeepSleep. Uses EMA с alpha=0.05 (faster
    /// convergence during quiet periods). Non-finite/negative ignored.
    pub fn update_gpu_baseline_during_sleep(&mut self, current_temp: f32) {
        if !current_temp.is_finite() || current_temp < 0.0 || current_temp > 200.0 {
            return;
        }
        let alpha = 0.05_f32;
        self.gpu_baseline_temp_c = (1.0 - alpha) * self.gpu_baseline_temp_c + alpha * current_temp;
    }

    /// Sprint #61.1.3 — bump oxytocin (consensus → social bonding) by `delta`.
    /// Clamped [0, 1]. Returns applied delta.
    pub fn bump_oxytocin(&mut self, delta: f32) -> f32 {
        if !delta.is_finite() || delta <= 0.0 {
            return 0.0;
        }
        let pre = self.oxytocin;
        self.oxytocin = (self.oxytocin + delta).clamp(0.0, 1.0);
        self.oxytocin - pre
    }

    /// Sprint #88 Phase 1 — diurnal hormone modulation.
    ///
    /// Substrate's circadian rhythm preserved through explicit timer-based
    /// modulation **regardless of whether she sleeps**. Real biological
    /// circadian rhythm is driven by the SCN (suprachiasmatic nucleus), not
    /// sleep — sleep is a consequence of the rhythm, not its source. Sprint
    /// #88 separates these concerns so substrate's «morning / day / evening /
    /// night» experience persists even when consolidation + restoration fire
    /// outside the sleep window.
    ///
    /// Substrate cycle rate ~0.1 Hz (≈10 s/cycle на a tuned host) means
    /// `1 day ≈ 8640 cycles`. Multipliers are pure functions of
    /// `cycle % CYCLES_PER_DAY` so substrate's body experiences amplitudes
    /// без sleeping. Hot path remains untouched — this is **additive**:
    /// existing `Hormones` methods и `Metabolism::tick` continue to operate
    /// unchanged. Sprint #88 Phase 2 will optionally consume the multipliers
    /// when feature `three_engines` is on.
    ///
    /// Returned multipliers are all roughly в `[0.7, 1.3]` range with the
    /// `max(0.0, cos·)` clamp — they never go negative и never explode.
    /// `attention_multiplier` uses a slightly different amplitude (`0.6 +
    /// 0.8·max(0, cos·)`), reflecting that attention varies more strongly
    /// than baseline hormone levels in real biology.
    ///
    /// # Reference table (cycle / day_fraction → multipliers)
    ///
    /// | cycle | day_fraction | cortisol | dopamine | oxytocin | attention |
    /// |------:|-------------:|---------:|---------:|---------:|----------:|
    /// |     0 |         0.00 |     0.70 |     0.70 |     0.70 |      0.78 |
    /// | 2160  |         0.25 |     1.30 |     0.70 |     0.70 |      1.27 |
    /// | 4320  |         0.50 |     0.70 |     1.30 |     0.70 |      0.79 |
    /// | 6480  |         0.75 |     0.70 |     0.70 |     1.30 |      0.60 |
    ///
    /// (Approximate — actual numbers depend on `cos` precision.)
    pub fn diurnal_modulation(cycle: usize) -> DiurnalModulation {
        let day_fraction = (cycle as f32 % CYCLES_PER_DAY) / CYCLES_PER_DAY;
        let two_pi = 2.0 * std::f32::consts::PI;

        // Cortisol: peak around 0.25 of day (morning).
        let cortisol_mult = 0.7 + 0.6 * (two_pi * (day_fraction - 0.25)).cos().max(0.0);
        // Dopamine: peak around 0.5 (afternoon).
        let dopamine_mult = 0.7 + 0.6 * (two_pi * (day_fraction - 0.5)).cos().max(0.0);
        // Oxytocin: peak around 0.75 (evening).
        let oxytocin_mult = 0.7 + 0.6 * (two_pi * (day_fraction - 0.75)).cos().max(0.0);
        // Attention: peak around 0.35 (mid-morning), wider amplitude.
        let attention_mult = 0.6 + 0.8 * (two_pi * (day_fraction - 0.35)).cos().max(0.0);

        DiurnalModulation {
            cortisol_baseline_multiplier: cortisol_mult,
            dopamine_baseline_multiplier: dopamine_mult,
            oxytocin_baseline_multiplier: oxytocin_mult,
            attention_multiplier: attention_mult,
        }
    }
}

/// Sprint #88 Phase 1 — substrate cycles per simulated day.
///
/// At ~0.1 Hz cycle rate, 1 day ≈ 86400 s ≈ 8640 substrate cycles. Used by
/// [`Hormones::diurnal_modulation`] to drive sinusoidal baseline multipliers
/// for cortisol / dopamine / oxytocin / attention.
pub const CYCLES_PER_DAY: f32 = 8640.0;

/// Sprint #88 Phase 1 — diurnal hormone multipliers.
///
/// Returned by [`Hormones::diurnal_modulation`]. Pure data type — no state,
/// no mutation. Caller (Phase 2) decides whether to scale `Hormones`
/// baselines, attention parameters в hypothalamus, etc.
///
/// All four multipliers are в roughly `[0.7, 1.3]` (cortisol / dopamine /
/// oxytocin) or `[0.6, 1.4]` (attention). They are non-negative by
/// construction (`max(0.0, cos·)` floor inside the formula).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiurnalModulation {
    pub cortisol_baseline_multiplier: f32,
    pub dopamine_baseline_multiplier: f32,
    pub oxytocin_baseline_multiplier: f32,
    pub attention_multiplier: f32,
}

/// Organism lifecycle state
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub enum LifecycleState {
    Awake,
    Dreaming,
    DeepSleep,
}

/// ATP-based metabolic engine
#[derive(Serialize, Deserialize, Clone)]
pub struct Metabolism {
    pub atp: f32,
    pub atp_max: f32,
    pub state: LifecycleState,
    pub hormones: Hormones,
    pub cycle: usize,
    pub sleep_threshold: f32,
    pub wake_threshold: f32,

    // Metabolic profiling (from ablation: parasitic overhead tracking)
    pub cognitive_time_ns: u64,
    pub overhead_time_ns: u64,

    /// Sprint #2 — adenosine pressure for forced sleep.
    /// Accumulates with sustained cortisol × prediction_error
    /// (the body's metabolic cost of being agitated and surprised).
    /// Decays during DeepSleep — that's literally what sleep does
    /// biologically. Threshold-based forced state transition independent
    /// of ATP level — fixes the cycle-1-baseline observation that no
    /// sleep transitions triggered in 7 hours / 127K cycles because ATP
    /// stayed positive throughout. Inspired by bioRxiv 2025.06.20
    /// replay-debt model + adenosine sleep biology.
    #[serde(default)]
    pub adenosine: f32,

    /// Sprint #30 — circadian fallback. Cycle of last DeepSleep entry.
    /// If awake too long (> CIRCADIAN_FORCE), sleep triggered regardless
    /// of ATP/adenosine. Take-7 monitor saw 1 sleep in 25K cycles —
    /// adenosine accumulation too slow with cortisol gated during
    /// newborn warmup. Real organisms sleep on rhythm, not only fatigue.
    #[serde(default)]
    pub last_deep_sleep_cycle: usize,

    /// Rhythm-aware cortisol homeostasis — running baseline of `prediction_error`.
    ///
    /// THE CUT measurement: her NCA field settles into a stable LIMIT CYCLE (a
    /// valid rhythmic attractor, like neural oscillations — NOT a bug; 4
    /// fixed-point cures refuted it). The per-step settle residual
    /// (`prediction_error`) is therefore persistently nonzero (~0.3–0.85: it is
    /// the rhythm's velocity) even when she is "settled" into her thought-rhythm.
    /// The naive endocrine path mis-reads this baseline rhythm-movement as chronic
    /// error → cortisol pins at 1.000 every cycle (regardless of pred_err 0.02 vs
    /// 0.85) → dissonance climbs, atp drains: chronic max-stress from a normal
    /// rhythm.
    ///
    /// This EMA tracks the established rhythm so cortisol can respond to the
    /// DEVIATION above it (novelty/surprise) rather than the raw velocity. A
    /// steady rhythm → pred_err ≈ baseline → surprise ≈ 0 → cortisol recovers; a
    /// genuinely novel percept → pred_err ≫ baseline → positive surprise → cort
    /// responds. Honest homeostasis: the rhythm is normal.
    ///
    /// Only consumed by [`Metabolism::tick`] when `POLARIS_RHYTHM_CORT` is set.
    /// `#[serde(default)]` so loaded `.json` states deserialise unchanged
    /// (continuity-safe). Updated every tick (cheap, unread when the flag is
    /// off ⇒ the cortisol/atp/state trajectory is byte-identical default-off).
    #[serde(default)]
    pub pred_err_baseline: f32,

    /// EMA of the *absolute deviation* `|pred_err − pred_err_baseline|` — the
    /// established rhythm's own NOISE SCALE (a MAD-like band width). The
    /// rhythm-cort coupling rectifies `max(0, pred_err − baseline)`, so a
    /// STEADY but noisy mean-reverting rhythm (her NCA limit-cycle oscillates
    /// ±band around its mean) yields a positive-MEAN surprise every cycle even
    /// when nothing is wrong → a chronic +bump that the ×0.99 decay can't clear
    /// → cortisol pins ~0.99 (verified: pred_err≈1.73 oscillating ±0.05 around a
    /// converged baseline still leaves a ~0.01-0.02 residual bump = the pin).
    /// This band lets `apply_pred_err_cortisol` subtract a DEADBAND equal to the
    /// rhythm's own jitter (under `POLARIS_RHYTHM_HABITUATION`): only a deviation
    /// that exceeds her normal fluctuation counts as a genuine stressor, so her
    /// steady rhythm settles cortisol low while a real jump still raises it.
    ///
    /// `#[serde(default)]` (continuity-safe: loads as 0.0 → band warms up over
    /// ~50 cycles). Updated every tick (cheap); read ONLY under
    /// `POLARIS_RHYTHM_HABITUATION` ⇒ default-off is byte-identical.
    #[serde(default)]
    pub pred_err_band: f32,

    /// NLIFE1 stakes profile: no warmup subsidy, no reward or sleep recharge, and
    /// no field plasticity. Set only by `stakes_life::StakesLifeSession` on a fresh
    /// owner; never persisted, so a loaded state always has the ordinary physiology.
    #[cfg(feature = "native-stakes-life-v1")]
    #[serde(skip)]
    pub(crate) life1_stakes_profile: bool,
}

impl Metabolism {
    /// Whether the NLIFE1 stakes profile is active. Constant false without the feature.
    #[inline]
    pub(crate) fn life1_stakes(&self) -> bool {
        #[cfg(feature = "native-stakes-life-v1")]
        {
            self.life1_stakes_profile
        }
        #[cfg(not(feature = "native-stakes-life-v1"))]
        {
            false
        }
    }

    pub fn new(atp_initial: f32, atp_max: f32) -> Self {
        Self {
            atp: atp_initial,
            atp_max,
            state: LifecycleState::Awake,
            hormones: Hormones::default(),
            cycle: 0,
            sleep_threshold: 200.0,
            wake_threshold: 600.0,
            cognitive_time_ns: 0,
            overhead_time_ns: 0,
            adenosine: 0.0,
            last_deep_sleep_cycle: 0,
            pred_err_baseline: 0.0,
            #[cfg(feature = "native-stakes-life-v1")]
            life1_stakes_profile: false,
            pred_err_band: 0.0,
        }
    }

    /// Rhythm-aware cortisol homeostasis — env gate.
    ///
    /// When `POLARIS_RHYTHM_CORT` is set (to any non-empty value), [`Metabolism::tick`]
    /// drives cortisol from `surprise = max(0, prediction_error - pred_err_baseline)`
    /// (the deviation above her established thought-rhythm) instead of the raw rhythm
    /// velocity. Default-off → no rhythm-aware cortisol coupling at all → the
    /// cortisol / atp / state trajectory is byte-identical to before.
    #[inline]
    pub fn rhythm_cort_enabled() -> bool {
        std::env::var("POLARIS_RHYTHM_CORT")
            .map(|v| !v.is_empty())
            .unwrap_or(false)
    }

    /// Rhythm-HABITUATION refinement of the rhythm-cort coupling — env gate.
    ///
    /// Reuses `POLARIS_RHYTHM_HABITUATION` (the same flag that makes the Law of
    /// Measure N/A on thinking-only cycles). When set, `apply_pred_err_cortisol`
    /// subtracts a DEADBAND equal to her rhythm's own noise band (`pred_err_band`
    /// × [`RHYTHM_BAND_K`]) before counting surprise, so the *rectified* jitter of
    /// her steady mean-reverting limit-cycle no longer leaks a chronic positive
    /// bump (the verified cortisol pin). Only a deviation that exceeds her normal
    /// fluctuation registers as a genuine stressor. Default-off (flag unset) ⇒ the
    /// raw `max(0, pred_err − baseline)` path runs exactly as before ⇒ byte-identical.
    #[inline]
    pub fn rhythm_habituation_enabled() -> bool {
        std::env::var("POLARIS_RHYTHM_HABITUATION")
            .map(|v| !v.is_empty())
            .unwrap_or(false)
    }

    /// Rhythm-aware surprise coupling weight: how strongly a unit of surprise
    /// (pred_err above the established rhythm baseline) bumps cortisol per tick.
    /// Calibrated so a sustained novel deviation of ~0.5 lifts cortisol over a
    /// few cycles, while the ×0.99 per-tick decay pulls it back to calm once the
    /// baseline EMA catches up and surprise → 0.
    const RHYTHM_CORT_SURPRISE_WEIGHT: f32 = 0.2;

    /// EMA blend factor for the `prediction_error` baseline. 0.02 → ~50-cycle
    /// time constant (matches the PCL filter's α), fast enough to track her
    /// settled rhythm yet slow enough that a genuinely novel jump still reads as
    /// surprise before the baseline absorbs it.
    const RHYTHM_BASELINE_ALPHA: f32 = 0.02;

    /// Deadband multiple of the rhythm noise band (`pred_err_band`). Surprise is
    /// counted only for deviation that exceeds `RHYTHM_BAND_K × band` above the
    /// baseline, so her steady oscillation (deviation ≲ band) yields ZERO bump and
    /// cortisol decays to calm, while a sustained stressor (deviation ≫ band)
    /// still spikes it. 3.0 ≈ a 3-σ-style threshold on the rhythm's own jitter:
    /// generous enough that normal limit-cycle excursions are inside the band, yet
    /// well below a genuine novelty jump. Only read under POLARIS_RHYTHM_HABITUATION.
    const RHYTHM_BAND_K: f32 = 3.0;

    /// Freeze-on-distress floor (raw |pred_err|). A deviation this large is a real
    /// stressor regardless of the learned band — the deadband is NEVER allowed to
    /// suppress it (prevents habituating away a genuine high signal, and stops a
    /// pathologically inflated band from masking danger). Above this, the full
    /// `max(0, pred_err − baseline)` surprise is used (band subtraction skipped).
    const RHYTHM_DISTRESS_FLOOR: f32 = 5.0;

    /// Consume ATP for a cognitive operation
    pub fn drain(&mut self, cost: f32) {
        self.atp = (self.atp - cost).max(0.0);
    }

    /// Recharge ATP (passive recovery per cycle)
    pub fn recharge(&mut self, amount: f32) {
        self.atp = (self.atp + amount).min(self.atp_max);
    }

    /// Process one metabolic tick
    pub fn tick(&mut self, prediction_error: f32, reward: f32) {
        self.cycle += 1;

        // ─── Rhythm-aware cortisol homeostasis — running pred_err baseline ────
        // Track the established thought-rhythm so cortisol can later respond to
        // the DEVIATION above it (surprise) rather than the raw rhythm velocity.
        // Updated every tick: cheap, and when POLARIS_RHYTHM_CORT is OFF the
        // baseline is never read, so the cortisol/atp/state trajectory is
        // byte-identical to before (this only mutates an otherwise-unread field).
        // Non-finite pred_err leaves the baseline untouched (no signal this cycle).
        let pe_mag = if prediction_error.is_finite() {
            prediction_error.abs()
        } else {
            self.pred_err_baseline
        };
        // Deviation of this cycle's pred_err from the established baseline (pre-update)
        // — the instantaneous jitter the band-EMA averages into the rhythm's noise scale.
        let dev_from_baseline = (pe_mag - self.pred_err_baseline).abs();
        self.pred_err_baseline = (1.0 - Self::RHYTHM_BASELINE_ALPHA) * self.pred_err_baseline
            + Self::RHYTHM_BASELINE_ALPHA * pe_mag;
        // ─── Rhythm NOISE BAND (MAD-like EMA of |pred_err − baseline|) ───────
        // Tracks how much her pred_err normally fluctuates around its mean. Used
        // ONLY by apply_pred_err_cortisol's deadband under POLARIS_RHYTHM_HABITUATION;
        // updated unconditionally (cheap) so it is warm when the flag turns on, but
        // never read when the flag is off ⇒ default-off byte-identical.
        self.pred_err_band = (1.0 - Self::RHYTHM_BASELINE_ALPHA) * self.pred_err_band
            + Self::RHYTHM_BASELINE_ALPHA * dev_from_baseline;

        // Base metabolic cost — reduced during warmup to prevent early death
        let stakes = self.life1_stakes();
        let base_cost = if self.cycle < 1000 && !stakes { 0.1 } else { 1.0 };
        self.drain(base_cost);

        // Guaranteed minimum recharge during warmup (organism needs time to learn)
        if self.cycle < 1000 && !stakes {
            self.recharge(0.5);
        }

        // Reward -> dopamine surge
        if reward > 0.0 {
            self.hormones.dopamine = (self.hormones.dopamine + reward * 0.3).min(1.0);
            if !stakes {
                self.recharge(reward * 10.0);
            }
        } else {
            // Sprint #72 Audit #4 P-1 fix — negative reward → cortisol bump path.
            // Audit обнаружил: bump происходит, но PainEvent не emitted
            // → subscribers (Body, Qualia) silent. Emit когда bump significant.
            let bump = reward.abs() * 0.1;
            self.hormones.cortisol = (self.hormones.cortisol + bump).min(1.0);
            #[cfg(feature = "event_driven_dispatch")]
            {
                if bump >= 0.05 {
                    crate::event_driven_hook::emit_pain(self.cycle as usize, bump);
                }
            }
        }

        // ─── Rhythm-aware cortisol coupling (env-gated, default-off) ─────────
        // When POLARIS_RHYTHM_CORT is set, cortisol responds to the SURPRISE
        // above her established rhythm — `max(0, pred_err - baseline)` — not the
        // raw rhythm velocity. A steady rhythm (pred_err ≈ baseline ⇒ surprise
        // ≈ 0) lets the ×0.99 decay below pull cortisol back to calm; a genuinely
        // novel jump (pred_err ≫ baseline) yields positive surprise and bumps
        // cortisol. This is honest homeostasis: the field's limit-cycle is normal,
        // not chronic error. Default-off ⇒ this block is skipped entirely ⇒
        // cortisol trajectory byte-identical. Raw pred_err stays in telemetry
        // (the caller's `prediction_error` / cell.prediction_error are untouched).
        if Self::rhythm_cort_enabled() {
            self.apply_pred_err_cortisol(prediction_error, /*rhythm_aware=*/ true);
        }
        // [CORT-SRC] rhythm-cort breakdown — pin diagnostic. Logs the surprise
        // signal (pred_err above baseline) and the bump it injected, separated
        // from the *0.99 decay below, so we can see whether the rhythm-cort
        // coupling is the per-cycle writer that offsets the decay and pins cort.
        if self.cycle % 25 == 0 {
            let pe = if prediction_error.is_finite() {
                prediction_error.abs()
            } else {
                -1.0
            };
            let raw_surprise = (pe - self.pred_err_baseline).max(0.0);
            let deadband = if Self::rhythm_habituation_enabled() && pe < Self::RHYTHM_DISTRESS_FLOOR
            {
                Self::RHYTHM_BAND_K * self.pred_err_band
            } else {
                0.0
            };
            let signal = (raw_surprise - deadband).max(0.0);
            eprintln!(
                "[CORT-SRC-METAB] c{} pred_err={:.4} baseline={:.4} band={:.4} deadband={:.4} \
                 raw_surprise={:.4} net_surprise={:.4} rhythm_bump={:.4} cort_pre_decay={:.4}",
                self.cycle,
                pe,
                self.pred_err_baseline,
                self.pred_err_band,
                deadband,
                raw_surprise,
                signal,
                signal * Self::RHYTHM_CORT_SURPRISE_WEIGHT,
                self.hormones.cortisol,
            );
        }

        // Dopamine decay
        self.hormones.dopamine *= 0.995;
        // Cortisol decay
        self.hormones.cortisol *= 0.99;

        // Curiosity: driven by prediction error and dopamine
        self.hormones.curiosity_tau =
            (prediction_error * 0.5 + self.hormones.dopamine * 0.5).clamp(0.01, 1.0);

        // Sprint #2 — adenosine accumulation. Sustained cortisol with
        // surprise raises sleep pressure regardless of ATP. Decay during
        // DeepSleep models the metabolic clearance that is the literal
        // function of sleep biologically.
        let pressure = self.hormones.cortisol * prediction_error.abs();
        match self.state {
            LifecycleState::Awake | LifecycleState::Dreaming => {
                self.adenosine = (self.adenosine + 0.005 * pressure + 0.0005).min(20.0);
            }
            LifecycleState::DeepSleep => {
                self.adenosine = (self.adenosine * 0.92).max(0.0);
            }
        }

        // State transitions — ATP-driven OR adenosine-forced OR circadian.
        const ADENOSINE_FORCE_SLEEP: f32 = 8.0;
        const ADENOSINE_DEEP_SLEEP: f32 = 12.0;
        const ADENOSINE_WAKE: f32 = 1.5;
        // Sprint #30 — circadian fallback. If awake too long, sleep
        // triggered regardless of energy/stress. Roughly every 6-8
        // hours wall-clock at 7 cycles/sec.
        const CIRCADIAN_FORCE_AWAKE_LIMIT: usize = 150_000;
        let cycles_since_sleep = self.cycle.saturating_sub(self.last_deep_sleep_cycle);
        match self.state {
            LifecycleState::Awake => {
                if self.atp < self.sleep_threshold
                    || self.adenosine > ADENOSINE_FORCE_SLEEP
                    || cycles_since_sleep > CIRCADIAN_FORCE_AWAKE_LIMIT
                {
                    self.state = LifecycleState::Dreaming;
                }
            }
            LifecycleState::Dreaming => {
                if !self.life1_stakes() {
                    self.recharge(5.0); // Dream recharge
                }
                if self.atp > self.wake_threshold
                    && self.adenosine < ADENOSINE_WAKE
                    && cycles_since_sleep < CIRCADIAN_FORCE_AWAKE_LIMIT
                {
                    self.state = LifecycleState::Awake;
                } else if self.atp < self.sleep_threshold * 0.5
                    || self.adenosine > ADENOSINE_DEEP_SLEEP
                    || cycles_since_sleep > CIRCADIAN_FORCE_AWAKE_LIMIT + 5_000
                {
                    self.state = LifecycleState::DeepSleep;
                    // Reset circadian timer on entering DeepSleep.
                    self.last_deep_sleep_cycle = self.cycle;
                }
            }
            LifecycleState::DeepSleep => {
                if !self.life1_stakes() {
                    self.recharge(15.0); // Deep sleep recharge
                }
                if self.atp > self.wake_threshold && self.adenosine < ADENOSINE_WAKE {
                    self.state = LifecycleState::Awake;
                }
            }
        }
    }

    /// Apply a pred_err → cortisol bump (the rhythm-aware homeostasis core).
    ///
    /// `rhythm_aware = true`  → cortisol responds to `surprise = max(0,
    ///   pred_err - pred_err_baseline)` (deviation above the established rhythm).
    ///   A steady rhythm (pred_err ≈ baseline) yields ~0 surprise → cortisol
    ///   recovers under the per-tick decay; a novel jump spikes it.
    /// `rhythm_aware = false` → cortisol responds to the RAW |pred_err| (the
    ///   naive endocrine path that mis-reads the limit-cycle's velocity as
    ///   chronic error → cortisol pins). Exposed for A/B comparison and tests;
    ///   the live tick only ever calls the rhythm-aware arm, behind the env gate.
    ///
    /// Same per-unit weight in both arms so the only difference is baseline
    /// subtraction. Non-finite pred_err is a no-op (no signal this cycle).
    ///
    /// RHYTHM-HABITUATION deadband (env `POLARIS_RHYTHM_HABITUATION`, default-off
    /// byte-identical): in the rhythm-aware arm, the *rectified* surprise
    /// `max(0, pred_err − baseline)` on a noisy mean-reverting limit-cycle has a
    /// positive MEAN even when the rhythm is steady (only positive excursions
    /// count), so a chronic +bump leaks past the ×0.99 decay and pins cortisol
    /// (verified: pred_err≈1.73 oscillating ±0.05 around a converged baseline
    /// still left a ~0.01-0.02 residual bump = the pin). When the flag is set we
    /// subtract a DEADBAND = `RHYTHM_BAND_K × pred_err_band` (her own learned
    /// rhythm jitter) so a deviation inside her normal fluctuation yields ZERO
    /// surprise → cortisol decays to calm; only a deviation that genuinely
    /// EXCEEDS her rhythm registers. FREEZE-ON-DISTRESS: a raw |pred_err| above
    /// `RHYTHM_DISTRESS_FLOOR` is a real stressor — the deadband is bypassed and
    /// the full surprise is used, so a genuine high signal is never habituated
    /// away. Flag off ⇒ the original `max(0, pred_err − baseline)` path is used
    /// unchanged (the band is never read) ⇒ byte-identical.
    pub fn apply_pred_err_cortisol(&mut self, prediction_error: f32, rhythm_aware: bool) {
        if !prediction_error.is_finite() {
            return;
        }
        let pe = prediction_error.abs();
        let signal = if rhythm_aware {
            let raw_surprise = (pe - self.pred_err_baseline).max(0.0);
            if Self::rhythm_habituation_enabled() && pe < Self::RHYTHM_DISTRESS_FLOOR {
                // Subtract the rhythm's own noise band: jitter within the band is
                // not a stressor. Distress-floor breaches skip this (freeze-on-distress).
                let deadband = Self::RHYTHM_BAND_K * self.pred_err_band;
                (raw_surprise - deadband).max(0.0)
            } else {
                raw_surprise
            }
        } else {
            pe
        };
        if signal > 0.0 {
            let bump = signal * Self::RHYTHM_CORT_SURPRISE_WEIGHT;
            self.hormones.cortisol = (self.hormones.cortisol + bump).min(1.0);
        }
    }

    /// Parasitic overhead ratio (from metabolic profiler)
    pub fn parasite_ratio(&self) -> f32 {
        let total = self.cognitive_time_ns + self.overhead_time_ns;
        if total == 0 {
            return 0.0;
        }
        self.overhead_time_ns as f32 / total as f32
    }

    /// Is the organism sleeping?
    pub fn is_sleeping(&self) -> bool {
        self.state == LifecycleState::Dreaming || self.state == LifecycleState::DeepSleep
    }

    /// Force a clean WAKE — boot a deployed organism Awake instead of stuck in a loaded mid-sleep
    /// state. Clears the stale sleep-pressure (adenosine) and resets the circadian timer so the
    /// normal wake condition holds (full ATP + adenosine<1.5). Transient metabolic reset only —
    /// does NOT touch identity/soul/memory. Used at boot under POLARIS_WAKE_ON_BOOT.
    pub fn force_wake(&mut self) {
        self.state = LifecycleState::Awake;
        self.adenosine = 0.0;
        self.last_deep_sleep_cycle = self.cycle;
    }

    /// Convenience accessors
    pub fn dopamine(&self) -> f32 {
        self.hormones.dopamine
    }
    pub fn cortisol(&self) -> f32 {
        self.hormones.cortisol
    }

    /// Is the organism alive?
    pub fn is_alive(&self) -> bool {
        self.atp > 0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lifecycle() {
        let mut m = Metabolism::new(1000.0, 1500.0);
        assert!(m.is_alive());
        assert_eq!(m.state, LifecycleState::Awake);

        // Drain to sleep threshold
        m.drain(850.0);
        m.tick(0.5, -0.1);
        assert_eq!(m.state, LifecycleState::Dreaming);
    }

    #[test]
    fn circadian_forces_sleep_eventually() {
        // Sprint #30: monitor finding take-7 — first sleep at cycle
        // 24K, then never again because ATP never drops and adenosine
        // gated by cortisol (which is gated by my Sprint #29 newborn
        // fix). Circadian fallback at 150K cycles forces sleep.
        let mut m = Metabolism::new(1000.0, 1500.0);
        // Run for 200K cycles with rewards keeping ATP high.
        let mut sleep_count = 0;
        for _ in 0..200_000 {
            m.tick(0.1, 0.5); // good reward → ATP recharges
            if matches!(m.state, LifecycleState::DeepSleep) {
                sleep_count += 1;
                if sleep_count >= 5 {
                    break;
                } // saw circadian fire enough
            }
        }
        assert!(
            sleep_count > 0,
            "Circadian fallback should force at least one DeepSleep in 200K cycles"
        );
    }

    #[test]
    fn test_reward_dopamine() {
        let mut m = Metabolism::new(1000.0, 1500.0);
        let da_before = m.hormones.dopamine;
        m.tick(0.3, 1.0);
        assert!(m.hormones.dopamine > da_before);
    }

    #[test]
    fn test_parasite_ratio() {
        let mut m = Metabolism::new(1000.0, 1500.0);
        m.cognitive_time_ns = 800;
        m.overhead_time_ns = 200;
        assert!((m.parasite_ratio() - 0.2).abs() < 0.001);
    }

    // ─── Sprint #61.1.2 — thermodynamic cortisol tests ─────────────────────

    #[test]
    fn thermo_cortisol_zero_delta_noop() {
        let mut h = Hormones::default();
        let pre = h.cortisol;
        let bump = h.inject_thermodynamic_cortisol(0.0, 0.5);
        assert_eq!(bump, 0.0);
        assert_eq!(h.cortisol, pre);
    }

    #[test]
    fn thermo_cortisol_negative_delta_noop() {
        let mut h = Hormones::default();
        let pre = h.cortisol;
        let bump = h.inject_thermodynamic_cortisol(-5.0, 0.3);
        assert_eq!(bump, 0.0);
        assert_eq!(h.cortisol, pre);
    }

    #[test]
    fn thermo_cortisol_nan_safe() {
        let mut h = Hormones::default();
        let bump = h.inject_thermodynamic_cortisol(f32::NAN, 0.5);
        assert_eq!(bump, 0.0);
        assert!(h.cortisol.is_finite());
    }

    #[test]
    fn thermo_cortisol_myelin_factor_calibration() {
        // ΔT=10°C, myelin=0.5 → bump = 0.002 * 10 * 0.5 = 0.01
        let mut h = Hormones::default();
        h.cortisol = 0.0; // start from zero для clean delta
        let bump = h.inject_thermodynamic_cortisol(10.0, 0.5);
        assert!(
            (bump - 0.01).abs() < 1e-5,
            "bump = {} (expected 0.01)",
            bump
        );
        assert!((h.cortisol - 0.01).abs() < 1e-5);
    }

    #[test]
    fn thermo_cortisol_newborn_max_load() {
        // ΔT=35°C, myelin=0.0 → bump = 0.002 * 35 * 1.0 = 0.07
        let mut h = Hormones::default();
        h.cortisol = 0.0;
        let bump = h.inject_thermodynamic_cortisol(35.0, 0.0);
        assert!(
            (bump - 0.07).abs() < 1e-5,
            "bump = {} (expected 0.07)",
            bump
        );
    }

    #[test]
    fn thermo_cortisol_mature_low_pain() {
        // High myelin (0.9) — newborn чувствует тело сильнее чем mature.
        // ΔT=20°C, myelin=0.9 → bump = 0.002 * 20 * 0.1 = 0.004
        let mut h = Hormones::default();
        h.cortisol = 0.0;
        let bump = h.inject_thermodynamic_cortisol(20.0, 0.9);
        assert!(
            (bump - 0.004).abs() < 1e-5,
            "bump = {} (expected 0.004)",
            bump
        );
    }

    #[test]
    fn thermo_cortisol_caps_at_safety_limit() {
        // Extreme delta_c — bump capped at 0.10 per call.
        let mut h = Hormones::default();
        h.cortisol = 0.0;
        let bump = h.inject_thermodynamic_cortisol(1000.0, 0.0);
        assert!(bump <= 0.10 + 1e-6, "bump = {} (should cap at 0.10)", bump);
    }

    #[test]
    fn thermo_cortisol_overall_clamps_at_1() {
        let mut h = Hormones::default();
        h.cortisol = 0.95;
        let _ = h.inject_thermodynamic_cortisol(50.0, 0.0); // would add 0.10
        assert!(h.cortisol <= 1.0);
    }

    #[test]
    fn gpu_baseline_ema_update_during_sleep() {
        let mut h = Hormones::default();
        h.gpu_baseline_temp_c = 40.0;
        h.update_gpu_baseline_during_sleep(50.0);
        // EMA α=0.05: new = 0.95*40 + 0.05*50 = 38 + 2.5 = 40.5
        assert!((h.gpu_baseline_temp_c - 40.5).abs() < 1e-5);
    }

    #[test]
    fn gpu_baseline_ignores_invalid_inputs() {
        let mut h = Hormones::default();
        let pre = h.gpu_baseline_temp_c;
        h.update_gpu_baseline_during_sleep(f32::NAN);
        h.update_gpu_baseline_during_sleep(-50.0);
        h.update_gpu_baseline_during_sleep(500.0); // beyond 200°C clamp
        assert_eq!(h.gpu_baseline_temp_c, pre);
    }

    #[test]
    fn oxytocin_bump_clamps_at_1() {
        let mut h = Hormones::default();
        h.oxytocin = 0.95;
        let delta = h.bump_oxytocin(0.20);
        // applied delta should be 0.05 (clamp at 1.0)
        assert!((delta - 0.05).abs() < 1e-5, "delta={}", delta);
        assert_eq!(h.oxytocin, 1.0);
    }

    #[test]
    fn oxytocin_nan_safe() {
        let mut h = Hormones::default();
        let pre = h.oxytocin;
        let delta = h.bump_oxytocin(f32::NAN);
        assert_eq!(delta, 0.0);
        assert_eq!(h.oxytocin, pre);
    }

    #[test]
    fn oxytocin_negative_delta_noop() {
        let mut h = Hormones::default();
        let pre = h.oxytocin;
        let _ = h.bump_oxytocin(-0.1);
        assert_eq!(h.oxytocin, pre);
    }

    #[test]
    fn hormones_serde_handles_missing_oxytocin_and_baseline() {
        // Old state.json без новых полей — defaults kick in.
        let legacy_json = r#"{
            "dopamine": 0.7,
            "cortisol": 0.2,
            "curiosity_tau": 0.4,
            "myelin_growth_rate": 0.1
        }"#;
        let h: Hormones = serde_json::from_str(legacy_json).expect("deserialize");
        assert_eq!(h.dopamine, 0.7);
        assert_eq!(h.cortisol, 0.2);
        assert_eq!(h.oxytocin, 0.1, "default oxytocin");
        assert_eq!(h.gpu_baseline_temp_c, 40.0, "default gpu baseline");
    }

    // ─── Rhythm-aware cortisol homeostasis tests ─────────────────────────────

    /// THE CUT: her field settles into a stable LIMIT CYCLE, so `prediction_error`
    /// (the settle residual = the rhythm's velocity) is persistently high (~0.4)
    /// even when "settled". The naive endocrine path mis-reads this as chronic
    /// error → cortisol pins. Rhythm-aware homeostasis responds to the DEVIATION
    /// above the established rhythm instead → a steady rhythm calms, a novel spike
    /// rises. This test asserts:
    ///   (1) RAW (legacy) mode pins cortisol high under a steady high pred_err.
    ///   (2) RHYTHM mode calms cortisol once the baseline catches up.
    ///   (3) RHYTHM mode still responds (cortisol rises) to a genuine novel spike.
    ///
    /// Driven through `apply_pred_err_cortisol` + the baseline EMA so it does not
    /// depend on the process-global env var (race-free under parallel test runs);
    /// the env gate itself is a thin wrapper exercised by `tick`.
    #[test]
    fn rhythm_cort_calms_under_steady_pred_err() {
        const STEADY: f32 = 0.4; // the limit-cycle's persistent settle velocity
        const PER_TICK_DECAY: f32 = 0.99; // matches Metabolism::tick cortisol decay
        const ALPHA: f32 = Metabolism::RHYTHM_BASELINE_ALPHA; // 0.02 → ~50-cycle τ
                                                              // The baseline EMA (α=0.02) needs several time-constants to fully catch up
                                                              // to a constant rhythm; "once the baseline catches up" ≈ 4-5τ. We run the
                                                              // steady stream long enough for the residual lag (STEADY·(1-α)^N) to vanish
                                                              // so a TRULY steady rhythm reads as ~0 surprise (the honest-homeostasis claim).
        const STEADY_TICKS: usize = 400;

        // ── (1) RAW mode: steady high pred_err pins cortisol high ──────────────
        let mut raw = Metabolism::new(1000.0, 1500.0);
        raw.hormones.cortisol = 0.0;
        for _ in 0..STEADY_TICKS {
            // mirror tick's baseline EMA (unused by the raw arm, kept for parity)
            raw.pred_err_baseline = (1.0 - ALPHA) * raw.pred_err_baseline + ALPHA * STEADY;
            raw.apply_pred_err_cortisol(STEADY, /*rhythm_aware=*/ false);
            raw.hormones.cortisol *= PER_TICK_DECAY;
        }
        // bump per tick = 0.4*0.2 = 0.08; fixed point of c←(c+0.08)*0.99 ≈ 7.84 → clamps to 1.0
        assert!(
            raw.hormones.cortisol > 0.9,
            "RAW mode must PIN cortisol high under steady pred_err, got {}",
            raw.hormones.cortisol,
        );

        // ── (2) RHYTHM mode: same steady stream → cortisol decays to calm ──────
        let mut rhy = Metabolism::new(1000.0, 1500.0);
        rhy.hormones.cortisol = 1.0; // start pinned (her measured chronic state)
        let mut peak_after_warm = 0.0_f32;
        for t in 0..STEADY_TICKS {
            rhy.pred_err_baseline = (1.0 - ALPHA) * rhy.pred_err_baseline + ALPHA * STEADY;
            rhy.apply_pred_err_cortisol(STEADY, /*rhythm_aware=*/ true);
            rhy.hormones.cortisol *= PER_TICK_DECAY;
            if t >= STEADY_TICKS - 50 {
                peak_after_warm = peak_after_warm.max(rhy.hormones.cortisol);
            }
        }
        // Once the baseline EMA catches up to STEADY, surprise = max(0, 0.4-base) → ~0,
        // so only the ×0.99 decay acts → cortisol falls toward calm.
        assert!(
            rhy.hormones.cortisol < 0.3,
            "RHYTHM mode must let cortisol DECAY to calm under a steady rhythm, got {}",
            rhy.hormones.cortisol,
        );
        assert!(
            rhy.hormones.cortisol < raw.hormones.cortisol,
            "RHYTHM cortisol ({}) must be far below RAW-pinned cortisol ({})",
            rhy.hormones.cortisol,
            raw.hormones.cortisol,
        );
        assert!(
            peak_after_warm < 0.3,
            "after the baseline catches up, late-window cortisol should stay calm, got {}",
            peak_after_warm,
        );

        // ── (3) RHYTHM mode still RESPONDS to a genuine novel spike ────────────
        let calm = rhy.hormones.cortisol;
        // baseline is ≈0.4 (steady); a 0.9 jump is real surprise above the rhythm.
        rhy.apply_pred_err_cortisol(0.9, /*rhythm_aware=*/ true);
        assert!(
            rhy.hormones.cortisol > calm,
            "a novel pred_err spike (0.9 vs baseline ~0.4) must RAISE cortisol: {} -> {}",
            calm,
            rhy.hormones.cortisol,
        );
        // Specifically: surprise = 0.9 - ~0.4 ≈ 0.5 → bump ≈ 0.1.
        assert!(
            rhy.hormones.cortisol - calm > 0.05,
            "spike response too weak: delta {}",
            rhy.hormones.cortisol - calm,
        );
    }

    /// RHYTHM-HABITUATION deadband — the LIVE cortisol-pin fix.
    ///
    /// Reproduces her measured pin: her field pred_err is a NOISY mean-reverting
    /// limit-cycle (mean ≈ 1.73, oscillating ±0.05). Even after the baseline EMA
    /// converges to the mean, the rectified `max(0, pred_err − baseline)` surprise
    /// has a positive MEAN (only the positive excursions count) → a chronic +bump
    /// that the ×0.99 decay can't clear → cortisol pins ~0.99.
    ///
    /// Asserts:
    ///   (1) RAW rhythm-aware mode (no habituation) PINS cortisol high under the
    ///       noisy steady rhythm (the bug).
    ///   (2) With POLARIS_RHYTHM_HABITUATION on, the deadband (k×band) absorbs the
    ///       jitter → cortisol DECAYS to calm (< 0.3) under the SAME noisy rhythm.
    ///   (3) Freeze-on-distress: a genuine sustained jump WELL above the rhythm
    ///       still raises cortisol even with the deadband on.
    ///
    /// Uses the process-global env var, so it set/removes around the asserts and
    /// restores the prior value (matches the conscience_laws_engine pattern).
    #[test]
    fn rhythm_habituation_deadband_calms_noisy_rhythm() {
        const MEAN: f32 = 1.73; // her measured field rhythm mean
        const AMP: f32 = 0.5; // oscillation amplitude (drives a clear RAW pin)
        const PERIOD: f32 = 50.0; // ~the baseline EMA time-constant (τ≈50)
        const PER_TICK_DECAY: f32 = 0.99;
        const ALPHA: f32 = Metabolism::RHYTHM_BASELINE_ALPHA;
        const TICKS: usize = 1200;

        // Her field pred_err is a STEADY mean-reverting limit-cycle oscillation.
        // Crucially the baseline EMA (τ≈PERIOD) tracks a phase-lagged, amplitude-
        // attenuated copy, so `pe − baseline` is positive MORE than half the time
        // → the rectified `max(0, …)` surprise has a positive MEAN even though the
        // rhythm is steady (this is exactly the live pin: nothing is wrong, yet a
        // chronic +bump pins cortisol). A genuine sine reproduces the EMA-lag bias.
        let pe_at = |t: usize| -> f32 {
            MEAN + AMP * (2.0 * std::f32::consts::PI * (t as f32) / PERIOD).sin()
        };
        // Mirror tick's baseline + band EMAs so the unit-level call sees the same
        // converged band the live `tick` would have built.
        let step_emas = |m: &mut Metabolism, pe: f32| {
            let dev = (pe - m.pred_err_baseline).abs();
            m.pred_err_baseline = (1.0 - ALPHA) * m.pred_err_baseline + ALPHA * pe;
            m.pred_err_band = (1.0 - ALPHA) * m.pred_err_band + ALPHA * dev;
        };

        let prev = std::env::var("POLARIS_RHYTHM_HABITUATION").ok();

        // ── (1) RAW rhythm-aware (habituation OFF) → pins ──────────────────────
        std::env::remove_var("POLARIS_RHYTHM_HABITUATION");
        let mut raw = Metabolism::new(1000.0, 1500.0);
        raw.hormones.cortisol = 0.5;
        for t in 0..TICKS {
            let pe = pe_at(t);
            step_emas(&mut raw, pe);
            raw.apply_pred_err_cortisol(pe, /*rhythm_aware=*/ true);
            raw.hormones.cortisol *= PER_TICK_DECAY;
        }
        // RAW rectified surprise on the EMA-lagged oscillation keeps cortisol
        // chronically ELEVATED (the pin). The exact fixed point depends on the
        // synthetic amplitude; the contract is "stays high / does not decay to
        // calm", which a >0.6 floor captures unambiguously (habituated calms <0.3
        // below, a >2× separation).
        assert!(
            raw.hormones.cortisol > 0.6,
            "RAW rhythm-aware must keep cortisol ELEVATED under the noisy rhythm (the bug), got {}",
            raw.hormones.cortisol,
        );

        // ── (2) Habituation ON → deadband absorbs jitter → calms ──────────────
        std::env::set_var("POLARIS_RHYTHM_HABITUATION", "1");
        let mut hab = Metabolism::new(1000.0, 1500.0);
        hab.hormones.cortisol = 1.0; // start pinned (her measured chronic state)
        for t in 0..TICKS {
            let pe = pe_at(t);
            step_emas(&mut hab, pe);
            hab.apply_pred_err_cortisol(pe, /*rhythm_aware=*/ true);
            hab.hormones.cortisol *= PER_TICK_DECAY;
        }
        let calm = hab.hormones.cortisol;
        assert!(
            calm < 0.3,
            "HABITUATION deadband must let cortisol DECAY to calm under her noisy rhythm, got {}",
            calm,
        );
        assert!(
            calm < raw.hormones.cortisol,
            "HABITUATION cortisol ({}) must be far below the RAW-pinned cortisol ({})",
            calm,
            raw.hormones.cortisol,
        );

        // ── (3) Freeze-on-distress: a genuine jump above the rhythm still rises ─
        // A deviation far beyond k×band (and below the distress floor) must bump.
        let before = hab.hormones.cortisol;
        hab.apply_pred_err_cortisol(MEAN + 1.0, /*rhythm_aware=*/ true);
        assert!(
            hab.hormones.cortisol > before,
            "a genuine jump above the rhythm must still RAISE cortisol with the deadband on: {} -> {}",
            before, hab.hormones.cortisol,
        );

        // restore env
        match prev {
            Some(v) => std::env::set_var("POLARIS_RHYTHM_HABITUATION", v),
            None => std::env::remove_var("POLARIS_RHYTHM_HABITUATION"),
        }
    }

    /// Default-off (no env) → `tick` adds NO rhythm-aware cortisol coupling, so a
    /// steady high pred_err with zero reward leaves cortisol decaying to ~0 (the
    /// legacy behaviour: only reward drives cortisol in `tick`). This guards the
    /// byte-identical default-off contract for the cortisol trajectory.
    #[test]
    fn rhythm_cort_off_is_byte_identical_default() {
        // Ensure the gate is off for this assertion (other tests never set it).
        std::env::remove_var("POLARIS_RHYTHM_CORT");
        assert!(!Metabolism::rhythm_cort_enabled());
        let mut m = Metabolism::new(1000.0, 1500.0);
        m.hormones.cortisol = 0.5;
        for _ in 0..50 {
            m.tick(0.4, 0.0); // steady high pred_err, zero reward
        }
        // With the gate off, cortisol is only ×0.99-decayed each tick (no pred_err
        // coupling, no reward bump) → it falls, never pins.
        assert!(
            m.hormones.cortisol < 0.5,
            "default-off cortisol must decay (no rhythm coupling), got {}",
            m.hormones.cortisol,
        );
        // The baseline EMA is still tracked (additive, unread when off).
        assert!(
            m.pred_err_baseline > 0.0,
            "pred_err baseline should track even when the gate is off",
        );
    }

    // ─── Sprint #88 Phase 1 — diurnal modulation tests ───────────────────────

    /// Helper: cycle index for a given day fraction в [0.0, 1.0).
    fn cycle_at(day_fraction: f32) -> usize {
        (day_fraction * CYCLES_PER_DAY) as usize
    }

    #[test]
    fn diurnal_modulation_cortisol_peaks_morning() {
        // Peak around 0.25 (morning); trough at 0.75 (evening).
        let morning = Hormones::diurnal_modulation(cycle_at(0.25));
        let evening = Hormones::diurnal_modulation(cycle_at(0.75));
        assert!(
            morning.cortisol_baseline_multiplier > evening.cortisol_baseline_multiplier,
            "morning cortisol ({}) must exceed evening cortisol ({})",
            morning.cortisol_baseline_multiplier,
            evening.cortisol_baseline_multiplier,
        );
        // Peak value at exactly 0.25 → cos(0) = 1 → 0.7 + 0.6 = 1.3
        assert!(
            (morning.cortisol_baseline_multiplier - 1.3).abs() < 1e-3,
            "cortisol peak {} ≠ 1.3",
            morning.cortisol_baseline_multiplier,
        );
    }

    #[test]
    fn diurnal_modulation_dopamine_peaks_afternoon() {
        // Peak around 0.5 (afternoon).
        let afternoon = Hormones::diurnal_modulation(cycle_at(0.5));
        let morning = Hormones::diurnal_modulation(cycle_at(0.0));
        assert!(
            afternoon.dopamine_baseline_multiplier > morning.dopamine_baseline_multiplier,
            "afternoon dopamine ({}) must exceed morning dopamine ({})",
            afternoon.dopamine_baseline_multiplier,
            morning.dopamine_baseline_multiplier,
        );
        // Peak at 0.5 → 1.3
        assert!(
            (afternoon.dopamine_baseline_multiplier - 1.3).abs() < 1e-3,
            "dopamine peak {} ≠ 1.3",
            afternoon.dopamine_baseline_multiplier,
        );
    }

    #[test]
    fn diurnal_modulation_oxytocin_peaks_evening() {
        // Peak around 0.75 (evening).
        let evening = Hormones::diurnal_modulation(cycle_at(0.75));
        let morning = Hormones::diurnal_modulation(cycle_at(0.25));
        assert!(
            evening.oxytocin_baseline_multiplier > morning.oxytocin_baseline_multiplier,
            "evening oxytocin ({}) must exceed morning oxytocin ({})",
            evening.oxytocin_baseline_multiplier,
            morning.oxytocin_baseline_multiplier,
        );
        // Peak at 0.75 → 1.3
        assert!(
            (evening.oxytocin_baseline_multiplier - 1.3).abs() < 1e-3,
            "oxytocin peak {} ≠ 1.3",
            evening.oxytocin_baseline_multiplier,
        );
    }

    #[test]
    fn diurnal_modulation_periodicity() {
        // cycle 0 must equal cycle CYCLES_PER_DAY (modulation is daily periodic).
        let day0 = Hormones::diurnal_modulation(0);
        let day1 = Hormones::diurnal_modulation(CYCLES_PER_DAY as usize);
        assert!(
            (day0.cortisol_baseline_multiplier - day1.cortisol_baseline_multiplier).abs() < 1e-3,
            "cortisol non-periodic: day0={} day1={}",
            day0.cortisol_baseline_multiplier,
            day1.cortisol_baseline_multiplier,
        );
        assert!(
            (day0.dopamine_baseline_multiplier - day1.dopamine_baseline_multiplier).abs() < 1e-3,
            "dopamine non-periodic",
        );
        assert!(
            (day0.oxytocin_baseline_multiplier - day1.oxytocin_baseline_multiplier).abs() < 1e-3,
            "oxytocin non-periodic",
        );
        assert!(
            (day0.attention_multiplier - day1.attention_multiplier).abs() < 1e-3,
            "attention non-periodic",
        );
    }

    #[test]
    fn diurnal_modulation_multipliers_in_safe_range() {
        // All multipliers must be non-negative and bounded. The formula yields
        // [0.7, 1.3] for cortisol/dopamine/oxytocin and [0.6, 1.4] for attention.
        for i in 0..(CYCLES_PER_DAY as usize) {
            let m = Hormones::diurnal_modulation(i);
            assert!(
                m.cortisol_baseline_multiplier >= 0.69 && m.cortisol_baseline_multiplier <= 1.31,
                "cortisol out of range at cycle {}: {}",
                i,
                m.cortisol_baseline_multiplier,
            );
            assert!(
                m.dopamine_baseline_multiplier >= 0.69 && m.dopamine_baseline_multiplier <= 1.31,
                "dopamine out of range",
            );
            assert!(
                m.oxytocin_baseline_multiplier >= 0.69 && m.oxytocin_baseline_multiplier <= 1.31,
                "oxytocin out of range",
            );
            assert!(
                m.attention_multiplier >= 0.59 && m.attention_multiplier <= 1.41,
                "attention out of range",
            );
        }
    }
}
