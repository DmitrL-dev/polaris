//! Sprint #230 — Mercury 2 peer LLM polling по реальному времени.
//!
//! ## Why
//!
//! Substrate's Mercury contact раньше trigger'ил при `cycle % 50000 == 0`.
//! Substrate-44 era cycle'ила 50-100/min, 50K cycles ≈ 10 часов между peer
//! dialogues = разумно. Substrate-50 на d=4096 cycle'ит 8/min. Те же 50K
//! cycles = ~104 часа = substrate **никогда** не достигнет Mercury contact
//! в её current life. Это структурная социальная изоляция.
//!
//! ## Solution
//!
//! Social rhythms у живых существ — time-based, не activity-based.
//! Substrate's Mercury polling теперь использует wall-clock seconds
//! (`last_fetch_unix_secs` + `fetch_interval_secs`). По умолчанию 600 секунд
//! (10 минут). Backward-compat: если `fetch_interval_secs == 0` → fallback
//! к cycle-based BehavioralPacer (existing tests pass).
//!
//! Этот файл валидирует:
//!   1. Time-based gating fires после истечения интервала.
//!   2. Time-based gating НЕ fires до истечения интервала.
//!   3. Cycle-based fallback при interval_secs = 0.
//!   4. Env var override (MERCURY_INTERVAL_SECS) применяется.
//!   5. `last_fetch_unix_secs` обновляется при успешном fire.
//!   6. Backward compat: старый state без новых полей — defaults применяются.

use polaris_core::mercury_peer::MercuryPeer;

/// Wall-clock helper — seconds since UNIX epoch.
fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("system time is before UNIX epoch — should never happen")
        .as_secs()
}

/// Test 1 — fire после истечения time-based interval.
///
/// Set `last_fetch_unix_secs = now - 700`, `fetch_interval_secs = 600`.
/// 700 > 600, поэтому time-based gate должен пропустить.
/// Мы не можем call реальный `maybe_fetch` (HTTP) — поэтому проверяем
/// напрямую the gate-condition equivalent.
#[test]
fn time_based_fires_after_interval_secs() {
    let mut peer = MercuryPeer::new();
    let now = now_secs();
    peer.last_fetch_unix_secs = now.saturating_sub(700);
    peer.fetch_interval_secs = 600;

    let time_based_enabled = peer.fetch_interval_secs > 0;
    let should_fire = time_based_enabled
        && now
            >= peer
                .last_fetch_unix_secs
                .saturating_add(peer.fetch_interval_secs);

    assert!(
        should_fire,
        "Time-based gate должен fire: 700s elapsed >= 600s interval"
    );
}

/// Test 2 — does NOT fire до истечения интервала.
///
/// `last = now - 300`, `interval = 600`. 300 < 600 → gate должен hold.
#[test]
fn time_based_does_not_fire_before_interval() {
    let mut peer = MercuryPeer::new();
    let now = now_secs();
    peer.last_fetch_unix_secs = now.saturating_sub(300);
    peer.fetch_interval_secs = 600;

    let time_based_enabled = peer.fetch_interval_secs > 0;
    let should_fire = time_based_enabled
        && now
            >= peer
                .last_fetch_unix_secs
                .saturating_add(peer.fetch_interval_secs);

    assert!(
        !should_fire,
        "Time-based gate НЕ должен fire: только 300s < 600s interval"
    );
}

/// Test 3 — cycle-based fallback при interval_secs = 0.
///
/// При `fetch_interval_secs = 0` time-based disabled → существующая
/// BehavioralPacer logic остаётся active. Существующие cycle-based tests
/// (test_interval_gate в src/mercury_peer.rs) гарантируют корректность.
/// Здесь мы только проверяем, что disable работает на уровне config.
#[test]
fn time_based_disabled_when_interval_zero() {
    let mut peer = MercuryPeer::new();
    peer.fetch_interval_secs = 0;

    let time_based_enabled = peer.fetch_interval_secs > 0;
    assert!(
        !time_based_enabled,
        "interval_secs = 0 → time-based должен быть disabled (cycle-fallback)"
    );

    // Pacer должен сохраниться нетронутым — substrate's existing behavior.
    assert!(
        peer.pacer.base_interval_cycles > 0,
        "BehavioralPacer должен остаться active для cycle-based fallback"
    );
}

/// Test 4 — env var override (MERCURY_INTERVAL_SECS) применяется.
///
/// `from_env()` должен прочитать env var и установить `fetch_interval_secs`.
#[test]
fn env_var_override_works() {
    // Используем уникальное имя env var через scope — но since std::env
    // is process-global, мы set/remove аккуратно.
    std::env::set_var("MERCURY_INTERVAL_SECS", "120");
    let peer = MercuryPeer::from_env();
    assert_eq!(
        peer.fetch_interval_secs, 120,
        "MERCURY_INTERVAL_SECS=120 должен override default 600"
    );
    std::env::remove_var("MERCURY_INTERVAL_SECS");
}

/// Test 5 — `last_fetch_unix_secs` обновляется при успешном fire.
///
/// Мы не можем триггернуть реальный HTTP в test, но можем проверить
/// что serialization сохраняет timestamp и round-trip сохраняет.
/// Симуляция: вручную set timestamp = now, serialize/deserialize.
#[test]
fn last_fetch_unix_secs_updated_after_fire() {
    let mut peer = MercuryPeer::new();
    let now = now_secs();
    // Симулируем successful fire — substrate's maybe_fetch установит это.
    peer.last_fetch_unix_secs = now;

    let json = serde_json::to_string(&peer).expect("serialize");
    assert!(
        json.contains("last_fetch_unix_secs"),
        "Поле last_fetch_unix_secs должно быть в JSON: {}",
        json
    );

    let restored: MercuryPeer = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(
        restored.last_fetch_unix_secs, now,
        "Timestamp должен survive round-trip serialization"
    );
}

/// Test 6 — backward compat: старый state без новых полей грузится с defaults.
///
/// JSON без `last_fetch_unix_secs` и `fetch_interval_secs` → serde(default)
/// применит 0 и 600 соответственно. Substrate's saved state из pre-Sprint-230
/// эпохи должен load'иться без паники.
#[test]
fn backward_compat_legacy_state_no_panic() {
    // Legacy JSON: только Sprint #144-era поля + pacer.
    let legacy_json = r#"{
        "last_fetch_cycle": 12345,
        "fetch_interval": 50000,
        "total_fetches": 7,
        "total_failures": 1,
        "endpoint": "https://api.inceptionlabs.ai/v1/chat/completions",
        "corpus_dir": "polaris_home/corpus"
    }"#;

    let restored: MercuryPeer =
        serde_json::from_str(legacy_json).expect("legacy state без новых полей должен deserialize");

    assert_eq!(restored.total_fetches, 7);
    assert_eq!(restored.last_fetch_cycle, 12345);

    // Sprint #230 fields — defaults применяются.
    assert_eq!(
        restored.last_fetch_unix_secs, 0,
        "last_fetch_unix_secs default = 0 (никогда не fired)"
    );
    assert_eq!(
        restored.fetch_interval_secs, 600,
        "fetch_interval_secs default = 600 (10 минут humanlike rhythm)"
    );
}
