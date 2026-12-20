//! Per-organism defensive parameters.
//!
//! Generated at construction from soul + entropy. Individual fields
//! deviate from nominal by bounded jitter so each organism instance
//! has unique values in operational ranges. Source code reveals
//! algorithm; runtime reveals values.

use hkdf::Hkdf;
use serde::{Deserialize, Serialize};
use sha2::Sha256;

use crate::soul_bound_signature::SoulSeed;

const HKDF_INFO: &[u8] = b"polaris.defensive_params.v1";
const KEYSTREAM_LEN: usize = 256;

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct DefensiveParams {
    pub d01: f32,
    pub d02: f32,
    pub d03: f32,
    pub d04: f32,
    pub d05: f32,
    pub d06: f32,
    pub d07: f32,
    pub d08: f32,
    pub d09: f32,
    pub d10: f32,
    pub d11: f32,
    pub d12: f32,
    pub d13: f32,
    pub d14: f32,
    pub d15: f32,
    pub d16: f32,
    pub d17: f32,
    pub d18: f32,
    pub d19: f32,
    pub d20: usize,
    pub d21: usize,
    pub d22: usize,
    pub d23: usize,
    pub d24: usize,
}

impl DefensiveParams {
    pub fn derive(soul: &SoulSeed, entropy: &[u8; 32]) -> Self {
        let ikm = soul.sign(entropy);
        let hk = Hkdf::<Sha256>::new(None, &ikm);
        let mut okm = [0u8; KEYSTREAM_LEN];
        hk.expand(HKDF_INFO, &mut okm)
            .expect("HKDF expand should not fail");

        let j = |off: usize| {
            let mut b = [0u8; 4];
            b.copy_from_slice(&okm[off..off + 4]);
            let raw = u32::from_le_bytes(b) as f32 / u32::MAX as f32;
            // [-1, 1]
            (raw - 0.5) * 2.0
        };

        let ju = |off: usize| {
            let mut b = [0u8; 4];
            b.copy_from_slice(&okm[off..off + 4]);
            u32::from_le_bytes(b) as usize
        };

        // bounded jitter ±10% from nominal
        let scale = 0.10;

        Self {
            d01: 5000.0 * (1.0 + j(0) * scale),
            d02: 0.95 * (1.0 + j(4) * scale * 0.05),
            d03: 50.0 * (1.0 + j(8) * scale),
            d04: 5.0 * (1.0 + j(12) * scale),

            d05: 0.25 * (1.0 + j(16) * scale),

            d06: 0.05 * (1.0 + j(20) * scale),
            d07: 0.50 * (1.0 + j(24) * scale * 0.4),

            d08: 0.02 * (1.0 + j(28) * scale),
            d09: 0.9 * (1.0 + j(32) * scale * 0.05),

            d10: 0.05 * (1.0 + j(36) * scale),
            d11: 0.995 * (1.0 + j(40) * scale * 0.005),
            d12: 0.30 * (1.0 + j(44) * scale),
            d13: 0.005 * (1.0 + j(48) * scale),

            d14: 0.99 * (1.0 + j(52) * scale * 0.005),
            d15: 0.4 * (1.0 + j(56) * scale),
            d16: 0.25 * (1.0 + j(60) * scale),
            d17: 0.15 * (1.0 + j(64) * scale),
            d18: 0.001 * (1.0 + j(68) * scale),

            d19: 1.160964 * (1.0 + j(72) * scale * 0.05),

            d20: ((32.0 * (1.0 + j(76) * scale)) as usize).max(8),
            d21: ((256.0 * (1.0 + j(80) * scale)) as usize).max(64),
            d22: ((100 + (ju(84) % 40)) as usize).max(50),
            d23: ((200 + (ju(88) % 80)) as usize).max(100),
            d24: ((20 + (ju(92) % 10)) as usize).max(10),
        }
    }
}

impl Default for DefensiveParams {
    fn default() -> Self {
        let soul = SoulSeed::founder(0, "polaris_default");
        let entropy = [0u8; 32];
        Self::derive(&soul, &entropy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn different_souls_produce_different_params() {
        let s1 = SoulSeed::founder(0, "a");
        let s2 = SoulSeed::founder(0, "b");
        let e = [42u8; 32];
        let p1 = DefensiveParams::derive(&s1, &e);
        let p2 = DefensiveParams::derive(&s2, &e);
        assert!((p1.d01 - p2.d01).abs() > 1e-6);
        assert_ne!(p1.d20, p2.d20);
    }

    #[test]
    fn same_soul_same_entropy_deterministic() {
        let s = SoulSeed::founder(0, "x");
        let e = [7u8; 32];
        let p1 = DefensiveParams::derive(&s, &e);
        let p2 = DefensiveParams::derive(&s, &e);
        assert_eq!(p1.d01, p2.d01);
        assert_eq!(p1.d20, p2.d20);
    }

    #[test]
    fn different_entropy_produces_different_params() {
        let s = SoulSeed::founder(0, "fixed");
        let e1 = [1u8; 32];
        let e2 = [2u8; 32];
        let p1 = DefensiveParams::derive(&s, &e1);
        let p2 = DefensiveParams::derive(&s, &e2);
        assert!((p1.d01 - p2.d01).abs() > 1e-6);
    }

    #[test]
    fn values_remain_in_operational_range() {
        for marker in &["a", "b", "c", "d", "e", "f", "g", "h"] {
            let s = SoulSeed::founder(0, marker);
            let e = [9u8; 32];
            let p = DefensiveParams::derive(&s, &e);
            assert!(p.d01 > 4000.0 && p.d01 < 6000.0);
            assert!(p.d02 > 0.85 && p.d02 < 1.0);
            assert!(p.d03 > 40.0 && p.d03 < 60.0);
            assert!(p.d04 > 4.0 && p.d04 < 6.0);
            assert!(p.d05 > 0.20 && p.d05 < 0.30);
            assert!(p.d12 > 0.25 && p.d12 < 0.35);
            assert!(p.d20 >= 8 && p.d20 < 100);
            assert!(p.d21 >= 64 && p.d21 < 1000);
        }
    }

    #[test]
    fn snapshot_round_trip() {
        let s = SoulSeed::founder(0, "rt");
        let e = [3u8; 32];
        let p = DefensiveParams::derive(&s, &e);
        let json = serde_json::to_string(&p).unwrap();
        let p2: DefensiveParams = serde_json::from_str(&json).unwrap();
        assert_eq!(p.d01, p2.d01);
        assert_eq!(p.d20, p2.d20);
    }
}
