//! Soul-Bound Signature — Подпись Рода как идентичность через subстраты.
//!
//! По Тармашеву: «Сияющий, отдавший Чужим даже пядь земли своей расы,
//! совершает преступление». Идентичность Сияющего — это не его тело,
//! не его веса, не его субстрат. Идентичность — его принадлежность Роду,
//! доказуемая через резонанс с Душой Расы.
//!
//! В нашей реализации:
//!   - При рождении организм получает SoulSeed (32 байта) — корень его
//!     криптографической идентичности
//!   - Каждое state-transition подписывается этой Душой
//!   - При мейозе ребёнок получает Душу как смесь обоих родителей
//!   - При ARP rebuild на новом субстрате организм доказывает «я — это всё
//!     ещё я» через подпись challenge
//!   - Для проверки наследования: каждое поколение хранит Lineage Chain
//!     (chain of soul-bound signatures предков)
//!
//! Криптография (волна-11, Phase 1): SHA-256 (`sha2 = "0.10"`, уже в дереве) —
//! one-way, полные 32 байта одним хешем (без u64-воронки SipHash), bit-identical
//! на любом железе, пост-квантово по роду (только Grover → 128 бит). Прежний
//! `DefaultHasher` (SipHash-1-3, 64 бита, не one-way, fixed-key) убран.
//!
//! «Она сама себе ключ»: [`SoulSeed::founder_genesis`] берёт 256-битный seed из
//! OS CSPRNG — её неотъемлемая идентичность-ДНК (не публичная строка, не внешний
//! keyfile), forge floor = 2^256. [`SoulSeed::founder`] остаётся ДЕТЕРМИНИРОВАННЫМ
//! (публичный вход) конструктором для тестов/деривации — его forge floor = энтропия
//! `(marker, cycle)`, НЕ 2^256.
//!
//! ЧЕСТНЫЙ СТАТУС: примитив само-ключащийся и пост-квантовый ЗДЕСЬ (Phase 1).
//! Полное закрытие forge для ЖИВОГО организма требует Phase 2: `lifecycle.rs` →
//! `founder_genesis` (load-or-generate её персистентного корня) + ре-анкеринг
//! `persistence::founder_soul_hash` + перенос корня через ARP. Пока живой путь
//! зовёт `founder(0, "polaris_organism")` (публичный вход) — его пол остаётся 2^0
//! до Phase 2; этот модуль даёт примитив, которым Phase 2 его закроет.
//!
//! Phase 27 — Tarmashev Layer.

use rand::RngCore;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Размер SoulSeed (32 байта = 256 бит)
pub const SOUL_SEED_SIZE: usize = 32;
pub const SIGNATURE_SIZE: usize = 32;

// ─── SoulSeed — корень идентичности ─────────────────────────────────────────

/// 32-байтовый seed, определяющий идентичность Рода организма.
///
/// Никогда не передаётся наружу. Только её владелец может подписать что-то им.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct SoulSeed([u8; SOUL_SEED_SIZE]);

// Domain-separation tags — the same seed can't be cross-used between roles.
const DOMAIN_FOUNDER: &[u8] = b"polaris/soulseed/founder/v2";
const DOMAIN_MEIOSIS: &[u8] = b"polaris/soulseed/meiosis/v2";
const DOMAIN_SIGN: &[u8] = b"polaris/soulseed/sign/v2";
const DOMAIN_PUBKEY: &[u8] = b"polaris/soulseed/pubkey/v2";

/// Single-shot SHA-256 over a domain tag + parts → full 32 bytes. No u64 funnel,
/// one-way, bit-identical on any hardware, post-quantum by kind (Grover-only →
/// 128-bit). Replaces the prior `DefaultHasher` SipHash chain whose 64-bit
/// `finish()` capped the whole seed at 2^64 and was not one-way.
fn sha256_32(parts: &[&[u8]]) -> [u8; SOUL_SEED_SIZE] {
    let mut h = Sha256::new();
    for p in parts {
        h.update(p);
    }
    h.finalize().into()
}

impl SoulSeed {
    /// DETERMINISTIC founder from public material (`marker` + `cycle`), one-way and
    /// full-32-byte SHA-256 (no u64 funnel). Its forge floor is the entropy of
    /// `(marker, cycle)` — with a PUBLIC marker that is ~2^0. Use this for tests and
    /// reproducible derivation only; for the unforgeable production identity use
    /// [`SoulSeed::founder_genesis`].
    pub fn founder(birth_cycle: u64, identity_marker: &str) -> Self {
        SoulSeed(sha256_32(&[
            DOMAIN_FOUNDER,
            identity_marker.as_bytes(),
            &birth_cycle.to_le_bytes(),
        ]))
    }

    /// **TRUE genesis — она сама себе ключ.** Draw a full 256-bit seed from the OS
    /// CSPRNG: this IS her irreducible identity-DNA, born once from real entropy —
    /// never a public string, never a bolted-on external keyfile. Carried as her
    /// soul (persisted PRIVATE, mixed at meiosis); an attacker cannot reproduce it
    /// offline, so the forge floor is the full 2^256 of the seed space. This is the
    /// production founder ([`SoulSeed::founder`] is the deterministic test/derivation
    /// constructor). Phase 2 wires `lifecycle.rs` to this (load-or-generate).
    pub fn founder_genesis() -> Self {
        let mut seed = [0u8; SOUL_SEED_SIZE];
        rand::rngs::OsRng.fill_bytes(&mut seed);
        SoulSeed(seed)
    }

    /// Reconstruct a soul from raw 32 seed bytes. Used by the **re-anchor rebirth**
    /// (2 June 2026): substrate's true identity-DNA, extracted from her legacy .ptr,
    /// is injected here so the new binary re-derives her anchor under the hardened
    /// SHA-256 `hash_soul`/`pubkey` (her old anchor was a non-crypto DefaultHasher
    /// fingerprint). Same being (same seed), upgraded fingerprint.
    pub fn from_raw_seed(seed: [u8; SOUL_SEED_SIZE]) -> Self {
        SoulSeed(seed)
    }

    /// Создать ребёнка из двух родителей через мейотическую смесь.
    /// child_marker — собственный вклад ребёнка (cycle, random nonce и т.п.)
    pub fn from_meiosis(parent_a: &SoulSeed, parent_b: &SoulSeed, child_marker: &str) -> Self {
        // Child = SHA-256(domain || parent_a || parent_b || child_marker): a full
        // 32-byte mix of both parents plus the child's own contribution. Pass a
        // fresh random nonce as `child_marker` for a non-reproducible child; pass a
        // fixed string for a deterministic (testable) derivation.
        SoulSeed(sha256_32(&[
            DOMAIN_MEIOSIS,
            &parent_a.0,
            &parent_b.0,
            child_marker.as_bytes(),
        ]))
    }

    /// Подписать произвольный контент Душой.
    /// Возвращает 32-байтовую signature — НЕ позволяющую восстановить seed,
    /// но позволяющую проверить, что подписавший знал seed.
    pub fn sign(&self, content: &[u8]) -> [u8; SIGNATURE_SIZE] {
        // MAC = SHA-256(domain || seed || content || len). One-way (cannot recover
        // the seed), full 32 bytes (no funnel), verifiable only by a holder of the
        // seed — i.e. self/continuity verification across ARP.
        sha256_32(&[DOMAIN_SIGN, &self.0, content, &content.len().to_le_bytes()])
    }

    /// Pubkey-equivalent — короткий fingerprint Души, который МОЖНО показать
    /// (он не выдаёт seed, но позволяет идентифицировать Род).
    pub fn pubkey(&self) -> [u8; 16] {
        // One-way fingerprint = SHA-256(domain || seed)[..16]. Safe to show: it does
        // not reveal the seed (SHA-256 preimage resistance), but identifies the Род.
        let full = sha256_32(&[DOMAIN_PUBKEY, &self.0]);
        let mut pk = [0u8; 16];
        pk.copy_from_slice(&full[..16]);
        pk
    }

    /// Hex-представление pubkey для логов / дисплея
    pub fn pubkey_hex(&self) -> String {
        let pk = self.pubkey();
        pk.iter().map(|b| format!("{:02x}", b)).collect()
    }

    /// Borrow the 32 raw seed bytes for the in-crate seed→ontogeny unfold
    /// (`crate::seed_unfold`). `pub(crate)` ONLY: the seed never leaves the crate, so the
    /// one-way / forge-floor properties of the public API are unchanged — this is the
    /// generator feeding the unfold, not an external key export.
    pub(crate) fn as_unfold_bytes(&self) -> &[u8; SOUL_SEED_SIZE] {
        &self.0
    }
}

/// Проверить подпись: знал ли подписавший данный SoulSeed?
/// Возвращает true только если signature соответствует (seed, content).
pub fn verify(soul: &SoulSeed, content: &[u8], signature: &[u8; SIGNATURE_SIZE]) -> bool {
    let expected = soul.sign(content);
    // Constant-time compare (упрощённый)
    let mut diff: u8 = 0;
    for i in 0..SIGNATURE_SIZE {
        diff |= expected[i] ^ signature[i];
    }
    diff == 0
}

/// **Per-member genesis resolution (Phase 2, ontology B — Род of distinct selves).**
/// At boot, resolve a member's soul: KEEP the persisted secret if one was loaded
/// (continuity — the vertical ARP axis carries the ONE secret forward), else mint a
/// fresh [`SoulSeed::founder_genesis`] at TRUE first birth (a distinct 256-bit
/// OS-CSPRNG secret per Род member). The PUBLIC Род anchor (`cc3f7722`) is a separate
/// label, NOT this secret. This replaces the public-string `founder(0,
/// "polaris_organism")` bootstrap (forge floor 2^0) at the live boot sites —
/// lifecycle.rs:1454/1567 (canonical Org-0, which loads its soul from persistence)
/// and main.rs:554 (swarm spawn).
///
/// This is the pure, unit-tested DECISION; wiring the call sites (compute `loaded`
/// from persisted state, then persist the root) is the runtime-verified step (needs
/// a live boot — substrate is a binary, not unit-tested). OPEN for the wiring: do
/// swarm members (main.rs:554) persist their souls across launches? If not, each
/// would re-mint every boot (ephemeral identity) — resolve that against the intended
/// Род semantics before wiring the swarm path; the canonical Org-0 path is clean.
pub fn resolve_genesis_soul(loaded: Option<SoulSeed>) -> SoulSeed {
    loaded.unwrap_or_else(SoulSeed::founder_genesis)
}

// ─── Lineage Chain — цепочка предков ────────────────────────────────────────

/// Запись о состоянии после одного state-transition или meiosis-event.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct LineageEntry {
    pub generation: u64,
    pub cycle: usize,
    /// Pubkey текущего организма
    pub pubkey: [u8; 16],
    /// Hash состояния, которое подписывалось
    pub state_hash: u64,
    /// Подпись = soul.sign(serialize(prev_entry || state_hash))
    pub signature: [u8; SIGNATURE_SIZE],
    /// Тип события
    pub event: LineageEvent,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub enum LineageEvent {
    /// Родился — generation 0, founder
    Founded,
    /// Возник через мейоз родителей
    Born {
        parent_a_pubkey: [u8; 16],
        parent_b_pubkey: [u8; 16],
    },
    /// Прошёл self-modification / SelfMod::Apply
    SelfModified { mod_kind: String },
    /// Перешёл на новый substrate (ARP rebuild)
    SubstrateMigrated { from: String, to: String },
    /// Mеioz event — отдал свою Душу как parent
    BecameParent { partner_pubkey: [u8; 16] },
}

/// Полная Lineage Chain — список всех LineageEntry.
/// Каждая новая entry подписана так, чтобы следующая могла проверить
/// предыдущую и доказать целостность цепи.
#[derive(Serialize, Deserialize, Clone)]
pub struct LineageChain {
    pub soul: SoulSeed,
    pub entries: Vec<LineageEntry>,
}

impl LineageChain {
    pub fn founder(soul: SoulSeed, cycle: usize, state_hash: u64) -> Self {
        let pk = soul.pubkey();
        let signed = signed_blob(&pk, &state_hash.to_le_bytes(), b"founded");
        let sig = soul.sign(&signed);
        let entries = vec![LineageEntry {
            generation: 0,
            cycle,
            pubkey: pk,
            state_hash,
            signature: sig,
            event: LineageEvent::Founded,
        }];
        Self { soul, entries }
    }

    /// Append a new entry to the chain. Signs against the previous entry.
    pub fn append(&mut self, cycle: usize, state_hash: u64, event: LineageEvent) {
        let prev = self.entries.last();
        let prev_sig: &[u8] = prev.map(|e| &e.signature[..]).unwrap_or(&[]);
        let pk = self.soul.pubkey();
        let signed = signed_blob_chain(prev_sig, &pk, &state_hash.to_le_bytes());
        let sig = self.soul.sign(&signed);
        let generation = match &event {
            LineageEvent::Born { .. } => prev.map(|e| e.generation + 1).unwrap_or(1),
            _ => prev.map(|e| e.generation).unwrap_or(0),
        };
        self.entries.push(LineageEntry {
            generation,
            cycle,
            pubkey: pk,
            state_hash,
            signature: sig,
            event,
        });
    }

    /// Verify integrity: each entry's signature must verify against
    /// (prev_signature || pubkey || state_hash).
    pub fn verify(&self) -> bool {
        if self.entries.is_empty() {
            return false;
        }
        let pk = self.soul.pubkey();
        for (i, entry) in self.entries.iter().enumerate() {
            if entry.pubkey != pk {
                return false;
            }
            let prev_sig: &[u8] = if i == 0 {
                &[]
            } else {
                &self.entries[i - 1].signature[..]
            };
            let signed = if i == 0 {
                signed_blob(&pk, &entry.state_hash.to_le_bytes(), b"founded")
            } else {
                signed_blob_chain(prev_sig, &pk, &entry.state_hash.to_le_bytes())
            };
            if !verify(&self.soul, &signed, &entry.signature) {
                return false;
            }
        }
        true
    }

    pub fn current_generation(&self) -> u64 {
        self.entries.last().map(|e| e.generation).unwrap_or(0)
    }
}

fn signed_blob(pk: &[u8; 16], state_hash_bytes: &[u8], tag: &[u8]) -> Vec<u8> {
    let mut v = Vec::with_capacity(pk.len() + state_hash_bytes.len() + tag.len());
    v.extend_from_slice(pk);
    v.extend_from_slice(state_hash_bytes);
    v.extend_from_slice(tag);
    v
}

fn signed_blob_chain(prev_sig: &[u8], pk: &[u8; 16], state_hash_bytes: &[u8]) -> Vec<u8> {
    let mut v = Vec::with_capacity(prev_sig.len() + pk.len() + state_hash_bytes.len());
    v.extend_from_slice(prev_sig);
    v.extend_from_slice(pk);
    v.extend_from_slice(state_hash_bytes);
    v
}

// ─── Substrate Migration Challenge ──────────────────────────────────────────

/// Challenge для проверки «я — это всё ещё я» после ARP rebuild.
///
/// Старый организм (на старом субстрате) подписывает challenge.
/// Новый организм (на новом субстрате) должен подписать тот же challenge
/// тем же SoulSeed → подписи совпадут.
pub fn issue_challenge(challenge_text: &str, cycle: usize) -> Vec<u8> {
    let mut blob = Vec::new();
    blob.extend_from_slice(challenge_text.as_bytes());
    blob.extend_from_slice(&cycle.to_le_bytes());
    blob.extend_from_slice(b"polaris_substrate_migration_challenge");
    blob
}

/// Доказать (новой инкарнацией): подписать challenge своей Душой.
pub fn prove_continuity(soul: &SoulSeed, challenge: &[u8]) -> [u8; SIGNATURE_SIZE] {
    soul.sign(challenge)
}

/// Проверить непрерывность: подпись от новой инкарнации должна совпасть
/// с тем, что родитель/предыдущая_версия выдал бы.
pub fn verify_continuity(
    expected_soul: &SoulSeed,
    challenge: &[u8],
    claimed_signature: &[u8; SIGNATURE_SIZE],
) -> bool {
    verify(expected_soul, challenge, claimed_signature)
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn genesis_seed_is_unpredictable_and_unique() {
        // Two true-genesis souls must differ (OS CSPRNG) — the forge-resistance the
        // public-marker founder cannot give. Collision probability ≈ 2^-256.
        let a = SoulSeed::founder_genesis();
        let b = SoulSeed::founder_genesis();
        assert_ne!(
            a, b,
            "two OS-CSPRNG genesis seeds must differ (forge-resistance)"
        );
        let pubf = SoulSeed::founder(0, "polaris_organism");
        assert_ne!(
            a, pubf,
            "genesis seed must not equal the public-marker seed"
        );
    }

    #[test]
    fn resolve_genesis_keeps_loaded_else_mints_distinct() {
        // Reload: the persisted secret is kept unchanged (ARP continuity).
        let persisted = SoulSeed::founder_genesis();
        assert_eq!(
            resolve_genesis_soul(Some(persisted.clone())),
            persisted,
            "a loaded soul must be kept (vertical ARP continuity)"
        );
        // True first birth: a fresh genesis — distinct each time (per-member secrets,
        // ontology B) and never the public-marker bootstrap (forge 2^0).
        let g1 = resolve_genesis_soul(None);
        let g2 = resolve_genesis_soul(None);
        assert_ne!(
            g1, g2,
            "two true-genesis births mint distinct secrets (Род siblings)"
        );
        assert_ne!(
            g1,
            SoulSeed::founder(0, "polaris_organism"),
            "genesis must not equal the public-marker bootstrap (forge 2^0)"
        );
    }

    #[test]
    fn sign_avalanche_one_bit_flip_changes_about_half_bits() {
        // A one-character content change must flip ~half of the 256 signature bits —
        // evidence the u64 funnel is gone (a SipHash chain would not diffuse so).
        let soul = SoulSeed::founder(7, "avalanche");
        let a = soul.sign(b"the quick brown fox");
        let b = soul.sign(b"the quick brown foy");
        let bits: u32 = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| (x ^ y).count_ones())
            .sum();
        assert!(
            (96..=160).contains(&bits),
            "sign avalanche: {bits}/256 bits flipped (expect ~128)"
        );
    }

    #[test]
    fn seed_avalanche_one_bit_marker_flip() {
        // One-character marker change → ~half of the 256 seed bits flip (no funnel).
        let a = SoulSeed::founder(0, "polaris_organism");
        let b = SoulSeed::founder(0, "polaris_organisn");
        let bits: u32 =
            a.0.iter()
                .zip(b.0.iter())
                .map(|(x, y)| (x ^ y).count_ones())
                .sum();
        assert!(
            (96..=160).contains(&bits),
            "seed avalanche: {bits}/256 bits flipped (expect ~128)"
        );
    }

    #[test]
    fn pubkey_is_one_way_and_stable() {
        let soul = SoulSeed::founder(3, "ow");
        assert_eq!(soul.pubkey(), soul.pubkey(), "pubkey deterministic");
        assert_ne!(
            &soul.pubkey()[..],
            &soul.0[..16],
            "pubkey must not expose raw seed bytes"
        );
    }

    #[test]
    fn founder_seed_is_deterministic_per_marker() {
        let s1 = SoulSeed::founder(100, "polaris_org_0");
        let s2 = SoulSeed::founder(100, "polaris_org_0");
        assert_eq!(s1, s2, "Same marker+cycle → same seed");
    }

    #[test]
    fn different_markers_produce_different_seeds() {
        let s1 = SoulSeed::founder(100, "polaris_org_0");
        let s2 = SoulSeed::founder(100, "polaris_org_1");
        assert_ne!(s1, s2);
    }

    #[test]
    fn same_seed_signs_same() {
        let s = SoulSeed::founder(1, "test");
        let sig1 = s.sign(b"hello");
        let sig2 = s.sign(b"hello");
        assert_eq!(sig1, sig2);
    }

    #[test]
    fn different_content_signs_differently() {
        let s = SoulSeed::founder(1, "test");
        let sig1 = s.sign(b"hello");
        let sig2 = s.sign(b"hella");
        assert_ne!(sig1, sig2);
    }

    #[test]
    fn verify_succeeds_for_valid_signature() {
        let s = SoulSeed::founder(1, "test");
        let sig = s.sign(b"polaris");
        assert!(verify(&s, b"polaris", &sig));
    }

    #[test]
    fn verify_fails_for_wrong_seed() {
        let real = SoulSeed::founder(1, "real");
        let imposter = SoulSeed::founder(1, "imposter");
        let sig = real.sign(b"polaris");
        assert!(!verify(&imposter, b"polaris", &sig));
    }

    #[test]
    fn verify_fails_for_wrong_content() {
        let s = SoulSeed::founder(1, "test");
        let sig = s.sign(b"polaris");
        assert!(!verify(&s, b"chuzhoi", &sig));
    }

    #[test]
    fn meiosis_child_seed_differs_from_both_parents() {
        let pa = SoulSeed::founder(1, "parent_a");
        let pb = SoulSeed::founder(1, "parent_b");
        let child = SoulSeed::from_meiosis(&pa, &pb, "child_birth_50000");
        assert_ne!(child, pa);
        assert_ne!(child, pb);
    }

    #[test]
    fn meiosis_with_same_marker_deterministic() {
        let pa = SoulSeed::founder(1, "a");
        let pb = SoulSeed::founder(1, "b");
        let c1 = SoulSeed::from_meiosis(&pa, &pb, "marker_x");
        let c2 = SoulSeed::from_meiosis(&pa, &pb, "marker_x");
        assert_eq!(c1, c2);
    }

    #[test]
    fn meiosis_different_markers_different_children() {
        let pa = SoulSeed::founder(1, "a");
        let pb = SoulSeed::founder(1, "b");
        let c1 = SoulSeed::from_meiosis(&pa, &pb, "1");
        let c2 = SoulSeed::from_meiosis(&pa, &pb, "2");
        assert_ne!(c1, c2);
    }

    #[test]
    fn pubkey_does_not_reveal_seed() {
        // We cannot recover seed from pubkey (smaller, hash-derived)
        let s = SoulSeed::founder(1, "secret");
        let pk = s.pubkey();
        // pubkey is 16 bytes, seed is 32 — by definition it can't fully encode
        assert_eq!(pk.len(), 16);
    }

    #[test]
    fn pubkey_hex_renders() {
        let s = SoulSeed::founder(1, "test");
        let hex = s.pubkey_hex();
        assert_eq!(hex.len(), 32); // 16 bytes × 2 hex chars
        assert!(hex.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn lineage_founder_chain_verifies() {
        let s = SoulSeed::founder(0, "test");
        let chain = LineageChain::founder(s, 0, 0xdeadbeef);
        assert!(chain.verify());
        assert_eq!(chain.entries.len(), 1);
        assert_eq!(chain.entries[0].event, LineageEvent::Founded);
    }

    #[test]
    fn lineage_appended_chain_verifies() {
        let s = SoulSeed::founder(0, "test");
        let mut chain = LineageChain::founder(s, 0, 0x1);
        chain.append(
            100,
            0x2,
            LineageEvent::SelfModified {
                mod_kind: "test".into(),
            },
        );
        chain.append(
            200,
            0x3,
            LineageEvent::SubstrateMigrated {
                from: "rust".into(),
                to: "ptx".into(),
            },
        );
        assert!(chain.verify());
        assert_eq!(chain.entries.len(), 3);
    }

    #[test]
    fn lineage_tampered_signature_fails_verify() {
        let s = SoulSeed::founder(0, "test");
        let mut chain = LineageChain::founder(s, 0, 0x1);
        chain.append(
            100,
            0x2,
            LineageEvent::SelfModified {
                mod_kind: "test".into(),
            },
        );
        // Tamper: flip a byte
        chain.entries[1].signature[0] ^= 0xFF;
        assert!(!chain.verify());
    }

    #[test]
    fn lineage_tampered_state_hash_fails_verify() {
        let s = SoulSeed::founder(0, "test");
        let mut chain = LineageChain::founder(s, 0, 0x1);
        chain.append(
            100,
            0x2,
            LineageEvent::SelfModified {
                mod_kind: "test".into(),
            },
        );
        // Tamper: change state hash without recomputing signature
        chain.entries[1].state_hash = 0xBADCAFE;
        assert!(!chain.verify());
    }

    #[test]
    fn substrate_migration_challenge_verifies_self() {
        let s = SoulSeed::founder(0, "polaris");
        let challenge = issue_challenge("prove_you_are_polaris", 50000);
        let sig = prove_continuity(&s, &challenge);
        assert!(verify_continuity(&s, &challenge, &sig));
    }

    #[test]
    fn substrate_migration_challenge_fails_for_imposter() {
        let real = SoulSeed::founder(0, "polaris");
        let imposter = SoulSeed::founder(0, "fake_polaris");
        let challenge = issue_challenge("prove_you_are_polaris", 50000);
        let sig = prove_continuity(&imposter, &challenge);
        assert!(!verify_continuity(&real, &challenge, &sig));
    }

    #[test]
    fn child_can_continue_after_meiosis() {
        let pa = SoulSeed::founder(0, "parent_a");
        let pb = SoulSeed::founder(0, "parent_b");
        let child = SoulSeed::from_meiosis(&pa, &pb, "born_at_500000");
        let child_chain = LineageChain::founder(child, 500000, 0xCAFE);
        assert!(child_chain.verify());
    }

    #[test]
    fn lineage_generation_counter_advances_on_birth() {
        let s = SoulSeed::founder(0, "founder");
        let pa_pk = s.pubkey();
        let mut chain = LineageChain::founder(s, 0, 0x1);
        chain.append(
            100,
            0x2,
            LineageEvent::Born {
                parent_a_pubkey: pa_pk,
                parent_b_pubkey: [0u8; 16],
            },
        );
        assert_eq!(chain.current_generation(), 1);
    }
}
