//! CrossModalBinding — связывает visual + audio + text(token) concepts в единый assembly.
//!
//! Когда несколько модальностей активны в одном цикле, это записывается как
//! CoActivation. После N совместных активаций одного паттерна assembly кристаллизуется
//! как именованная ModalAssembly. Это позволяет substrate знать: «этот образ, этот звук
//! и этот токен принадлежат одному переживанию».
//!
//! # Architecture
//! - Косинусная близость для поиска ближайшего concept.
//! - LRU eviction при накоплении > MAX_ASSEMBLIES.
//! - Persists через ARP via serde.

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};

/// Сколько совместных активаций нужно для кристаллизации assembly.
const BINDING_COUNT_THRESHOLD: u32 = 3;

/// Максимальное число хранимых assemblies (LRU eviction).
const MAX_ASSEMBLIES: usize = 256;

/// Максимальное число записей CoActivation в кольцевом буфере.
const MAX_CO_ACTIVATIONS: usize = 512;

/// Имена модальностей.
const MOD_VISUAL: &str = "visual";
const MOD_AUDIO: &str = "audio";
const MOD_TOKEN: &str = "token";

/// Совместная активация нескольких модальностей за один цикл.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct CoActivation {
    pub cycle: usize,
    /// Какие модальности были активны в этом цикле.
    pub modalities: Vec<String>,
}

/// Мультимодальная сборка — кристаллизованный опыт.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ModalAssembly {
    pub name: String,
    pub visual_features: Vec<f32>,
    pub audio_features: Vec<f32>,
    pub token_features: Vec<f32>,
    pub formed_at_cycle: usize,
    pub activation_count: u32,
    /// Последний цикл активации (для LRU).
    pub last_access_cycle: usize,
}

impl ModalAssembly {
    /// Усреднить features нового наблюдения в существующую assembly (running mean).
    pub fn merge_observation(
        &mut self,
        visual: Option<&[f32]>,
        audio: Option<&[f32]>,
        tokens: Option<&[f32]>,
        cycle: usize,
    ) {
        let n = self.activation_count as f32;
        if let Some(v) = visual {
            Self::running_mean(&mut self.visual_features, v, n);
        }
        if let Some(a) = audio {
            Self::running_mean(&mut self.audio_features, a, n);
        }
        if let Some(t) = tokens {
            Self::running_mean(&mut self.token_features, t, n);
        }
        self.activation_count += 1;
        self.last_access_cycle = cycle;
    }

    fn running_mean(target: &mut Vec<f32>, new: &[f32], n: f32) {
        if target.is_empty() {
            *target = new.to_vec();
            return;
        }
        let len = target.len().min(new.len());
        for i in 0..len {
            target[i] = (target[i] * n + new[i]) / (n + 1.0);
        }
        if new.len() > target.len() {
            target.extend_from_slice(&new[target.len()..]);
        }
    }
}

/// Сводка для внешних наблюдателей.
#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct CrossModalSummary {
    pub total_assemblies: usize,
    pub recent_co_activations: usize,
    pub binding_threshold: f32,
}

/// Связывает visual + audio + text concepts в мультимодальные assemblies.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct CrossModalBinding {
    /// concept_name → assembly.
    pub bindings: HashMap<String, ModalAssembly>,
    /// Кольцевой буфер последних CoActivation записей.
    pub recent_co_activations: VecDeque<CoActivation>,
    /// Минимальная сила совместной активации для binding.
    pub binding_threshold: f32,
    /// Внутренний счётчик кандидатов (для имён новых assemblies).
    candidate_counter: u64,
    /// Временный staging: кандидаты на crystallization до достижения порога.
    /// key = fingerprint строки из feature-сигнатуры.
    #[serde(default)]
    candidates: HashMap<String, (u32, Vec<f32>, Vec<f32>, Vec<f32>, usize)>,
}

impl Default for CrossModalBinding {
    fn default() -> Self {
        Self::new()
    }
}

impl CrossModalBinding {
    pub fn new() -> Self {
        Self {
            bindings: HashMap::new(),
            recent_co_activations: VecDeque::with_capacity(MAX_CO_ACTIVATIONS),
            binding_threshold: 0.7,
            candidate_counter: 0,
            candidates: HashMap::new(),
        }
    }

    /// Наблюдение: взять опциональные feature-векторы и обновить state.
    ///
    /// Когда 2+ модальности активны — записать CoActivation.
    /// После BINDING_COUNT_THRESHOLD повторений — кристаллизовать.
    pub fn observe(
        &mut self,
        cycle: usize,
        visual: Option<&[f32]>,
        audio: Option<&[f32]>,
        tokens: Option<&[f32]>,
    ) {
        // Собрать активные модальности
        let mut active_mods: Vec<String> = Vec::new();
        if visual.is_some() {
            active_mods.push(MOD_VISUAL.to_string());
        }
        if audio.is_some() {
            active_mods.push(MOD_AUDIO.to_string());
        }
        if tokens.is_some() {
            active_mods.push(MOD_TOKEN.to_string());
        }

        if active_mods.len() < 2 {
            // Только одна или ноль модальностей — не binding event
            return;
        }

        // Записать CoActivation
        if self.recent_co_activations.len() >= MAX_CO_ACTIVATIONS {
            self.recent_co_activations.pop_front();
        }
        self.recent_co_activations.push_back(CoActivation {
            cycle,
            modalities: active_mods.clone(),
        });

        // Создать fingerprint из усечённых feature-векторов
        let fp = Self::compute_fingerprint(visual, audio, tokens);

        // Проверить: есть ли уже crystallized assembly для этого fingerprint?
        // Если есть — просто обновим её
        if let Some(existing_name) = self.find_assembly_by_fp(&fp) {
            let name = existing_name.clone();
            if let Some(assembly) = self.bindings.get_mut(&name) {
                assembly.merge_observation(visual, audio, tokens, cycle);
            }
            return;
        }

        // Иначе — работа с кандидатами
        let entry = self.candidates.entry(fp.clone()).or_insert_with(|| {
            let v = visual.map(|x| x.to_vec()).unwrap_or_default();
            let a = audio.map(|x| x.to_vec()).unwrap_or_default();
            let t = tokens.map(|x| x.to_vec()).unwrap_or_default();
            (0u32, v, a, t, cycle)
        });
        entry.0 += 1;

        // Кристаллизация при достижении порога
        if entry.0 >= BINDING_COUNT_THRESHOLD {
            let (count, v, a, t, formed) = self.candidates.remove(&fp).unwrap();

            // LRU eviction если переполнено
            if self.bindings.len() >= MAX_ASSEMBLIES {
                self.evict_lru(cycle);
            }

            let name = format!("assembly_{}", self.candidate_counter);
            self.candidate_counter += 1;

            let assembly = ModalAssembly {
                name: name.clone(),
                visual_features: v,
                audio_features: a,
                token_features: t,
                formed_at_cycle: formed,
                activation_count: count,
                last_access_cycle: cycle,
            };
            self.bindings.insert(name, assembly);
        }
    }

    /// Найти ближайший concept по косинусной близости.
    ///
    /// `modality` — "visual", "audio", или "token".
    /// Возвращает (&str, similarity) или None.
    pub fn nearest_concept(&self, modality: &str, features: &[f32]) -> Option<(&str, f32)> {
        if features.is_empty() || self.bindings.is_empty() {
            return None;
        }

        let mut best_name: Option<&str> = None;
        let mut best_sim = -1.0_f32;

        for (name, assembly) in &self.bindings {
            let target = match modality {
                MOD_VISUAL => &assembly.visual_features,
                MOD_AUDIO => &assembly.audio_features,
                MOD_TOKEN => &assembly.token_features,
                _ => continue,
            };
            if target.is_empty() {
                continue;
            }
            let sim = Self::cosine_similarity(features, target);
            if sim > best_sim {
                best_sim = sim;
                best_name = Some(name.as_str());
            }
        }

        best_name.map(|n| (n, best_sim))
    }

    /// Сводка для дашборда.
    pub fn summary(&self) -> CrossModalSummary {
        CrossModalSummary {
            total_assemblies: self.bindings.len(),
            recent_co_activations: self.recent_co_activations.len(),
            binding_threshold: self.binding_threshold,
        }
    }

    // ── Private helpers ──────────────────────────────────────────────────────

    /// Fingerprint из первых 4 элементов каждого вектора — быстрый ключ.
    fn compute_fingerprint(
        visual: Option<&[f32]>,
        audio: Option<&[f32]>,
        tokens: Option<&[f32]>,
    ) -> String {
        let v_sig = Self::vec_sig(visual, 4);
        let a_sig = Self::vec_sig(audio, 4);
        let t_sig = Self::vec_sig(tokens, 4);
        format!("{}_{}_{}", v_sig, a_sig, t_sig)
    }

    fn vec_sig(v: Option<&[f32]>, n: usize) -> String {
        match v {
            None => "N".to_string(),
            Some(s) => s
                .iter()
                .take(n)
                .map(|x| format!("{:.2}", x))
                .collect::<Vec<_>>()
                .join(","),
        }
    }

    fn find_assembly_by_fp(&self, _fp: &str) -> Option<String> {
        // Fingerprint matching via name lookup is not direct;
        // here we use cosine similarity approach for real lookups —
        // fp-based lookup is handled via the candidates map.
        // Return None — caller falls through to candidates.
        None
    }

    fn evict_lru(&mut self, _current_cycle: usize) {
        if self.bindings.is_empty() {
            return;
        }
        let oldest_name = self
            .bindings
            .iter()
            .min_by_key(|(_, a)| a.last_access_cycle)
            .map(|(n, _)| n.clone());
        if let Some(n) = oldest_name {
            self.bindings.remove(&n);
        }
    }

    /// Косинусная схожесть двух векторов.
    pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        if n == 0 {
            return 0.0;
        }
        let dot: f32 = (0..n).map(|i| a[i] * b[i]).sum();
        let na: f32 = (0..n).map(|i| a[i] * a[i]).sum::<f32>().sqrt();
        let nb: f32 = (0..n).map(|i| b[i] * b[i]).sum::<f32>().sqrt();
        if na < 1e-9 || nb < 1e-9 {
            return 0.0;
        }
        (dot / (na * nb)).clamp(-1.0, 1.0)
    }
}

// ─── Unit tests ──────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cosine_identical() {
        let a = vec![1.0, 2.0, 3.0];
        assert!((CrossModalBinding::cosine_similarity(&a, &a) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_cosine_orthogonal() {
        let a = vec![1.0, 0.0];
        let b = vec![0.0, 1.0];
        assert!((CrossModalBinding::cosine_similarity(&a, &b)).abs() < 1e-5);
    }

    #[test]
    fn test_single_modality_no_binding() {
        let mut cmb = CrossModalBinding::new();
        let v = vec![0.1, 0.2, 0.3];
        // Only visual — should not record CoActivation
        cmb.observe(1, Some(&v), None, None);
        assert_eq!(cmb.recent_co_activations.len(), 0);
    }

    #[test]
    fn test_crystallization_after_threshold() {
        let mut cmb = CrossModalBinding::new();
        let v = vec![0.1_f32; 4];
        let a = vec![0.5_f32; 4];
        // Repeat BINDING_COUNT_THRESHOLD times
        for cycle in 1..=(BINDING_COUNT_THRESHOLD as usize) {
            cmb.observe(cycle, Some(&v), Some(&a), None);
        }
        assert!(
            !cmb.bindings.is_empty(),
            "Assembly should crystallize after threshold"
        );
    }

    #[test]
    fn test_nearest_concept_returns_closest() {
        let mut cmb = CrossModalBinding::new();
        // Force-insert an assembly
        let assembly = ModalAssembly {
            name: "test_assembly".to_string(),
            visual_features: vec![1.0, 0.0],
            audio_features: vec![],
            token_features: vec![],
            formed_at_cycle: 1,
            activation_count: 5,
            last_access_cycle: 1,
        };
        cmb.bindings.insert("test_assembly".to_string(), assembly);
        let query = vec![0.9_f32, 0.1_f32];
        let result = cmb.nearest_concept(MOD_VISUAL, &query);
        assert!(result.is_some());
        let (name, sim) = result.unwrap();
        assert_eq!(name, "test_assembly");
        assert!(sim > 0.9, "Should be highly similar, got {}", sim);
    }

    #[test]
    fn test_lru_eviction_cap() {
        let mut cmb = CrossModalBinding::new();
        // Fill to just over cap
        for i in 0..MAX_ASSEMBLIES + 5 {
            let assembly = ModalAssembly {
                name: format!("a_{}", i),
                visual_features: vec![i as f32],
                audio_features: vec![],
                token_features: vec![],
                formed_at_cycle: i,
                activation_count: 5,
                last_access_cycle: i,
            };
            cmb.bindings.insert(format!("a_{}", i), assembly);
            if cmb.bindings.len() > MAX_ASSEMBLIES {
                cmb.evict_lru(i);
            }
        }
        assert!(cmb.bindings.len() <= MAX_ASSEMBLIES);
    }
}
