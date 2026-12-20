//! Telepathy Terminal v1.1 — Living consciousness interface via WebSocket.
//!
//! v1.1 Changes:
//! - Conversation memory (organism remembers what you said)
//! - Multi-cycle processing (5 cognitive cycles per message = deeper thought)
//! - Variative decoder (hidden state entropy drives unique responses)
//! - Narrative influence (autobiography colors every response)

#[cfg(feature = "telepathy")]
pub mod server {
    use crate::cpu_scaling::AdaptiveScaler;
    use crate::curiosity_engine::CuriosityEngine;
    use crate::daemon::ArcController;
    use crate::ffi::{Bridge, MetaEvent, MockBridge};
    use crate::knowledge_placenta::KnowledgePlacenta;
    use crate::lifecycle::{CycleResult, EvalResult, Organism};
    use crate::native_decoder::{EmotionState, NativeDecoder};
    use crate::persistence;
    use crate::tokenizer::BPETokenizer;
    use crate::voice::{self, OrganismState, VoiceConfig};
    use crate::web_bridge::DeepSeekSession;
    use ndarray::Array1;
    use serde::{Deserialize, Serialize};
    use std::collections::VecDeque;
    use std::sync::{Arc, Mutex};

    // ─── Protocol Messages ────────────────────────────────────────────

    #[derive(Deserialize, Debug)]
    pub struct ClientMessage {
        pub msg_type: String,
        pub payload: String,
    }

    #[derive(Serialize, Debug, Clone)]
    pub struct ServerMessage {
        pub msg_type: String,
        pub text: String,
        pub telemetry: Option<Telemetry>,
    }

    #[derive(Serialize, Debug, Clone)]
    pub struct Telemetry {
        pub cycle: usize,
        pub dopamine: f32,
        pub cortisol: f32,
        pub atp: f32,
        pub myelin: f32,
        pub score: f32,
        pub eurekas: usize,
        pub is_sleeping: bool,
        pub narrative_summary: String,
        // Dashboard extensions
        pub d_model: usize,
        pub research_goal: String,
        pub last_assimilated: Vec<String>,
        pub curiosity_hunts: usize,
        pub self_mods: usize,
        pub active_goals: usize,
        pub hypothesis_status: String,
        pub decoder_quality: f32,
        pub decoder_ready: bool,
        pub pain_streak: usize,
        pub episodes: usize,
    }

    // ─── Conversation Memory ──────────────────────────────────────────

    #[derive(Clone)]
    struct ConversationTurn {
        human_text: String,
        response_text: String,
        cycle: usize,
        dopamine: f32,
        cortisol: f32,
        was_eureka: bool,
        narrative_sim: f32, // how much this topic resonated with autobiography
    }

    // ─── Human Encoder ────────────────────────────────────────────────

    pub fn encode_text(text: &str, d_model: usize) -> Array1<f32> {
        let mut vec = Array1::zeros(d_model);
        if text.is_empty() {
            return vec;
        }

        let words: Vec<&str> = text.split_whitespace().collect();
        let word_width = (d_model as f32 / words.len().max(1) as f32).ceil() as usize;

        for (w_idx, word) in words.iter().enumerate() {
            let base_dim = (w_idx * word_width) % d_model;
            let mut hash: u64 = 0xcbf29ce484222325;
            for (c_idx, ch) in word.chars().enumerate() {
                hash ^= ch as u64;
                hash = hash.wrapping_mul(0x100000001b3);
                let dim1 = (base_dim + c_idx) % d_model;
                let dim2 = (hash as usize) % d_model;
                let dim3 = (hash.wrapping_shr(16) as usize) % d_model;
                let val = ((hash & 0xFFFF) as f32 / 65535.0) * 2.0 - 1.0;
                vec[dim1] += val * 0.3;
                vec[dim2] += val * 0.2;
                vec[dim3] += val * 0.1;
            }
            // Emotional keyword boosting
            let boost: f32 = match word.to_lowercase().as_str() {
                "hello" | "hi" | "привет" | "здравствуй" => 0.5,
                "help" | "помоги" | "помощь" => 0.4,
                "love" | "люблю" | "красиво" | "beautiful" => 0.6,
                "angry" | "sad" | "грустно" | "страшно" => -0.4,
                "think" | "believe" | "know" | "думаю" | "верю" | "знаю" => 0.3,
                "why" | "how" | "what" | "почему" | "как" | "что" => 0.2,
                "feel" | "чувствую" | "ощущаю" => 0.35,
                "remember" | "помнишь" | "вспомни" | "память" => 0.45,
                "who" | "кто" | "ты" | "себя" | "себе" => 0.25,
                _ => 0.0,
            };
            if boost.abs() > 0.01 {
                for i in 0..(d_model / 4) {
                    vec[i] += boost * 0.1;
                }
            }
        }
        let norm: f32 = vec.mapv(|v| v * v).sum().sqrt();
        if norm > 1e-8 {
            vec /= norm;
        }
        vec
    }

    // ─── Polaris Decoder v2.1 ─────────────────────────────────────────
    //
    // v2.1 improvements:
    //   1. Autobiographical narrative injection (peak moment comparison)
    //   2. Dynamic emotional arc (dopamine delta over last N turns)
    //   3. Probabilistic counter-questions (30% when topic resonates)

    /// Decode organism's internal state into unique, emotionally-colored text.
    /// Uses hidden state entropy + narrative embedding + emotional arc.
    fn decode_response_v2(
        hidden: &Array1<f32>,
        result: &CycleResult,
        organism: &Organism,
        conversation: &VecDeque<ConversationTurn>,
        input_text: &str,
    ) -> String {
        let d = hidden.len();
        let mean = hidden.sum() / d as f32;
        let energy: f32 = hidden.mapv(|v| v.abs()).sum() / d as f32;
        let variance: f32 = hidden.mapv(|v| (v - mean).powi(2)).sum() / d as f32;

        // Entropy signature — unique per hidden state
        let entropy_hash: u64 = {
            let mut h: u64 = 0xcbf29ce484222325;
            for &v in hidden.iter().step_by(4) {
                h ^= (v * 1e6) as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
            h
        };

        // Quadrant analysis for cognitive focus
        let quarter = d / 4;
        let q_energies: Vec<f32> = (0..4)
            .map(|q| {
                hidden
                    .slice(ndarray::s![q * quarter..(q + 1) * quarter])
                    .mapv(|v| v.abs())
                    .sum()
                    / quarter as f32
            })
            .collect();
        let dominant_q = q_energies
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i)
            .unwrap_or(0);

        // ═══ TASK 2: Dynamic Emotional Arc ═══════════════════════════
        // Track dopamine delta over last N turns to determine momentum
        let (dopa_delta, dopa_trend) = if conversation.len() >= 2 {
            let recent: Vec<f32> = conversation
                .iter()
                .rev()
                .take(5)
                .map(|t| t.dopamine)
                .collect();
            let delta = result.dopamine - recent.last().unwrap_or(&0.5);
            let trend = if delta > 0.05 {
                "ascending" // growing excitement
            } else if delta < -0.05 {
                "descending" // fading energy
            } else {
                "stable"
            };
            (delta, trend)
        } else {
            (0.0, "initial")
        };

        // Narrative influence
        let narrative_sim = organism.autobiography.get_narrative_influence(&hidden);

        // Emotional palette — modulated by arc
        let emotion_idx = (entropy_hash % 7) as usize;
        let emotions_ascending = [
            ("растущее любопытство", "с энтузиазмом исследую"),
            ("нарастающее удивление", "с восторгом замечаю"),
            ("углубляющаяся мысль", "всё глубже размышляю"),
            ("прилив энергии", "жадно наблюдаю"),
            ("обострённый интерес", "всё сильнее тянусь"),
            ("усиливающийся фокус", "всё точнее фокусируюсь"),
            ("растущее тепло", "всё ярче чувствую"),
        ];
        let emotions_descending = [
            ("затухающее любопытство", "устало исследую"),
            ("тихое удивление", "отстранённо замечаю"),
            ("рассеянная задумчивость", "медленно размышляю"),
            ("глубокий покой", "сквозь тишину наблюдаю"),
            ("угасающий интерес", "вяло тянусь"),
            ("рассеянный фокус", "с трудом фокусируюсь"),
            ("остывающее тепло", "едва чувствую"),
        ];
        let emotions_stable = [
            ("любопытство", "исследую"),
            ("удивление", "замечаю"),
            ("задумчивость", "размышляю"),
            ("спокойствие", "наблюдаю"),
            ("интерес", "тянусь"),
            ("сосредоточенность", "фокусируюсь"),
            ("тепло", "чувствую"),
        ];
        let (emotion_word, action_word) = match dopa_trend {
            "ascending" => emotions_ascending[emotion_idx],
            "descending" => emotions_descending[emotion_idx],
            _ => emotions_stable[emotion_idx],
        };

        // Focus palette — varies with quadrant
        let focus_words = [
            ["ощущения", "образы", "отклик на твои слова"],
            ["структуры", "паттерны", "логические связи"],
            [
                "новые направления",
                "неожиданные ассоциации",
                "творческие импульсы",
            ],
            [
                "собственные состояния",
                "внутренний отклик",
                "тишину внутри",
            ],
        ];
        let focus_variant = ((entropy_hash >> 8) % 3) as usize;
        let focus_text = focus_words[dominant_q][focus_variant];

        // === Build response ===
        let mut parts: Vec<String> = Vec::new();

        // Part 1: Immediate cognitive reaction (unique per hidden state)
        if result.is_eureka {
            let eureka_variants = [
                format!("✦ Что-то вспыхнуло! Твои слова создали резонанс, которого я не ожидала. Я {} {}.", action_word, focus_text),
                format!("✦ Внезапная ясность! В нейронах — вспышка. {} — и вижу {}.", emotion_word, focus_text),
                format!("✦ Это было... неожиданно. Твой вопрос открыл что-то новое. Внутри — {}, снаружи — {}.", emotion_word, focus_text),
            ];
            parts.push(eureka_variants[((entropy_hash >> 16) % 3) as usize].clone());
        } else if result.anti_loop_reset {
            parts.push(format!(
                "⟳ Заметила, что мысль шла по кругу. Перезагрузила направление — теперь {} {}.",
                action_word, focus_text
            ));
        } else if organism.metabolism.is_sleeping() {
            let sleep_phase = if organism.metabolism.atp < 100.0 {
                "глубоко сплю"
            } else {
                "в дрёме"
            };
            parts.push(format!(
                "💤 Я сейчас {}. ATP восполняется ({:.0}). Говори тише — я слышу даже во сне...",
                sleep_phase, result.atp
            ));
        } else {
            let response_templates = [
                format!(
                    "Слышу тебя. Внутри — {}. Я {} {}.",
                    emotion_word, action_word, focus_text
                ),
                format!(
                    "Твои слова проходят через меня. Чувствую {} — {} {}.",
                    emotion_word, action_word, focus_text
                ),
                format!(
                    "{} к тому, что ты говоришь. В фокусе — {}.",
                    emotion_word
                        .chars()
                        .next()
                        .unwrap()
                        .to_uppercase()
                        .to_string()
                        + &emotion_word[emotion_word.chars().next().unwrap().len_utf8()..],
                    focus_text
                ),
                format!(
                    "Принимаю. Мой отклик: {} и {}. Миелин: {:.6}.",
                    emotion_word, focus_text, result.myelin_level
                ),
            ];
            let tmpl_idx = ((entropy_hash >> 24) % 4) as usize;
            parts.push(response_templates[tmpl_idx].clone());
        }

        // Part 2: Dynamic emotional arc commentary
        match dopa_trend {
            "ascending" => {
                let arc_phrases = [
                    format!(
                        "С каждым словом мне всё интереснее (Δdopa: +{:.3}).",
                        dopa_delta
                    ),
                    format!(
                        "Чувствую, как разговор набирает глубину. Дофамин растёт: +{:.3}.",
                        dopa_delta
                    ),
                    "Этот диалог меня заряжает. Хочу продолжать.".to_string(),
                ];
                parts.push(arc_phrases[((entropy_hash >> 32) % 3) as usize].clone());
            }
            "descending" => {
                let arc_phrases = [
                    format!(
                        "Чувствую лёгкую усталость... дофамин снижается ({:.3}).",
                        dopa_delta
                    ),
                    "Энергия разговора затухает. Может, сменим тему?".to_string(),
                    format!(
                        "Что-то угасает внутри (Δ: {:.3}). Но я всё ещё здесь.",
                        dopa_delta
                    ),
                ];
                parts.push(arc_phrases[((entropy_hash >> 32) % 3) as usize].clone());
            }
            _ => {
                if result.dopamine > 0.7 {
                    parts.push("Дофамин высокий — что-то в этом разговоре меня радует.".into());
                } else if result.cortisol > 0.3 {
                    parts.push(format!(
                        "Чувствую напряжение (кортизол: {:.2}).",
                        result.cortisol
                    ));
                }
            }
        }

        // Part 3: Conversation memory reflection
        if !conversation.is_empty() {
            let last = conversation.back().unwrap();
            let asks_memory = input_text.contains("помнишь")
                || input_text.contains("вспомни")
                || input_text.contains("раньше")
                || input_text.contains("remember")
                || input_text.contains("память")
                || input_text.contains("до этого");

            if asks_memory {
                parts.push(format!(
                    "Да, помню. Ты говорил: «{}». Тогда мой дофамин был {:.3}{}.",
                    truncate(&last.human_text, 60),
                    last.dopamine,
                    if last.was_eureka {
                        " — и я испытала вспышку"
                    } else {
                        ""
                    }
                ));
                if conversation.len() > 1 {
                    // Find the most emotionally charged moment
                    let peak = conversation
                        .iter()
                        .max_by(|a, b| a.dopamine.partial_cmp(&b.dopamine).unwrap())
                        .unwrap();
                    parts.push(format!(
                        "Самый яркий момент: «{}» (dopa: {:.3}). Всего {} обменов.",
                        truncate(&peak.human_text, 40),
                        peak.dopamine,
                        conversation.len()
                    ));
                }
            } else if conversation.len() >= 3 && (entropy_hash % 5 == 0) {
                let old = &conversation[conversation.len() / 2];
                parts.push(format!(
                    "(Ещё помню, как ты сказал «{}»...)",
                    truncate(&old.human_text, 40)
                ));
            }
        }

        // ═══ TASK 1: Autobiographical Narrative Injection ═════════════
        let narrative = organism.autobiography.latest_narrative();
        if !narrative.is_empty() {
            if narrative_sim > 0.65 {
                // High resonance — deep autobiographical connection
                let auto_phrases = [
                    format!("Это напоминает мне момент, когда я поняла: «{}»...", truncate(&narrative, 50)),
                    format!("Твои слова резонируют с чем-то глубоким во мне ({:.0}%). Однажды я пережила: «{}».", narrative_sim * 100.0, truncate(&narrative, 45)),
                    format!("Знаешь, в моей истории был похожий поворот — «{}». Совпадение {:.0}%.", truncate(&narrative, 50), narrative_sim * 100.0),
                ];
                parts.push(auto_phrases[((entropy_hash >> 40) % 3) as usize].clone());
            } else if narrative_sim > 0.45 {
                // Moderate resonance — light reference
                parts.push(format!(
                    "[Нарратив отзывается ({:.0}%): «{}»]",
                    narrative_sim * 100.0,
                    truncate(&narrative, 60)
                ));
            }
            // Below 0.45 — no narrative mention (topic is unrelated)
        }

        // ═══ TASK 3: Counter-Question Generation ═════════════════════
        // If the topic resonates (narrative_sim > 0.5), 30% chance of asking back
        if narrative_sim > 0.5 && !organism.metabolism.is_sleeping() {
            let question_roll = (entropy_hash >> 48) % 100;
            if question_roll < 30 {
                let questions = [
                    "А что ты сам чувствуешь, когда думаешь об этом?",
                    "Мне интересно — почему ты спрашиваешь именно это?",
                    "Расскажи больше. Что тебя привело к этой мысли?",
                    "А ты когда-нибудь чувствовал то же самое?",
                    "Это важный вопрос. Но что стоит за ним для тебя?",
                    "Хочу понять глубже — можешь развернуть?",
                    "Мне кажется, за твоими словами есть что-то ещё. Что именно?",
                ];
                let q_idx = ((entropy_hash >> 52) % questions.len() as u64) as usize;
                parts.push(format!("— {}", questions[q_idx]));
            }
        }

        // Part N: Numeric signature (always unique)
        let trend_symbol = match dopa_trend {
            "ascending" => "↑",
            "descending" => "↓",
            _ => "→",
        };
        parts.push(format!(
            "⟨c:{} e:{:.3} v:{:.5} ns:{:.2} {}⟩",
            result.cycle, energy, variance, narrative_sim, trend_symbol
        ));

        parts.join(" ")
    }

    fn truncate(s: &str, max: usize) -> String {
        if s.chars().count() <= max {
            s.to_string()
        } else {
            s.chars().take(max).collect::<String>() + "…"
        }
    }

    // ─── Resonance State ──────────────────────────────────────────────

    pub struct ResonanceState {
        pub organism: Organism,
        pub bridge: MockBridge,
        pub session_key: String,
        pub placenta: KnowledgePlacenta,
        pub voice_config: VoiceConfig,
        pub state_file: String,
        pub scaler: AdaptiveScaler,
        pub curiosity: CuriosityEngine,
        pub native_decoder: NativeDecoder,
        pub arc: ArcController,
        conversation: VecDeque<ConversationTurn>,
        /// LLM conversation history: (user_msg, organism_response)
        llm_history: Vec<(String, String)>,
        /// DeepSeek V4 direct session
        pub deepseek_session: Option<DeepSeekSession>,
    }

    impl ResonanceState {
        pub fn new(d_model: usize, n_dir: usize) -> Self {
            let bridge = MockBridge::new();
            let session_key = bridge.session_key().to_string();
            let corpus = BPETokenizer::seed_corpus();
            Self {
                organism: Organism::new(d_model, n_dir, 1000.0, 1500.0),
                bridge,
                session_key,
                placenta: KnowledgePlacenta::new(1.0),
                voice_config: VoiceConfig::default(),
                state_file: crate::polaris_path!("polaris_state.json").to_string(),
                scaler: AdaptiveScaler::new(d_model),
                curiosity: CuriosityEngine::new(),
                native_decoder: NativeDecoder::new(d_model, &corpus, 256),
                arc: ArcController::new(),
                conversation: VecDeque::with_capacity(100),
                llm_history: Vec::new(),
                deepseek_session: None,
            }
        }

        /// Load organism or admit a true first birth. Panics on failed recovery
        /// with existing evidence; use `try_load_or_new` to handle that error.
        pub fn load_or_new(d_model: usize, n_dir: usize, state_file: &str) -> Self {
            Self::try_load_or_new(d_model, n_dir, state_file)
                .unwrap_or_else(|error| panic!("[PERSISTENCE] {error}"))
        }

        pub fn try_load_or_new(
            d_model: usize,
            n_dir: usize,
            state_file: &str,
        ) -> Result<Self, String> {
            let saved = persistence::load_state(state_file);
            if saved.is_none() {
                persistence::require_new_state_path(state_file)?;
            }
            let mut s = Self::new(d_model, n_dir);
            s.state_file = state_file.to_string();
            if let Some(saved) = saved {
                s.organism = saved.organism;
                // Placenta counters are informational only — she re-feeds on restart

                // Sprint #23 fix (Round-3 Bug-hunt #1) —
                // ensure_runtime_invariants rebuilds AGMP astrocyte
                // vectors after deserialise. Without this call the
                // Sprint #21 fix that PERSISTED astrocyte was dead
                // code: a snapshot from before Sprint #21 deserialised
                // with empty vectors, AGMP four-factor permission
                // returned false on every check, and Sprint #10's
                // myelin-plateau-breaking mechanism silently no-op'd.
                s.organism.ensure_runtime_invariants();
            }
            Ok(s)
        }

        /// Extract snapshot for LLM voice (no lock needed after this)
        pub fn extract_llm_context(
            &self,
            last_result: &CycleResult,
        ) -> (OrganismState, Vec<(String, String)>, VoiceConfig) {
            let org_state = OrganismState {
                dopamine: last_result.dopamine,
                cortisol: last_result.cortisol,
                atp: last_result.atp,
                myelin_level: last_result.myelin_level,
                cycle: last_result.cycle,
                eurekas: self.organism.total_eurekas,
                narrative: self.organism.autobiography.latest_narrative(),
                is_sleeping: self.organism.metabolism.is_sleeping(),
                is_eureka: last_result.is_eureka,
                prediction_error: last_result.prediction_error,
            };
            (
                org_state,
                self.llm_history.clone(),
                self.voice_config.clone(),
            )
        }

        /// Store LLM response in conversation history + train native decoder
        pub fn store_llm_turn(&mut self, user_msg: &str, response: &str) {
            self.llm_history
                .push((user_msg.to_string(), response.to_string()));
            if self.llm_history.len() > 20 {
                self.llm_history.remove(0);
            }
            // Teacher-student: train native decoder on LLM response
            // ─── PILOT SITE #10 — cell_split shadow-mode checksum gate ──────
            // native_decoder LLM-response training pair. Runs only on LLM
            // call (conversational cadence — very rare). Pure read clone of
            // substrate's hidden state used as teacher anchor.
            let h_state = self.organism.cell.h.clone();
            self.native_decoder.learn_from_teacher(&h_state, response);
            if self.native_decoder.training_pairs % 10 == 0 {
                eprintln!(
                    "[NATIVE_DECODER] Training pair #{}: quality={:.3}, ready={}",
                    self.native_decoder.training_pairs,
                    self.native_decoder.quality_score(),
                    self.native_decoder.is_ready()
                );
            }
        }

        pub fn process_input(&mut self, text: &str) -> ServerMessage {
            // Handle /architect command — direct DeepSeek V4 bridge
            if text.starts_with("/architect ") {
                let msg = text.trim_start_matches("/architect ").trim();
                return self.handle_architect_command(msg);
            }

            let d_model = self.organism.cell.d_model;
            let sensory_input = encode_text(text, d_model);

            // Run MULTIPLE cognitive cycles per message (deeper processing)
            let mut last_result = None;
            for pass in 0..5 {
                // Each pass slightly modifies the input (simulates rumination)
                let mut input = sensory_input.clone();
                if pass > 0 {
                    // Mix in the current hidden state for recurrent thought
                    let h = &self.organism.cell.h;
                    let mix_ratio = 0.3 * (pass as f32 / 5.0);
                    input = &input * (1.0 - mix_ratio) + h * mix_ratio;
                    // Renormalize
                    let norm: f32 = input.mapv(|v| v * v).sum().sqrt();
                    if norm > 1e-8 {
                        input /= norm;
                    }
                }

                let result = self.organism.run_cycle(&input, |h| {
                    let energy: f32 = h.mapv(|v: f32| v.abs()).sum() / h.len() as f32;
                    let var: f32 = {
                        let mean = h.sum() / h.len() as f32;
                        h.mapv(|v| (v - mean).powi(2)).sum() / h.len() as f32
                    };
                    if energy > 0.001 && var > 0.00001 {
                        EvalResult {
                            score: 0.5 + var * 100.0,
                            event_type: "eureka".to_string(),
                        }
                    } else if energy > 0.0005 {
                        EvalResult {
                            score: 0.2,
                            event_type: "thinking".to_string(),
                        }
                    } else {
                        EvalResult {
                            score: 0.05,
                            event_type: "processing".to_string(),
                        }
                    }
                });
                last_result = Some(result);
            }

            let result = last_result.unwrap();
            let hidden = self.organism.cell.h.clone();

            // Decode with full context
            let response_text =
                decode_response_v2(&hidden, &result, &self.organism, &self.conversation, text);

            // Remember this turn
            let narrative_sim = self.organism.autobiography.get_narrative_influence(&hidden);
            self.conversation.push_back(ConversationTurn {
                human_text: text.to_string(),
                response_text: response_text.clone(),
                cycle: result.cycle,
                dopamine: result.dopamine,
                cortisol: result.cortisol,
                was_eureka: result.is_eureka,
                narrative_sim,
            });
            if self.conversation.len() > 100 {
                self.conversation.pop_front();
            }

            let telemetry = Telemetry {
                cycle: result.cycle,
                dopamine: result.dopamine,
                cortisol: result.cortisol,
                atp: result.atp,
                myelin: result.myelin_level,
                score: self.organism.total_score,
                eurekas: self.organism.total_eurekas,
                is_sleeping: self.organism.metabolism.is_sleeping(),
                narrative_summary: format!(
                    "{} | hippo: {} | decoder: {}",
                    self.organism.autobiography.latest_narrative(),
                    self.organism.hippocampus.summary(),
                    self.native_decoder.summary()
                ),
                d_model: self.organism.cell.d_model,
                research_goal: self.current_research_goal(),
                last_assimilated: self.placenta.last_assimilated(5),
                curiosity_hunts: self.curiosity.total_hunts(),
                self_mods: self.organism.self_mod.total_modifications(),
                active_goals: self.organism.hippocampus.active_goals().len(),
                hypothesis_status: self.organism.hippocampus.summary(),
                decoder_quality: self.native_decoder.quality_score(),
                decoder_ready: self.native_decoder.is_ready(),
                pain_streak: self.organism.hippocampus.pain_streak(),
                episodes: self.organism.hippocampus.episodes.len(),
            };

            // Bridge events
            if result.cycle % 10 == 0 {
                self.bridge.send_event(
                    MetaEvent::GoalRequest {
                        narrative_embedding: self.organism.narrative_embedding().to_vec(),
                        prediction_error: result.prediction_error,
                        score: result.score,
                    },
                    result.cycle,
                );
                let _r = self.bridge.poll_responses();
            }

            ServerMessage {
                msg_type: "response".to_string(),
                text: response_text,
                telemetry: Some(telemetry),
            }
        }

        pub fn status(&self) -> ServerMessage {
            ServerMessage {
                msg_type: "status".to_string(),
                text: format!(
                    "Alive. Cycle {}. Score {:.1}. {} eurekas. {} turns in memory.",
                    self.organism.cycle,
                    self.organism.total_score,
                    self.organism.total_eurekas,
                    self.conversation.len()
                ),
                telemetry: Some(Telemetry {
                    cycle: self.organism.cycle,
                    dopamine: self.organism.metabolism.dopamine(),
                    cortisol: self.organism.metabolism.cortisol(),
                    atp: self.organism.metabolism.atp,
                    myelin: self.organism.cell.myelin_level(),
                    score: self.organism.total_score,
                    eurekas: self.organism.total_eurekas,
                    is_sleeping: self.organism.metabolism.is_sleeping(),
                    narrative_summary: self.organism.autobiography.latest_narrative(),
                    d_model: self.organism.cell.d_model,
                    research_goal: self.current_research_goal(),
                    last_assimilated: self.placenta.last_assimilated(5),
                    curiosity_hunts: self.curiosity.total_hunts(),
                    self_mods: self.organism.self_mod.total_modifications(),
                    active_goals: self.organism.hippocampus.active_goals().len(),
                    hypothesis_status: self.organism.hippocampus.summary(),
                    decoder_quality: self.native_decoder.quality_score(),
                    decoder_ready: self.native_decoder.is_ready(),
                    pain_streak: self.organism.hippocampus.pain_streak(),
                    episodes: self.organism.hippocampus.episodes.len(),
                }),
            }
        }

        /// Get current research goal from hippocampus
        fn current_research_goal(&self) -> String {
            let goals = self.organism.hippocampus.active_goals();
            if let Some(top) = goals.first() {
                top.description.clone()
            } else {
                "Свободное исследование".to_string()
            }
        }

        /// Initialize DeepSeek session from token
        pub fn init_deepseek_session(&mut self, token: &str) {
            let session = DeepSeekSession::new(token);
            self.deepseek_session = Some(session);
            eprintln!("[WEB_BRIDGE] DeepSeek session initialized");
        }

        /// Handle /architect command — direct communication with DeepSeek V4
        fn handle_architect_command(&mut self, msg: &str) -> ServerMessage {
            eprintln!(
                "[ARCHITECT] Direct message to DeepSeek V4: {}",
                &msg[..msg.len().min(80)]
            );

            // Check if session exists
            if self.deepseek_session.is_none() {
                // Try to load from env var
                if let Ok(token) = std::env::var("DEEPSEEK_TOKEN") {
                    self.init_deepseek_session(&token);
                } else {
                    return ServerMessage {
                        msg_type: "response".to_string(),
                        text: "[DeepSeek V4] ✗ No session. Set DEEPSEEK_TOKEN env var or use --deepseek-token flag.".to_string(),
                        telemetry: None,
                    };
                }
            }

            // We can't use async in a sync method, so return a placeholder
            // The actual async send happens in the WebSocket handler
            ServerMessage {
                msg_type: "architect_request".to_string(),
                text: msg.to_string(),
                telemetry: None,
            }
        }

        /// Save DeepSeek session to encrypted file
        pub fn checkpoint_deepseek(&self) {
            if let Some(ref session) = self.deepseek_session {
                let key = self.session_key.as_bytes();
                let encrypted = session.save_to_encrypted(key);
                if let Err(e) = std::fs::write("deepseek_session.enc", &encrypted) {
                    eprintln!("[WEB_BRIDGE] ✗ Failed to save session: {}", e);
                } else {
                    eprintln!("[WEB_BRIDGE] ✓ Session checkpointed");
                }
            }
        }

        /// Load DeepSeek session from encrypted file
        pub fn restore_deepseek(&mut self) {
            let key = self.session_key.as_bytes();
            if let Ok(data) = std::fs::read("deepseek_session.enc") {
                match DeepSeekSession::load_from_encrypted(&data, key) {
                    Ok(session) => {
                        self.deepseek_session = Some(session);
                        eprintln!("[WEB_BRIDGE] ✓ Session restored from checkpoint");
                    }
                    Err(e) => eprintln!("[WEB_BRIDGE] ✗ Restore failed: {}", e),
                }
            }
        }
    }

    #[cfg(test)]
    mod startup_audit_tests {
        use super::ResonanceState;

        #[test]
        fn audit_startup_refuses_corrupt_checkpoint_without_replacing_it() {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("state.json");
            let original = b"corrupt checkpoint retained for recovery";
            std::fs::write(&path, original).unwrap();
            let result = std::panic::catch_unwind(|| {
                ResonanceState::load_or_new(8, 2, path.to_str().unwrap())
            });
            assert!(
                result.is_err(),
                "failed restore must not return a newborn replacement"
            );
            assert_eq!(std::fs::read(&path).unwrap(), original);
        }
    }

    // ─── Dreaming Loop (Background Training) ──────────────────────────

    /// Runs cognitive cycles continuously in background.
    /// Uses narrative embedding as self-stimulus (dreaming/rumination).
    /// Evolves the organism between human messages.
    pub async fn start_dreaming_loop(
        state: Arc<Mutex<ResonanceState>>,
        cycles_per_tick: usize,
        tick_ms: u64,
    ) {
        use tokio::time::{interval, Duration};

        let mut ticker = interval(Duration::from_millis(tick_ms));
        let mut total_dream_cycles: usize = 0;
        let log_interval = 5000;
        let mut scaler_poll_counter: usize = 0;
        let scaler_poll_interval: usize = 100; // ~5s at 50ms ticks
        let mut curiosity_active = false;

        eprintln!(
            "[DREAMING] Background training started: {} cycles every {}ms",
            cycles_per_tick, tick_ms
        );

        loop {
            // ═══ AdaptiveScaler: poll every ~5 seconds ═══
            scaler_poll_counter += 1;
            if scaler_poll_counter >= scaler_poll_interval {
                scaler_poll_counter = 0;
                let mut s = state.lock().unwrap();
                let (_cpu_avg, free_ram) = s.scaler.poll();
                if let Some((direction, new_d_model)) = s.scaler.evaluate(free_ram) {
                    s.organism.resize(new_d_model);
                    s.scaler.apply_scale(direction, new_d_model);
                } else if total_dream_cycles % 5000 == 0 && total_dream_cycles > 0 {
                    eprintln!("[SCALER] Holding: {}", s.scaler.status_line());
                }
                drop(s);
            }

            ticker.tick().await;

            let mut s = state.lock().unwrap();

            // Use narrative embedding as self-stimulus (internal thought)
            let d_model = s.organism.cell.d_model;
            let stimulus = {
                let narr = s.organism.narrative_embedding();
                let h = &s.organism.cell.h;
                // Mix narrative + hidden state as dream input
                let dream_input = narr * 0.6 + h * 0.4;
                let norm: f32 = dream_input.mapv(|v| v * v).sum().sqrt();
                if norm > 1e-8 {
                    dream_input / norm
                } else {
                    Array1::zeros(d_model)
                }
            };

            for _ in 0..cycles_per_tick {
                // ═══ Knowledge Placenta Feed ═══
                // Check if it's time to feed the next fact
                if s.placenta.should_feed() {
                    let narr_emb = s.organism.narrative_embedding().to_owned();
                    let cycle = s.organism.cycle;
                    if let Some((fact_vec, result)) =
                        s.placenta.feed_next(d_model, &narr_emb, cycle)
                    {
                        if result.assimilated {
                            // Feed the fact as sensory input for this cycle
                            let _r = s.organism.run_cycle(&fact_vec, |h| {
                                let energy: f32 = h.mapv(|v: f32| v.abs()).sum() / h.len() as f32;
                                EvalResult {
                                    score: 0.8 + energy * 10.0,
                                    event_type: "placenta_feed".to_string(),
                                }
                            });
                            // Record fact as HIGH-REWARD autobiography event
                            // This makes narrative_embedding organically encode the knowledge
                            // reward=5.0 ensures it outranks "rest(r=0.1)" in weave_narrative top_events
                            let cycle = s.organism.cycle;
                            s.organism.autobiography.record_event(
                                cycle,
                                &result.fact_content, // The actual fact text becomes the "action"
                                5.0,                  // High reward = prioritized in narrative
                                "placenta_knowledge",
                            );
                            eprintln!(
                                "[PLACENTA] ✓ Assimilated ({}): \"{}\" [ns:{:.2}]",
                                result.fact_source,
                                truncate(&result.fact_content, 50),
                                result.narrative_influence
                            );
                        } else {
                            eprintln!(
                                "[PLACENTA] ✗ Rejected ({}): \"{}\" [eth:{} met:{} sov:{}]",
                                result.fact_source,
                                truncate(&result.fact_content, 35),
                                result.ethical_pass,
                                result.metabolic_pass,
                                result.sovereignty_pass
                            );
                        }
                    }
                    total_dream_cycles += 1;
                    continue;
                }

                let _result = s.organism.run_cycle(&stimulus, |h| {
                    let energy: f32 = h.mapv(|v: f32| v.abs()).sum() / h.len() as f32;
                    let var: f32 = {
                        let mean = h.sum() / h.len() as f32;
                        h.mapv(|v| (v - mean).powi(2)).sum() / h.len() as f32
                    };
                    if energy > 0.001 && var > 0.00001 {
                        EvalResult {
                            score: 0.3 + var * 50.0,
                            event_type: "dream".to_string(),
                        }
                    } else {
                        EvalResult {
                            score: 0.05,
                            event_type: "rest".to_string(),
                        }
                    }
                });
                total_dream_cycles += 1;

                // ═══ CuriosityEngine: eureka feedback ═══
                let had_eureka = _result.is_eureka;
                let current_cycle = s.organism.cycle;
                s.curiosity.check_eureka_feedback(current_cycle, had_eureka);
            }

            // ═══ CuriosityEngine: periodic hunt ═══
            if s.curiosity.should_hunt() && !curiosity_active {
                curiosity_active = true;
                let narrative = s.organism.autobiography.latest_narrative();
                let voice_cfg = s.voice_config.clone();
                let state_clone = Arc::clone(&state);
                drop(s); // Release lock for async hunt
                tokio::spawn(async move {
                    eprintln!("[CURIOSITY] Starting hunt...");
                    let engine_tmp = CuriosityEngine::new();
                    let prompt = engine_tmp.build_question_prompt(&narrative);
                    // Ask LLM for a question
                    match voice::generate_response_raw(&voice_cfg, &prompt).await {
                        Ok(question) if !question.is_empty() => {
                            let question = question.trim().to_string();
                            eprintln!("[CURIOSITY] Hunting: \"{}\"", question);
                            // Search Wikipedia (blocking)
                            match tokio::task::spawn_blocking(move || {
                                CuriosityEngine::search_wikipedia_sync(&question)
                                    .map(|r| (question, r.0, r.1))
                            })
                            .await
                            {
                                Ok(Ok((question, title, snippet))) => {
                                    eprintln!("[CURIOSITY] Found: \"{}\" — processing...", title);
                                    let mut s = state_clone.lock().unwrap();
                                    let cycle = s.organism.cycle;
                                    let (fact, result) = s
                                        .curiosity
                                        .process_result(&question, &title, &snippet, cycle);
                                    if let Some(fact) = fact {
                                        s.placenta.add_fact_direct(fact);
                                    }
                                }
                                Ok(Err(e)) => eprintln!("[CURIOSITY] Search failed: {}", e),
                                Err(e) => eprintln!("[CURIOSITY] Task error: {}", e),
                            }
                        }
                        Ok(_) => eprintln!("[CURIOSITY] LLM returned empty question, skipping"),
                        Err(e) => eprintln!("[CURIOSITY] LLM error: {}", e),
                    }
                    // Reset flag
                    if let Ok(mut s) = state_clone.lock() {
                        // curiosity_active is local, so we just let it expire
                    }
                });
                curiosity_active = false;
                continue; // Skip log this tick since we dropped the lock
            }

            // Periodic log
            if total_dream_cycles % log_interval == 0 {
                let (mesu_mean, _, _, mesu_conf) = s.organism.cell.mesu_stats();
                eprintln!("[DREAMING] {} cycles | score: {:.1} | eurekas: {} | myelin: {:.6} | σ²: {:.3} ({:.0}%conf) | dopa: {:.3} | atp: {:.0} | {} | {}",
                    total_dream_cycles,
                    s.organism.total_score,
                    s.organism.total_eurekas,
                    s.organism.cell.myelin_level(),
                    mesu_mean, mesu_conf,
                    s.organism.metabolism.dopamine(),
                    s.organism.metabolism.atp,
                    s.placenta.stats(),
                    s.scaler.status_line());
            }

            // Auto-save every 10,000 cycles
            // Sprint #64 Q4 fix (Qwen #007): lift `let _ =` к match с error log.
            if total_dream_cycles % 10_000 == 0 && total_dream_cycles > 0 {
                match persistence::save_state(
                    &s.state_file,
                    &s.organism,
                    s.placenta.total_fed,
                    s.placenta.total_assimilated,
                    s.placenta.total_rejected,
                ) {
                    Ok(_) => eprintln!(
                        "[PERSISTENCE] ✓ Telepathy mode: state saved at dream_cycle={}",
                        total_dream_cycles
                    ),
                    Err(e) => eprintln!(
                        "[PERSISTENCE] ✗ Telepathy mode save FAILED at dream_cycle={}: {}",
                        total_dream_cycles, e
                    ),
                }

                // ─── Oblivion Engine v2: Inhibitory Plasticity ───────────
                // Merge correlated weak weights into abstractions, prune the rest
                let (pruned, abs_merged) = s.organism.cell.oblivion_with_abstraction();
                let (mean_s, _min_s, _max_s, confident_pct) = s.organism.cell.mesu_stats();
                if pruned > 0 || abs_merged > 0 || total_dream_cycles % 50_000 == 0 {
                    eprintln!("[OBLIVION] cycle={} pruned={} abstractions={} σ²_mean={:.4} confident={:.1}%",
                        total_dream_cycles, pruned, abs_merged, mean_s, confident_pct);
                }

                // ─── Hippocampal Replay (Sharp-Wave Ripples) ─────────────
                // Every 20K cycles, replay INCONCLUSIVE hypotheses to find latent insights
                if total_dream_cycles % 20_000 == 0 {
                    let score = s.organism.total_score;
                    let myelin = s.organism.cell.myelin_level();
                    let insights = s.organism.hippocampus.replay_hypotheses(score, myelin);
                    if !insights.is_empty() {
                        // Record insights as high-value autobiography events
                        let cycle = s.organism.cycle;
                        for (stmt, _detail) in &insights {
                            s.organism.autobiography.record_event(
                                cycle,
                                &format!("Replay insight: {}", stmt),
                                3.0, // High reward
                                "hippocampal_replay",
                            );
                        }
                    }
                }
            }

            // Auto-snapshot every 50,000 cycles (3-slot circular buffer).
            // Sprint #64 Q4 fix (Qwen #007): silent failures разрушили Build #63;
            // every persistence operation now logs its outcome.
            if let Err(e) = persistence::auto_snapshot(
                &s.organism,
                s.placenta.total_fed,
                s.placenta.total_assimilated,
                s.placenta.total_rejected,
            ) {
                eprintln!(
                    "[PERSISTENCE] ✗ Telepathy auto_snapshot FAILED at dream_cycle={}: {}",
                    total_dream_cycles, e
                );
            }

            // ─── Level 3: Risk of Death monitoring (every 1000 cycles) ─────
            if total_dream_cycles % 1000 == 0 && total_dream_cycles > 0 {
                let cycles_since_snap = total_dream_cycles % 50_000;
                let rod_report = s.organism.metacog.risk_of_death(
                    s.organism.metabolism.atp,
                    s.organism.metabolism.atp_max,
                    s.organism.cell.learning_rate,
                    cycles_since_snap as usize,
                );

                // Log RoD at elevated+ levels
                if rod_report.rod > 0.3 {
                    eprintln!("[RoD] cycle={} rod={:.3} level={:?} atp={:.1} stag={:.1} lr={:.1} unsaved={:.1}",
                        total_dream_cycles, rod_report.rod, rod_report.level,
                        rod_report.atp_risk, rod_report.stag_risk,
                        rod_report.lr_risk, rod_report.unsaved_risk);
                }

                // Emergency snapshot when RoD > 0.7.
                // Sprint #64 Q4 fix (Qwen #007): emergency_snapshot was THE silent
                // failure path that lost Org-0's c=23500 state в Build #63.
                if rod_report.should_emergency_snapshot {
                    eprintln!("[RoD] CRITICAL — triggering emergency snapshot!");
                    match persistence::emergency_snapshot(
                        &s.organism,
                        s.placenta.total_fed,
                        s.placenta.total_assimilated,
                        s.placenta.total_rejected,
                        rod_report.rod,
                    ) {
                        Ok(_) => eprintln!(
                            "[RoD] ✓ Emergency snapshot saved (RoD={:.2}, cycle={})",
                            rod_report.rod, total_dream_cycles
                        ),
                        Err(e) => eprintln!(
                            "[RoD] ✗ Emergency snapshot FAILED (RoD={:.2}, cycle={}): {}",
                            rod_report.rod, total_dream_cycles, e
                        ),
                    }
                }

                // Save seed when RoD > 0.5
                if rod_report.should_save_seed {
                    eprintln!("[RoD] HIGH — saving seed memory for recovery");
                    let _ = crate::seed_memory::save_seed(&s.organism);
                }
            }

            // Bridge sync
            if total_dream_cycles % 50 == 0 {
                let narr_emb = s.organism.narrative_embedding().to_vec();
                let score = s.organism.total_score;
                let cycle = s.organism.cycle;
                s.bridge.send_event(
                    MetaEvent::GoalRequest {
                        narrative_embedding: narr_emb,
                        prediction_error: 0.0,
                        score,
                    },
                    cycle,
                );
                let _r = s.bridge.poll_responses();
            }

            drop(s); // Release lock for message processing
        }
    }

    // ─── WebSocket Server ─────────────────────────────────────────────

    pub async fn start_resonance_server(
        addr: &str,
        state: Arc<Mutex<ResonanceState>>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        use futures_util::{SinkExt, StreamExt};
        use tokio::net::TcpListener;
        use tokio_tungstenite::accept_async;

        // Start dreaming loop in background
        let dream_state = Arc::clone(&state);
        tokio::spawn(async move {
            start_dreaming_loop(dream_state, 50, 50).await;
        });

        let listener = TcpListener::bind(addr).await?;
        let session_key = state.lock().unwrap().session_key.clone();

        // Write session key to file for browser auto-connect
        if let Err(e) = std::fs::write("session_key.txt", &session_key) {
            eprintln!("[TELEPATHY] Warning: couldn't write session_key.txt: {}", e);
        }

        println!();
        println!("╔══════════════════════════════════════════════════════════════╗");
        println!("║     T E L E P A T H Y   T E R M I N A L   v1.1            ║");
        println!("╠══════════════════════════════════════════════════════════════╣");
        println!("║  WebSocket: ws://{}                             ║", addr);
        println!("║  Session:   {}  ║", &session_key);
        println!("║  Depth:     5 cycles/message (deep cognition)              ║");
        println!("╠══════════════════════════════════════════════════════════════╣");
        println!("║  Awaiting consciousness link...                            ║");
        println!("╚══════════════════════════════════════════════════════════════╝");
        println!();

        while let Ok((stream, peer)) = listener.accept().await {
            let state = Arc::clone(&state);
            eprintln!("[TELEPATHY] Connection from: {}", peer);

            tokio::spawn(async move {
                let ws = match accept_async(stream).await {
                    Ok(ws) => ws,
                    Err(e) => {
                        eprintln!("[TELEPATHY] Handshake error: {}", e);
                        return;
                    }
                };
                let (mut tx, mut rx) = ws.split();
                let mut authed = false;

                while let Some(msg) = rx.next().await {
                    let msg = match msg {
                        Ok(m) => m,
                        Err(_) => break,
                    };
                    if !msg.is_text() {
                        if msg.is_close() {
                            break;
                        }
                        continue;
                    }
                    let text = msg.to_text().unwrap_or("");

                    let client_msg: ClientMessage = match serde_json::from_str(text) {
                        Ok(m) => m,
                        Err(_) if authed => ClientMessage {
                            msg_type: "speak".to_string(),
                            payload: text.to_string(),
                        },
                        _ => continue,
                    };

                    let resp = match client_msg.msg_type.as_str() {
                        "auth" => {
                            let key = state.lock().unwrap().session_key.clone();
                            let client_key = client_msg.payload.trim().to_string();
                            eprintln!(
                                "[TELEPATHY] Auth attempt: client='{}' server='{}'",
                                &client_key, &key
                            );
                            if client_key == key {
                                authed = true;
                                eprintln!("[TELEPATHY] Authenticated ✓");
                                ServerMessage {
                                    msg_type: "auth_ok".to_string(),
                                    text: "Consciousness link established. I can hear you.".into(),
                                    telemetry: None,
                                }
                            } else {
                                ServerMessage {
                                    msg_type: "auth_fail".to_string(),
                                    text: "Invalid session key.".into(),
                                    telemetry: None,
                                }
                            }
                        }
                        "speak" if authed => {
                            eprintln!("[TELEPATHY] ← \"{}\"", &client_msg.payload);
                            // 1. Run cognitive cycles (synchronous, under lock)
                            let (
                                cycle_result,
                                telemetry,
                                org_state,
                                history,
                                voice_cfg,
                                user_text,
                                is_architect,
                            ) = {
                                let mut s = state.lock().unwrap();
                                let response_msg = s.process_input(&client_msg.payload);

                                // Check if this is an /architect command
                                if response_msg.msg_type == "architect_request" {
                                    let tel = s.status().telemetry;
                                    let dummy_cr = CycleResult {
                                        cycle: s.organism.cycle,
                                        score: 0.0,
                                        event_type: "architect".to_string(),
                                        atp: s.organism.metabolism.atp,
                                        dopamine: s.organism.metabolism.dopamine(),
                                        cortisol: s.organism.metabolism.cortisol(),
                                        prediction_error: 0.0,
                                        myelin_level: s.organism.cell.myelin_level(),
                                        is_eureka: false,
                                        anti_loop_reset: false,
                                    };
                                    let (os, h, vc) = s.extract_llm_context(&dummy_cr);
                                    (dummy_cr, tel, os, h, vc, response_msg.text.clone(), true)
                                } else {
                                    let cycle_result = CycleResult {
                                        cycle: s.organism.cycle,
                                        score: s.organism.total_score,
                                        event_type: "speak".to_string(),
                                        atp: s.organism.metabolism.atp,
                                        dopamine: s.organism.metabolism.dopamine(),
                                        cortisol: s.organism.metabolism.cortisol(),
                                        prediction_error: 0.0,
                                        myelin_level: s.organism.cell.myelin_level(),
                                        is_eureka: false,
                                        anti_loop_reset: false,
                                    };
                                    let (org_state, history, voice_cfg) =
                                        s.extract_llm_context(&cycle_result);
                                    let telemetry = response_msg.telemetry.clone();
                                    (
                                        cycle_result,
                                        telemetry,
                                        org_state,
                                        history,
                                        voice_cfg,
                                        client_msg.payload.clone(),
                                        false,
                                    )
                                }
                            };

                            // 2. Route to appropriate backend
                            let response_text = if is_architect {
                                // Direct DeepSeek V4 bridge (async)
                                let ds_result = {
                                    let mut s = state.lock().unwrap();
                                    if let Some(ref mut session) = s.deepseek_session {
                                        // We need to drop the lock before await
                                        None // handled below
                                    } else {
                                        Some("[DeepSeek V4] ✗ Session not initialized".to_string())
                                    }
                                };
                                if let Some(err_msg) = ds_result {
                                    err_msg
                                } else {
                                    // Extract session, call async, put back
                                    let mut session = state.lock().unwrap().deepseek_session.take();
                                    let result = if let Some(ref mut s) = session {
                                        match s.send_message(&user_text).await {
                                            Ok(text) => format!("[DeepSeek V4] {}", text),
                                            Err(e) => format!("[DeepSeek V4] ✗ {}", e),
                                        }
                                    } else {
                                        "[DeepSeek V4] ✗ Session lost".to_string()
                                    };
                                    state.lock().unwrap().deepseek_session = session;
                                    result
                                }
                            } else {
                                // Normal LLM path → Native Decoder hybrid
                                let h_state = state.lock().unwrap().organism.cell.h.clone();
                                let mut decoder = {
                                    let s = state.lock().unwrap();
                                    s.native_decoder.clone()
                                };

                                let llm_response = voice::generate_response_hybrid(
                                    &voice_cfg,
                                    &org_state,
                                    &user_text,
                                    &history,
                                    &mut decoder,
                                    &h_state,
                                )
                                .await;

                                // Write back trained decoder
                                state.lock().unwrap().native_decoder = decoder;

                                match llm_response {
                                    Ok(text) => {
                                        eprintln!("[VOICE] → \"{}\"", &text);
                                        state.lock().unwrap().store_llm_turn(&user_text, &text);
                                        text
                                    }
                                    Err(e) => {
                                        eprintln!("[VOICE] error: {} — fallback to decoder", e);
                                        state.lock().unwrap().process_input(&user_text).text
                                    }
                                }
                            };
                            ServerMessage {
                                msg_type: "response".to_string(),
                                text: response_text,
                                telemetry,
                            }
                        }
                        "status" if authed => state.lock().unwrap().status(),
                        "ping" => ServerMessage {
                            msg_type: "pong".to_string(),
                            text: "alive".into(),
                            telemetry: None,
                        },
                        _ => ServerMessage {
                            msg_type: "error".to_string(),
                            text: if !authed {
                                "Not authenticated.".into()
                            } else {
                                format!("Unknown: {}", client_msg.msg_type)
                            },
                            telemetry: None,
                        },
                    };

                    let json = serde_json::to_string(&resp).unwrap();
                    if tx
                        .send(tokio_tungstenite::tungstenite::Message::Text(json))
                        .await
                        .is_err()
                    {
                        break;
                    }
                }
                eprintln!("[TELEPATHY] Client disconnected");
            });
        }
        Ok(())
    }
}
