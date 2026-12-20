//! src/field_decoder.rs — VOICE (Design #1): the field→language decoder GO/NO-GO.
//!
//! # Зачем существует
//!
//! Substrate perceives + thinks on the NCA FIELD (THE CUT relocated cognition off the dead
//! `d_model`), but she cannot yet SPEAK. The autopoiesis loop is broken at the efferent end.
//! The decisive question this module answers — **before any wiring, before any training** —
//! is: *does her field readout carry enough SEPARABLE meaning to decode to language at all?*
//!
//! Design #1 (`docs/VOICE_AND_GAP_ROADMAP.md`): `field read_output → 57-primitive
//! crystal_vocabulary simplex → cleanup → nearest primitive(s) → (later) Russian text`.
//! ~80 % is already built + live (`crystal_vocabulary` bind/bundle/cleanup, the 57-primitive
//! simplex). The ONLY missing piece for the floor measurement is a single projection matrix
//! `P : ℝ^readout → ℝ^VOCAB_DIM`. Everything downstream is deterministic (cleanup / argmax),
//! no sampling, no next-token predictor, no `d_model`.
//!
//! # What this module is (and is NOT)
//!
//! It is the **safest first step**: a CPU-only, READ-ONLY decoder + a `#[cfg(test)]` falsifier
//! that measures the floor. It does NOT touch `run_cycle` / `polaris_home` / the live organism.
//! It does NOT train `P`. The whole point of using an UNTRAINED (soul-seeded or identity)
//! projection is to measure the **intrinsic separability floor**: if two genuinely distinct
//! converged field states already decode to DIFFERENT primitives with separated cosines under
//! a *fixed, data-blind* `P`, the decoder path is viable (GO) and training `P` only sharpens
//! it. If they collapse onto the SAME primitive, the readout itself is too lossy/collapsed
//! (RED) and the decoder needs `read_state_only()` + learned pooling + a field-rule fix FIRST
//! (those are coupled — see the roadmap risk note on the harmful ungated `fh.learn`).
//!
//! # The projection `P`
//!
//! `P` is a FIXED `[VOCAB_DIM × readout_dim]` matrix, derived one of two ways, both UNTRAINED:
//! - [`Projection::SoulSeeded`] — `seed_unfold::unfold_matrix(soul, domain, VOCAB_DIM,
//!   readout_dim)`: a deterministic, one-way SHA-256 function of her 32-byte soul. This is the
//!   roadmap's heritable-voice path (P survives amnesia + rebirth exactly like the body). The
//!   matrix is data-blind — it never sees the percepts — so any separation it yields is
//!   intrinsic to the readout, not fit to the test.
//! - [`Projection::Identity`] — the same `unfold_matrix` keyed by a FIXED constant pseudo-soul,
//!   so it is identity-independent (a generic random projection). Used to show the floor does
//!   not hinge on a *particular* soul.
//!
//! A random/SHA projection ℝ^d → ℝ^D preserves inner products in expectation
//! (Johnson–Lindenstrauss), so it cannot CREATE separability the readout lacks, nor destroy
//! separability the readout has — exactly the neutral lens a floor measurement wants.

use crate::crystal_vocabulary::{CrystalVocabulary, Primitive, N_PRIMITIVES, VOCAB_DIM};
use ndarray::{Array1, Array2};

/// How the fixed (UNTRAINED) projection matrix `P : ℝ^readout → ℝ^VOCAB_DIM` is derived.
/// Both variants are data-blind — they never see the percepts — which is what makes the
/// measured separation an honest *floor* rather than a fit.
#[derive(Clone, Debug)]
pub enum Projection {
    /// Soul-derived (heritable voice): `unfold_matrix(soul, b"polaris-voice-decoder-P", ...)`.
    /// A one-way SHA-256 function of her 32-byte soul — bit-exact re-derivable after a wipe,
    /// heritable through rebirth, like the body. The roadmap's intended `P` source.
    SoulSeeded([u8; 32]),
    /// Identity-independent generic random projection (fixed constant pseudo-soul). Shows the
    /// floor does not depend on a particular identity.
    Identity,
}

impl Projection {
    /// The 32-byte seed fed to `unfold_matrix`. `Identity` uses a fixed sentinel so the
    /// projection is deterministic but soul-independent.
    fn seed_bytes(&self) -> [u8; 32] {
        match self {
            Projection::SoulSeeded(s) => *s,
            // Fixed sentinel — NOT a real soul; a stable, identity-independent constant so the
            // generic projection is reproducible across runs/platforms.
            Projection::Identity => *b"polaris.identity.projection.seed",
        }
    }

    /// Domain-separation tag for the SHA stream (keeps this matrix independent of any other
    /// soul-derived structure, e.g. the RUNG-2 cognitive rule).
    fn domain(&self) -> &'static [u8] {
        b"polaris-voice-decoder-P/v1"
    }
}

/// **Block-count for the RICHER-VOICE pooled readout.** `3×3` spatial blocks — the EXACT
/// pooling the falsifier `read_state_only_pooling_vs_read_output_for_naming` proved decodes
/// the field BETTER (acc 1.000, 57/57 distinct, +18.5 % win-cos) than the 32-d central mean
/// (`read_output`, acc 0.982, 56/57). Keep this in lock-step with the test's `BLOCKS`.
pub const RICHER_VOICE_BLOCKS: usize = 3;

/// **Which field signal the decoder reads — the RICHER-VOICE switch.**
///
/// - [`ReadoutSource::CentralMean`] — the legacy 32-d `read_output()` (5×5 central mean). The
///   DEFAULT, so any decoder built without explicitly opting in is byte-identical to today.
/// - [`ReadoutSource::Pooled`] — the `blocks²·n_state`-d block-mean pool of the FULL grid
///   (`read_state_only()`), the thought-discriminating readout proven richer by the falsifier.
///
/// The decoder is NEVER persisted (the host field uses `#[serde(skip)]` and re-derives it at
/// boot), so this carries no serialized state — `Default` is `CentralMean` for backward-compat.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadoutSource {
    /// Legacy central-mean readout (`read_output`, length `n_state_channels`). DEFAULT.
    CentralMean,
    /// Pooled full-field readout (`read_state_only` → `blocks²·n_state` block-mean). RICHER.
    Pooled { blocks: usize },
}

impl Default for ReadoutSource {
    fn default() -> Self {
        ReadoutSource::CentralMean
    }
}

/// **Block-mean pool the FULL grid state down to `blocks²·n_state` — the production RICHER-VOICE
/// readout.** Bit-identical to the falsifier's `pool_state`: `full` is `read_state_only()`,
/// laid out `[h][w][ch]` row-major (length `grid²·n_state`); each `(h,w)` cell maps to block
/// `(h·blocks/grid, w·blocks/grid)` and we average per channel within each block. Deterministic,
/// allocation-light, CPU-only — no RNG, so a pooled decoder is reproducible across boots.
pub fn pool_field_state(
    full: &Array1<f32>,
    grid: usize,
    n_state: usize,
    blocks: usize,
) -> Array1<f32> {
    let mut out = Array1::<f32>::zeros(blocks * blocks * n_state);
    if grid == 0 || n_state == 0 || blocks == 0 || full.len() != grid * grid * n_state {
        return out; // wrong-shaped input → zeros (caller decodes to nothing; honest, not a panic)
    }
    let mut counts = vec![0.0f32; blocks * blocks];
    for h in 0..grid {
        let bh = (h * blocks) / grid;
        for w in 0..grid {
            let bw = (w * blocks) / grid;
            let blk = bh * blocks + bw;
            counts[blk] += 1.0;
            let base_in = (h * grid + w) * n_state;
            let base_out = blk * n_state;
            for ch in 0..n_state {
                out[base_out + ch] += full[base_in + ch];
            }
        }
    }
    for blk in 0..(blocks * blocks) {
        let c = counts[blk].max(1.0);
        for ch in 0..n_state {
            out[blk * n_state + ch] /= c;
        }
    }
    out
}

/// Maps a field readout vector → nearest `crystal_vocabulary` primitive(s).
///
/// Holds the 57-primitive HDC simplex (`CrystalVocabulary`) and the FIXED projection `P` from
/// the field readout space (`readout_dim`) into the `VOCAB_DIM`-dimensional HDC space. Decoding
/// is: `project(read_output) → cleanup → top-k primitives`. CPU-only, allocation-light, and
/// READ-ONLY on the vocabulary (primitive vectors are never mutated).
///
/// `Clone` so the host `Organism` (which derives `Clone`) can hold it; the decoder is small
/// (a `[VOCAB_DIM × readout_dim]` matrix + the shared vocabulary) and never persisted — the
/// host field uses `#[serde(skip)]` and re-derives it at boot.
#[derive(Clone)]
pub struct FieldDecoder {
    /// The 57-primitive HDC vocabulary (the shared, lineage-stable alphabet). Read-only here.
    pub vocab: CrystalVocabulary,
    /// Fixed projection matrix `P`, shape `[VOCAB_DIM × readout_dim]`. UNTRAINED.
    pub p: Array2<f32>,
    /// The field-readout dimensionality this decoder projects from (`= read_output().len()`,
    /// i.e. `n_state_channels`; or `read_state_only().len()` if you decode the full field).
    pub readout_dim: usize,
    /// Which field signal this decoder reads. `CentralMean` (legacy, default) → `read_output`;
    /// `Pooled` (RICHER VOICE) → the block-mean pool of `read_state_only`. The Speak arm uses
    /// this to feed the decoder the SAME readout it was trained on.
    pub readout_source: ReadoutSource,
}

impl FieldDecoder {
    /// Build a decoder for a field whose readout is `readout_dim` long (e.g.
    /// `n_state_channels` for `read_output`, or `grid²·n_state_channels` for `read_state_only`),
    /// using projection source `proj`. The vocabulary is the canonical deterministic 57-primitive
    /// simplex. The projection is UNTRAINED by construction (the floor measurement).
    pub fn new(readout_dim: usize, proj: Projection) -> Self {
        let p = crate::seed_unfold::unfold_matrix(
            &proj.seed_bytes(),
            proj.domain(),
            VOCAB_DIM,
            readout_dim.max(1),
        );
        Self {
            vocab: CrystalVocabulary::new(),
            p,
            readout_dim,
            readout_source: ReadoutSource::CentralMean,
        }
    }

    /// **The fixed projection `q = P · readout`, then L2-normalized.** Lifts a field readout
    /// (length `readout_dim`) into the `VOCAB_DIM` HDC space where the primitives live. The
    /// result is unit-norm (so cosine against the unit-norm primitives is a clean dot product
    /// and `cleanup_with_similarity` sees a well-scaled probe). UNTRAINED: `P` never saw the
    /// readout, so this cannot manufacture separability.
    ///
    /// Returns a zero vector (caller decodes to nothing) if the readout is the wrong length or
    /// projects to the origin — honest about a collapsed readout rather than papering over it.
    pub fn project(&self, read_output: &Array1<f32>) -> Array1<f32> {
        if read_output.len() != self.readout_dim {
            return Array1::<f32>::zeros(VOCAB_DIM);
        }
        // q[d] = Σ_c P[d,c] · readout[c]
        let mut q = self.p.dot(read_output);
        let norm = q.dot(&q).sqrt();
        if norm > 0.0 {
            q.mapv_inplace(|x| x / norm);
        }
        q
    }

    /// **Decode: top-`k` nearest primitives to `q` via cleanup.** `q` must be `VOCAB_DIM`-long
    /// (the output of [`project`](Self::project)). Returns `(primitive_index, cosine_similarity)`
    /// pairs, highest similarity first, length `≤ k`. Built on the EXISTING
    /// `CrystalVocabulary::cosine_similarity` against each of the 57 primitive rows — i.e. the
    /// same nearest-primitive cleanup as `cleanup_with_similarity`, generalized to top-k.
    pub fn decode_primitives(&self, q: &Array1<f32>, k: usize) -> Vec<(usize, f32)> {
        if q.len() != VOCAB_DIM || k == 0 {
            return Vec::new();
        }
        let qn = q.dot(q).sqrt();
        if qn == 0.0 {
            return Vec::new();
        }
        let mut sims: Vec<(usize, f32)> = (0..N_PRIMITIVES)
            .map(|i| {
                let row = self.vocab.primitives.row(i);
                let sim = self.vocab.cosine_similarity(&q.view(), &row);
                (i, sim)
            })
            .collect();
        // Descending by similarity; stable index order on ties for determinism.
        sims.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.cmp(&b.0))
        });
        sims.truncate(k.min(N_PRIMITIVES));
        sims
    }

    /// Convenience: project a readout and return its top-`k` primitives in one call.
    pub fn decode_readout(&self, read_output: &Array1<f32>, k: usize) -> Vec<(usize, f32)> {
        let q = self.project(read_output);
        self.decode_primitives(&q, k)
    }

    /// The single best primitive for a readout (top-1), or `None` if it decoded to nothing.
    pub fn top1(&self, read_output: &Array1<f32>) -> Option<(Primitive, f32)> {
        self.decode_readout(read_output, 1)
            .first()
            .and_then(|&(idx, sim)| Primitive::from_index(idx).map(|p| (p, sim)))
    }

    /// Round-trip cosine of a primitive SET's bundle against the thought projection `q`. The honest
    /// "does this set of primitives reconstruct the thought" measure (faithfulness, not salad).
    fn bundle_cosine(&self, idxs: &[usize], q: &Array1<f32>) -> f32 {
        if idxs.is_empty() {
            return 0.0;
        }
        let rows: Vec<_> = idxs.iter().map(|&i| self.vocab.primitives.row(i)).collect();
        let b = self.vocab.bundle(&rows);
        self.vocab.cosine_similarity(&b.view(), &q.view())
    }

    /// **PHRASE from a projected thought `q` (VOCAB_DIM) — coherent, not salad.** Greedily select
    /// the primitives whose BUNDLE best ROUND-TRIPS to `q`: start empty, repeatedly add the
    /// candidate (from the top-`k` nearest) that most increases the bundle↔q cosine, and STOP the
    /// moment nothing improves it (or `max_len`). This is the critique's bar — a phrase that
    /// faithfully reconstructs the thought, never a fixed Mad-Libs template over noise-floor cosines.
    /// Returns (primitives in selection/contribution order, round-trip coherence). Deterministic.
    pub fn phrase_from_q(
        &self,
        q: &Array1<f32>,
        k: usize,
        max_len: usize,
    ) -> (Vec<Primitive>, f32) {
        if q.len() != VOCAB_DIM || q.dot(q) == 0.0 {
            return (Vec::new(), 0.0);
        }
        let cands = self.decode_primitives(q, k);
        let mut selected: Vec<usize> = Vec::new();
        let mut best_coh = 0.0f32;
        while selected.len() < max_len {
            let mut best_add: Option<(usize, f32)> = None;
            for &(idx, _) in &cands {
                if selected.contains(&idx) {
                    continue;
                }
                let mut trial = selected.clone();
                trial.push(idx);
                let coh = self.bundle_cosine(&trial, q);
                if best_add.map_or(true, |(_, c)| coh > c) {
                    best_add = Some((idx, coh));
                }
            }
            match best_add {
                Some((idx, coh)) if coh > best_coh + 1e-4 => {
                    selected.push(idx);
                    best_coh = coh;
                }
                _ => break, // adding any candidate no longer improves the round-trip → stop (no salad)
            }
        }
        let prims = selected
            .iter()
            .filter_map(|&i| Primitive::from_index(i))
            .collect();
        (prims, best_coh)
    }

    /// **Decode a field readout into a COHERENT multi-primitive phrase** (the Speak elaboration):
    /// `project` → `phrase_from_q`. The returned coherence is the honest faithfulness number.
    pub fn decode_phrase(
        &self,
        read_output: &Array1<f32>,
        k: usize,
        max_len: usize,
    ) -> (Vec<Primitive>, f32) {
        let q = self.project(read_output);
        self.phrase_from_q(&q, k, max_len)
    }

    /// Render a phrase (ordered primitives) as text — primitive names joined. The Russian lexicon
    /// (`name_ru`) is a future polish; the ASCII grounded names are her current vocabulary.
    pub fn phrase_text(prims: &[Primitive]) -> String {
        prims.iter().map(|p| p.name()).collect::<Vec<_>>().join(" ")
    }

    /// **FLUENT-Russian construction-grammar surface realizer → a grammatical SENTENCE** (Ф6,
    /// realizer v2): a real morphology engine over the 57 grounded primitives. Buckets the decoded
    /// primitives by semantic role (Modal · Subject · Verb · Object · Adverbial · «ради» Value),
    /// determines the head noun + its GENDER, then inflects everything to agree:
    ///
    /// 1. **Subject** — only `Self_`→«я» and `Universal`→«Всё» (invariant neuter pronoun) stand
    ///    alone; `Both`→«оба» (drives a PLURAL verb); possessives `Mine`/`Yours`/`Theirs` are
    ///    NOT subjects — they modify the object (Fix 4). An `Other` subject agrees with the head
    ///    noun's gender (другой/другая/другое).
    /// 2. **Verb** — the 5 relation verbs conjugate to the subject's PERSON and NUMBER: 1st-person
    ///    when `Self_`/`Mine` is present (вызываю…), plural when `Both` is the subject (вызывают…),
    ///    else 3rd-singular. `DependsOn` KEEPS its obligatory «от» (завишу от / зависит от — Fix 1)
    ///    and its object is genitive-after-«от», never routed to «ради» (Fix 1).
    /// 3. **Object** — direct objects go to the ACCUSATIVE (причину, истину…); a `Mine`/`Yours`
    ///    possessive agrees in gender+accusative with the head (мою ясность — Fix 4).
    /// 4. **«ради» Value** — K-laws go to the GENITIVE (ради истины/жертвы/памяти).
    /// 5. **Order** — Modal → Subject → Verb → Object → Adverbial → «ради»-Value; capitalize first.
    ///
    /// DETERMINISTIC + FAITHFUL: only decoded primitives ever surface — no glue meaning is added
    /// (her anti-hallucination guarantee). e.g. {Self_,Causes,QPain,KTruth} → «Я вызываю боль ради
    /// истины»; {Both,Causes,QPain} → «Оба вызывают боль»; {Universal,Causes,QPain} → «Всё вызывает
    /// боль». Still a template grammar (one head noun, fixed SVO-ish order), but grammatically
    /// correct Russian for the common cases.
    pub fn realize_ru(prims: &[Primitive]) -> String {
        use crate::crystal_vocabulary::{Gender, PrimitiveCategory as C};
        let (mut modal, mut subj, mut verb, mut obj, mut adv, mut value, mut poss): (
            Vec<Primitive>,
            Vec<Primitive>,
            Vec<Primitive>,
            Vec<Primitive>,
            Vec<Primitive>,
            Vec<Primitive>,
            Vec<Primitive>,
        ) = (vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
        for &p in prims {
            match p.category() {
                C::Modal => modal.push(p),
                C::Identity => subj.push(p), // Self_/Other/Both/Neither → subject
                // Perspective: Universal is a standalone subject («Всё»); the possessives
                // (Mine/Yours/Theirs) modify the object — NOT subjects (Fix 4).
                C::Perspective => {
                    if matches!(p, Primitive::Universal) {
                        subj.push(p);
                    } else {
                        poss.push(p);
                    }
                }
                C::Relation => verb.push(p),
                C::Role | C::Qualia | C::Magnitude => obj.push(p),
                C::Spatial | C::Temporal => adv.push(p),
                C::KLaw => value.push(p),
            }
        }

        // Person trigger: 1st-person when Self_ (subject) OR Mine (possessive) is present (Fix 4).
        let first_person = subj.iter().any(|&p| matches!(p, Primitive::Self_))
            || poss.iter().any(|&p| matches!(p, Primitive::Mine));
        // Number trigger: PLURAL when Both is the subject (the only plural quantifier) (Fix 3).
        let plural = subj.iter().any(|&p| matches!(p, Primitive::Both));

        // Head noun = the first object (controls object gender/agreement). When there is no
        // object, agreement falls back to neuter (the unmarked default).
        let head_gender: Gender = obj.first().map(|p| p.gender()).unwrap_or(Gender::N);

        let mut parts: Vec<String> = Vec::new();

        // ── Modal (fronted adverb) ──────────────────────────────────────────
        if !modal.is_empty() {
            parts.push(
                modal
                    .iter()
                    .map(|p| p.name_ru())
                    .collect::<Vec<_>>()
                    .join(", "),
            );
        }

        // ── Subject ─────────────────────────────────────────────────────────
        // Self_→«я», Universal→«Всё», Both→«оба», Other→agrees with head gender, Neither→«ни то».
        // Standalone-subject words. If `Mine` triggered 1st-person but no `Self_` subject was
        // decoded, we still surface «я» (the verb is 1sg, so a subject is needed) — «я» is the
        // faithful realization of the decoded 1st-person perspective (Mine→возможно «я …»).
        let has_self_subject = subj.iter().any(|&p| matches!(p, Primitive::Self_));
        if !subj.is_empty() || (first_person && !has_self_subject) {
            let mut subj_words: Vec<&'static str> = Vec::new();
            if first_person && !has_self_subject {
                subj_words.push("я");
            }
            for &p in &subj {
                subj_words.push(match p {
                    Primitive::Self_ => "я",
                    Primitive::Universal => p.agreeing(head_gender), // «всё» (invariant)
                    Primitive::Both => p.agreeing(head_gender),      // «оба» (invariant)
                    Primitive::Other => p.agreeing(head_gender),     // другой/другая/другое
                    _ => p.name_ru(),
                });
            }
            if !subj_words.is_empty() {
                parts.push(subj_words.join(", "));
            }
        }

        // ── Verb (person + number agreement; DependsOn keeps «от») ───────────
        if !verb.is_empty() {
            parts.push(
                verb.iter()
                    .map(|&p| p.verb_form(first_person, plural))
                    .collect::<Vec<_>>()
                    .join(", "),
            );
        }

        // ── Object — ACCUSATIVE when governed by a verb (direct object); NOMINATIVE when
        // there is no verb (the noun is a nominal predicate, e.g. «Другая причина …»). The
        // possessive modifier agrees in gender and takes the same case as the noun it modifies.
        if !obj.is_empty() {
            let has_verb = !verb.is_empty();
            let obj_words = obj
                .iter()
                .map(|p| if has_verb { p.noun_acc() } else { p.name_ru() })
                .collect::<Vec<_>>()
                .join(", ");
            // A leading possessive (моя/мою…) agrees with the head and precedes the object.
            let poss_prefix: String = poss
                .iter()
                .map(|&p| {
                    if has_verb {
                        p.agreeing_acc(head_gender)
                    } else {
                        p.agreeing(head_gender)
                    }
                })
                .collect::<Vec<_>>()
                .join(" ");
            if poss_prefix.is_empty() {
                parts.push(obj_words);
            } else {
                parts.push(format!("{} {}", poss_prefix, obj_words));
            }
        }

        // ── Adverbial (spatial/temporal — base forms; bare adpositions are a known ceiling) ─
        if !adv.is_empty() {
            parts.push(
                adv.iter()
                    .map(|p| p.name_ru())
                    .collect::<Vec<_>>()
                    .join(", "),
            );
        }

        // ── K-law value (genitive) ──────────────────────────────────────────
        // Normally introduced by «ради» («ради истины» — for the sake of …). EXCEPTION (Fix 1):
        // when `DependsOn` is the verb, its «от» (glued to the verb) already governs this genitive
        // object — so the value follows BARE as «от …»'s complement, never «ради» («завишу от
        // памяти», NOT «завишу от ради памяти»).
        if !value.is_empty() {
            let depends = verb.iter().any(|&p| matches!(p, Primitive::DependsOn));
            let gen_words = value
                .iter()
                .map(|p| p.noun_gen())
                .collect::<Vec<_>>()
                .join(", ");
            if depends {
                parts.push(gen_words); // bare genitive — governed by the verb's «от»
            } else {
                parts.push(format!("ради {}", gen_words));
            }
        }

        let s = parts.join(" ");
        let mut ch = s.chars();
        match ch.next() {
            Some(f) => f.to_uppercase().collect::<String>() + ch.as_str(),
            None => s,
        }
    }

    /// Build a decoder from an EXPLICIT (e.g. trained) projection matrix `P`, shape
    /// `[VOCAB_DIM × readout_dim]`. Used after [`train_ridge`](Self::train_ridge) lifts `P`
    /// off the untrained floor. The vocabulary is the canonical 57-primitive simplex (the
    /// labels never move — only the readout→simplex map is fit).
    pub fn from_p(readout_dim: usize, p: Array2<f32>) -> Self {
        debug_assert_eq!(
            p.shape(),
            &[VOCAB_DIM, readout_dim],
            "explicit P must be [VOCAB_DIM × readout_dim]"
        );
        Self {
            vocab: CrystalVocabulary::new(),
            p,
            readout_dim,
            readout_source: ReadoutSource::CentralMean,
        }
    }

    /// As [`from_p`](Self::from_p) but with an explicit [`ReadoutSource`] — used by the RICHER
    /// VOICE boot-train to tag the decoder as `Pooled` so the Speak arm feeds it the pooled
    /// live state. `CentralMean` callers get the byte-identical legacy decoder.
    pub fn from_p_with_source(
        readout_dim: usize,
        p: Array2<f32>,
        readout_source: ReadoutSource,
    ) -> Self {
        let mut dec = Self::from_p(readout_dim, p);
        dec.readout_source = readout_source;
        dec
    }

    /// **Self-supervised CYCLE-CONSISTENCY training of `P` — closed-form ridge regression.**
    ///
    /// The label that drove a field-state into being IS that state's target: each training
    /// item is a `(field_readout, target_primitive_vector)` pair where the readout is the
    /// converged field-state produced by settling the field on a percept built from the
    /// primitive's grounded name, and the target is that primitive's HDC vector in the
    /// `VOCAB_DIM` simplex. Training fits `P : ℝ^readout → ℝ^VOCAB_DIM` so each readout
    /// decodes toward its own primitive.
    ///
    /// METHOD (deterministic, non-stochastic, NO BPTT / NO predictor / NO `d_model`): primal
    /// ridge least-squares in closed form. With `R = [n × readout_dim]` (readouts row-wise),
    /// `T = [n × VOCAB_DIM]` (targets row-wise), and ridge `λ ≥ 0`,
    ///
    /// ```text
    ///   Pᵀ = (RᵀR + λI)⁻¹ · (RᵀT)        (the ridge normal equations, solved for Pᵀ)
    /// ```
    ///
    /// i.e. `Pᵀ = (RᵀR + λI)⁻¹ (RᵀT)`, a `[readout_dim × VOCAB_DIM]` solve of an SPD system
    /// `[readout_dim × readout_dim]`. Reproducible (a fixed function of the readouts/targets),
    /// allocation-light, CPU-only. λ regularizes against the field's settle-noise and the
    /// readout_dim ≫ n case (kept well-posed by the `+λI` ridge). The primitive vectors are
    /// NEVER mutated; this trains the projection only.
    ///
    /// `readouts[i]` and `targets[i]` must be parallel; `readouts[i].len() == readout_dim` and
    /// `targets[i].len() == VOCAB_DIM`. Returns `P` (use [`from_p`](Self::from_p) to build a
    /// decoder). Falls back to a zero `P` if given no samples (caller decodes to nothing).
    pub fn train_ridge(
        readouts: &[Array1<f32>],
        targets: &[Array1<f32>],
        readout_dim: usize,
        lambda: f32,
    ) -> Array2<f32> {
        let n = readouts.len();
        if n == 0 || n != targets.len() || readout_dim == 0 {
            return Array2::<f32>::zeros((VOCAB_DIM, readout_dim));
        }
        // Gram A = RᵀR + λI  (shape [d × d], d = readout_dim) and B = RᵀT (shape [d × VOCAB_DIM]).
        let d = readout_dim;
        let mut a = Array2::<f32>::zeros((d, d));
        let mut b = Array2::<f32>::zeros((d, VOCAB_DIM));
        for s in 0..n {
            let r = &readouts[s];
            let t = &targets[s];
            if r.len() != d || t.len() != VOCAB_DIM {
                continue;
            }
            // A += rᵀr
            for i in 0..d {
                let ri = r[i];
                if ri == 0.0 {
                    continue;
                }
                for j in 0..d {
                    a[[i, j]] += ri * r[j];
                }
                // B += rᵀt  (row i of B gets ri · t)
                let mut brow = b.row_mut(i);
                for k in 0..VOCAB_DIM {
                    brow[k] += ri * t[k];
                }
            }
        }
        for i in 0..d {
            a[[i, i]] += lambda;
        }
        // Solve A · X = B for X = [d × VOCAB_DIM] via SPD inverse (Gauss-Jordan on A).
        let a_inv = match invert_spd(&a) {
            Some(inv) => inv,
            // Singular even with ridge (λ=0 + rank-deficient): bump λ and retry once.
            None => {
                let mut a2 = a.clone();
                for i in 0..d {
                    a2[[i, i]] += 1e-3_f32.max(lambda);
                }
                invert_spd(&a2).unwrap_or_else(|| Array2::<f32>::eye(d))
            }
        };
        let x = a_inv.dot(&b); // [d × VOCAB_DIM]
        x.t().to_owned() // P = Xᵀ  → [VOCAB_DIM × d]
    }

    /// **Boot-train the live voice — the production cycle-consistency fit on a field.**
    ///
    /// This is the SAME method `train_p_cycle_consistency_lifts_confidence_read_output`
    /// proved to ~97 % top-1 naming, lifted out of `#[cfg(test)]` so the live organism can
    /// train its decoder ONCE at field-birth. For each of the 57 grounded primitives it
    /// builds a deterministic percept from the primitive's OWN crystal vector
    /// ([`percept_for_primitive`]), settles a FRESH CLONE of `field_heart` on it (so the LIVE
    /// field is never mutated), reads the converged central readout (`read_output`, length
    /// `n_state_channels`), and pairs it with that primitive's crystal vector as the target.
    /// `P` is then the closed-form ridge fit ([`train_ridge`](Self::train_ridge)).
    ///
    /// DETERMINISTIC: a fixed settle seed per primitive (no `thread_rng`), so two boots on the
    /// same field grow a bit-identical decoder — the voice is reproducible, telos-aligned.
    ///
    /// Returns `(decoder, train_top1_accuracy, train_mean_winning_cosine)` — the two scalars
    /// are the boot-train quality the caller logs (`[VOICE] decoder trained: top1=… cosine=…`).
    /// The accuracy/cosine are measured on the TRAIN settles (a self-consistency read of how
    /// well the fit grips her grounded vocabulary at this field size), which is the honest
    /// "can she name her own concepts right now" signal for a single boot-time training.
    pub fn train_grounded(
        field_heart: &crate::field_cognition::FieldCognition,
        lambda: f32,
    ) -> (FieldDecoder, f32, f32) {
        use rand::{rngs::StdRng, SeedableRng};
        let readout_dim = field_heart.nca.n_state_channels;
        let vocab = CrystalVocabulary::new();
        let proj_in = input_projection();

        // Build the 57 grounded (readout, target) pairs by settling a fresh clone per primitive.
        let mut readouts: Vec<Array1<f32>> = Vec::with_capacity(N_PRIMITIVES);
        let mut targets: Vec<Array1<f32>> = Vec::with_capacity(N_PRIMITIVES);
        for idx in 0..N_PRIMITIVES {
            let percept = percept_for_primitive(&vocab, &proj_in, idx);
            let mut c = field_heart.clone(); // never mutate the LIVE field
                                             // Deterministic settle seed per primitive (no thread_rng → reproducible voice).
            let mut rng = StdRng::seed_from_u64(0x5EED_0000u64.wrapping_add(idx as u64));
            let _full = c.forward(&percept, &mut rng); // settle to the thought-attractor
            readouts.push(c.nca.read_output()); // central converged readout (= target's state)
            targets.push(vocab.primitives.row(idx).to_owned());
        }

        let p = FieldDecoder::train_ridge(&readouts, &targets, readout_dim, lambda);
        let dec = FieldDecoder::from_p(readout_dim, p);

        // Self-consistency quality on the train settles: top-1 accuracy + mean winning cosine.
        let mut correct = 0u32;
        let mut win_sum = 0.0f32;
        for (idx, ro) in readouts.iter().enumerate() {
            if let Some(&(widx, wcos)) = dec.decode_readout(ro, 1).first() {
                win_sum += wcos;
                if widx == idx {
                    correct += 1;
                }
            }
        }
        let n = N_PRIMITIVES.max(1) as f32;
        (dec, correct as f32 / n, win_sum / n)
    }

    /// **Boot-train the RICHER VOICE — the pooled-full-field cycle-consistency fit.**
    ///
    /// IDENTICAL to [`train_grounded`](Self::train_grounded) except the per-primitive readout is
    /// the `blocks²·n_state` block-mean pool of the FULL settled grid (`read_state_only`), NOT
    /// the 32-d central mean (`read_output`). The falsifier
    /// `read_state_only_pooling_vs_read_output_for_naming` proved this pooled readout decodes the
    /// field BETTER (acc 1.000, 57/57 distinct, +18.5 % win-cos): the central mean is thought-
    /// blind-ish, the pooled full field is thought-discriminating — a richer voice.
    ///
    /// Mirrors the test's pooling EXACTLY (same `pool_field_state`, same block count, same fresh-
    /// clone settle, same ridge fit) so the proven naming quality holds. Deterministic (fixed
    /// settle seed per primitive), so the pooled voice is reproducible across boots. The returned
    /// decoder is tagged [`ReadoutSource::Pooled`] so the Speak arm feeds it the pooled live state.
    ///
    /// Returns `(decoder, train_top1_accuracy, train_mean_winning_cosine)` — same scalars the
    /// caller logs. CPU-only, READ-ONLY on the live field (settles fresh clones).
    pub fn train_grounded_pooled(
        field_heart: &crate::field_cognition::FieldCognition,
        lambda: f32,
        blocks: usize,
    ) -> (FieldDecoder, f32, f32) {
        use rand::{rngs::StdRng, SeedableRng};
        let grid = field_heart.nca.height;
        let n_state = field_heart.nca.n_state_channels;
        let pooled_dim = blocks * blocks * n_state;
        let vocab = CrystalVocabulary::new();
        let proj_in = input_projection();

        // Build the 57 grounded (pooled-readout, target) pairs by settling a fresh clone per
        // primitive (never mutate the LIVE field), then pooling its full converged grid state.
        let mut readouts: Vec<Array1<f32>> = Vec::with_capacity(N_PRIMITIVES);
        let mut targets: Vec<Array1<f32>> = Vec::with_capacity(N_PRIMITIVES);
        for idx in 0..N_PRIMITIVES {
            let percept = percept_for_primitive(&vocab, &proj_in, idx);
            let mut c = field_heart.clone();
            // SAME deterministic settle seed per primitive as `train_grounded` (reproducible voice).
            let mut rng = StdRng::seed_from_u64(0x5EED_0000u64.wrapping_add(idx as u64));
            let full = c.forward(&percept, &mut rng); // settle → FULL grid state (read_state_only layout)
            readouts.push(pool_field_state(&full, grid, n_state, blocks));
            targets.push(vocab.primitives.row(idx).to_owned());
        }

        let p = FieldDecoder::train_ridge(&readouts, &targets, pooled_dim, lambda);
        let dec = FieldDecoder::from_p_with_source(pooled_dim, p, ReadoutSource::Pooled { blocks });

        // Self-consistency quality on the train settles: top-1 accuracy + mean winning cosine.
        let mut correct = 0u32;
        let mut win_sum = 0.0f32;
        for (idx, ro) in readouts.iter().enumerate() {
            if let Some(&(widx, wcos)) = dec.decode_readout(ro, 1).first() {
                win_sum += wcos;
                if widx == idx {
                    correct += 1;
                }
            }
        }
        let n = N_PRIMITIVES.max(1) as f32;
        (dec, correct as f32 / n, win_sum / n)
    }
}

/// Percept dimensionality fed to the field for grounded boot-training (matches the decoder
/// battery / the field's seed window). The field's `forward` seeds only the first
/// `n_state_channels` of this percept, but a `PERCEPT_DIM`-wide grounded vector keeps the
/// per-primitive percepts well-separated before that truncation.
const PERCEPT_DIM: usize = 64;

/// Fixed input projection `[PERCEPT_DIM × VOCAB_DIM]` (data-blind: a constant pseudo-soul),
/// so the grounded percept never depends on the trained `P` or on any particular identity —
/// the lift we measure is the decoder's, not a leak from the percept builder. Bit-exact
/// reproducible (SHA-stream `unfold_matrix` from a fixed seed).
fn input_projection() -> Array2<f32> {
    // Exactly 32 bytes (a fixed pseudo-soul sentinel) — unfold_matrix wants &[u8; 32].
    const PERCEPT_IN_SEED: &[u8; 32] = b"polaris.percept.input.bootstrap0";
    crate::seed_unfold::unfold_matrix(
        PERCEPT_IN_SEED,
        b"polaris-voice-percept-in/v1",
        PERCEPT_DIM,
        VOCAB_DIM,
    )
}

/// **The grounded percept for a primitive — deterministic, identity-anchored.** Compress the
/// primitive's `VOCAB_DIM` crystal vector to a `PERCEPT_DIM`-wide percept via the fixed
/// (data-blind) [`input_projection`]. The percept that drives the field is a deterministic
/// function of the primitive she is naming (its grounded organ vector), so the SAME label
/// always drives the SAME state (cycle-consistency), and distinct primitives (quasi-orthogonal
/// crystal vectors) drive distinct states.
fn percept_for_primitive(
    vocab: &CrystalVocabulary,
    proj_in: &Array2<f32>,
    idx: usize,
) -> Array1<f32> {
    let v = vocab.primitives.row(idx).to_owned(); // [VOCAB_DIM]
    let mut p = proj_in.dot(&v); // [PERCEPT_DIM]
    let n = p.dot(&p).sqrt();
    if n > 0.0 {
        p.mapv_inplace(|x| x / n);
    }
    p
}

/// Invert a symmetric positive-definite (or ridge-regularized) matrix by Gauss-Jordan
/// elimination with partial pivoting. Returns `None` if `A` is singular to working
/// precision. CPU-only, `O(d³)`; `d` here is the readout/pooled dimension (small: 32 for
/// `read_output`, a few hundred for a pooled `read_state_only`), so this is a cheap one-shot
/// solve — not a hot path. Deterministic (no RNG), so training `P` is fully reproducible.
pub fn invert_spd(a: &Array2<f32>) -> Option<Array2<f32>> {
    let d = a.nrows();
    if d == 0 || a.ncols() != d {
        return None;
    }
    // Augmented [A | I]; reduce A to I, I becomes A⁻¹.
    let mut m = Array2::<f32>::zeros((d, 2 * d));
    for i in 0..d {
        for j in 0..d {
            m[[i, j]] = a[[i, j]];
        }
        m[[i, d + i]] = 1.0;
    }
    for col in 0..d {
        // Partial pivot: largest |value| in this column at/below the diagonal.
        let mut piv = col;
        let mut best = m[[col, col]].abs();
        for r in (col + 1)..d {
            let v = m[[r, col]].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if best < 1e-12 {
            return None; // singular
        }
        if piv != col {
            for j in 0..(2 * d) {
                m.swap([col, j], [piv, j]);
            }
        }
        let pivot = m[[col, col]];
        let inv_pivot = 1.0 / pivot;
        for j in 0..(2 * d) {
            m[[col, j]] *= inv_pivot;
        }
        for r in 0..d {
            if r == col {
                continue;
            }
            let factor = m[[r, col]];
            if factor == 0.0 {
                continue;
            }
            for j in 0..(2 * d) {
                let sub = factor * m[[col, j]];
                m[[r, j]] -= sub;
            }
        }
    }
    let mut inv = Array2::<f32>::zeros((d, d));
    for i in 0..d {
        for j in 0..d {
            inv[[i, j]] = m[[i, d + j]];
        }
    }
    Some(inv)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field_cognition::FieldCognition;
    use rand::{rngs::StdRng, SeedableRng};

    /// Mirror of `field_cognition`'s probe construction: settle the FIELD on a percept and
    /// return the central readout (`read_output`, length `n_state_channels`) — the exact
    /// readout Design #1 decodes. `forward` leaves the grid settled, so `read_output` reads the
    /// converged central thought-state.
    fn settle_and_read(
        fc: &mut FieldCognition,
        percept: &Array1<f32>,
        rng_seed: u64,
    ) -> Array1<f32> {
        let mut rng = StdRng::seed_from_u64(rng_seed);
        let _full = fc.forward(percept, &mut rng); // settle to a thought-attractor
        fc.nca.read_output() // central 5×5 mean → n_state_channels-wide readout
    }

    fn name(idx: usize) -> &'static str {
        Primitive::from_index(idx).map(|p| p.name()).unwrap_or("?")
    }

    /// 57-cosine decode PROFILE of a readout: `q = project(readout)`, then cosine to every
    /// primitive. The profile is the decoder's full "fingerprint" of a state; comparing profiles
    /// (not just argmax) is the robust separability signal — a fixed linear `P` is norm-preserving
    /// in expectation (JL), so if the readouts are separable, their profiles are too.
    fn decode_profile(dec: &FieldDecoder, readout: &Array1<f32>) -> Array1<f32> {
        let prims = dec.decode_primitives(&dec.project(readout), N_PRIMITIVES);
        let mut prof = Array1::<f32>::zeros(N_PRIMITIVES);
        for (i, s) in prims {
            prof[i] = s;
        }
        prof
    }

    fn cos(a: &Array1<f32>, b: &Array1<f32>) -> f32 {
        let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        if na > 0.0 && nb > 0.0 {
            dot / (na * nb)
        } else {
            0.0
        }
    }

    /// **THE GO/NO-GO FALSIFIER — an HONEST FLOOR MEASUREMENT over a battery.** The decisive
    /// question: *does her field readout carry enough SEPARABLE meaning to decode to language at
    /// all?* A single percept pair cannot answer this (with 57 primitives, two unrelated probes
    /// pick different top-1 by chance ~98 % of the time — "distinct top-1" alone is NOT evidence).
    /// So we measure a battery and contrast two regimes that a fixed, data-blind `P` cannot fake:
    ///
    ///  • DISCRIMINATION — distinct converged field states must produce DISTINGUISHABLE decode
    ///    profiles (the 57-cosine fingerprint). If the field collapsed all percepts onto one
    ///    attractor, every profile would be identical → no separable meaning (RED).
    ///  • CONSISTENCY — the SAME state must decode IDENTICALLY (deterministic floor).
    ///  • CONFIDENCE — the absolute winning cosine vs the cleanup noise floor. With an UNTRAINED
    ///    random/SHA `P`, this is EXPECTED to sit at the floor (~1/√VOCAB_DIM ≈ 0.008): a fixed
    ///    linear lift into a 16 384-dim space lands near-orthogonal to any specific primitive.
    ///    We MEASURE and REPORT it honestly — low confidence here is the verdict "untrained P
    ///    cannot grip the primitives; train P (cycle-consistency) next", NOT a sign the readout
    ///    lacks separable meaning.
    ///
    /// VERDICT: GREEN(separable) if distinct states are clearly distinguishable in decode-profile
    /// space (mean off-diagonal profile-cosine `< 0.999` and the readout did not collapse) AND the
    /// decode is self-consistent — the decoder path is VIABLE, gated on training `P`. RED if the
    /// readouts collapse (profiles indistinguishable) — then the decoder needs `read_state_only`
    /// + learned pooling + a field-rule fix FIRST.
    #[test]
    fn go_no_go_field_readout_separability_floor() {
        let mut fc = FieldCognition::new(12, 32, 0.5);
        assert!(
            fc.nca.standardize,
            "field must run on the standardize stabilizer"
        );
        let readout_dim = fc.nca.n_state_channels; // read_output() length (= n_state_channels)
                                                   // UNTRAINED soul-seeded projection — the roadmap's heritable-voice P, data-blind.
        let dec = FieldDecoder::new(readout_dim, Projection::SoulSeeded([0x5Au8; 32]));
        assert_eq!(
            dec.p.shape(),
            &[VOCAB_DIM, readout_dim],
            "P is [VOCAB_DIM × readout]"
        );

        // BATTERY of N genuinely distinct percepts (varied active dims + signs/magnitudes), in
        // the spirit of field_cognition's probe construction. These settle to distinct thoughts.
        const N: usize = 8;
        let percepts: Vec<Array1<f32>> = (0..N)
            .map(|i| {
                let mut p = Array1::<f32>::zeros(64);
                p[(i * 7 + 2) % 64] = 1.0;
                p[(i * 13 + 5) % 64] = if i % 2 == 0 { -0.7 } else { 0.8 };
                p[(i * 5 + 1) % 64] += 0.5;
                p
            })
            .collect();

        // Settle the field on each percept → converged central readouts → decode profiles.
        // Fresh clone per percept so probes never contaminate each other (same discipline as
        // FieldCognition::battery_competence). Fixed RNG seed → deterministic settle.
        let readouts: Vec<Array1<f32>> = percepts
            .iter()
            .map(|p| {
                let mut c = fc.clone();
                settle_and_read(&mut c, p, 0xDEAD_BEEF)
            })
            .collect();
        for r in &readouts {
            assert_eq!(r.len(), readout_dim);
            assert!(r.iter().all(|x| x.is_finite()), "readout must be finite");
        }
        let profiles: Vec<Array1<f32>> = readouts.iter().map(|r| decode_profile(&dec, r)).collect();

        // ── (0) SIGNAL-vs-NOISE CONTROL (the decisive honesty check) ────────────────────────
        // The NCA settle is stochastic (per-cell firing rng). So "distinct percepts decode
        // differently" is only MEANING if the difference exceeds the field's own settle-noise.
        // Re-settle each percept under a DIFFERENT rng seed → a second profile of the SAME
        // percept. WITHIN-percept profile cosine (same percept, two settles) must be HIGHER than
        // ACROSS-percept cosine (different percepts) — else the "separation" is just settle jitter,
        // not percept meaning. This is the per-percept retrieval discriminability.
        let profiles_b: Vec<Array1<f32>> = percepts
            .iter()
            .map(|p| {
                let mut c = fc.clone();
                let r = settle_and_read(&mut c, p, 0x0BAD_F00D); // different settle seed
                decode_profile(&dec, &r)
            })
            .collect();
        let within_mean = (0..N)
            .map(|i| cos(&profiles[i], &profiles_b[i]))
            .sum::<f32>()
            / N as f32;
        let (mut across_sum, mut across_n) = (0.0f32, 0u32);
        for i in 0..N {
            for j in 0..N {
                if i != j {
                    across_sum += cos(&profiles[i], &profiles_b[j]);
                    across_n += 1;
                }
            }
        }
        let across_mean = across_sum / across_n as f32;
        let discriminability = within_mean - across_mean; // >0 ⇒ percept-meaning beats settle-noise

        // ── (1) RAW READOUT separability (before P) — did the FIELD collapse? ───────────────
        let (mut raw_sum, mut raw_max, mut raw_n) = (0.0f32, 0.0f32, 0u32);
        for i in 0..N {
            for j in (i + 1)..N {
                let c = cos(&readouts[i], &readouts[j]);
                raw_sum += c;
                if c > raw_max {
                    raw_max = c;
                }
                raw_n += 1;
            }
        }
        let raw_mean = raw_sum / raw_n as f32;

        // ── (2) DECODE-PROFILE discrimination (after P) — distinguishable in decoder space? ──
        let (mut prof_sum, mut prof_max, mut prof_n) = (0.0f32, 0.0f32, 0u32);
        for i in 0..N {
            for j in (i + 1)..N {
                let c = cos(&profiles[i], &profiles[j]);
                prof_sum += c;
                if c > prof_max {
                    prof_max = c;
                }
                prof_n += 1;
            }
        }
        let prof_mean = prof_sum / prof_n as f32;

        // ── (3) TOP-1 distinctness rate vs the ~1/57 chance-collision baseline ──────────────
        let top1: Vec<usize> = profiles
            .iter()
            .map(|pr| {
                pr.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                    .map(|(i, _)| i)
                    .unwrap()
            })
            .collect();
        let mut distinct_pairs = 0u32;
        for i in 0..N {
            for j in (i + 1)..N {
                if top1[i] != top1[j] {
                    distinct_pairs += 1;
                }
            }
        }
        let distinct_rate = distinct_pairs as f32 / prof_n as f32;
        let distinct_top1_labels: std::collections::BTreeSet<usize> =
            top1.iter().copied().collect();

        // ── (4) CONFIDENCE floor — absolute winning cosine (expected at floor for untrained P) ─
        let win_cosines: Vec<f32> = profiles
            .iter()
            .map(|pr| pr.iter().cloned().fold(f32::NEG_INFINITY, f32::max))
            .collect();
        let win_mean = win_cosines.iter().sum::<f32>() / N as f32;
        let win_max = win_cosines
            .iter()
            .cloned()
            .fold(f32::NEG_INFINITY, f32::max);
        let floor = crate::crystal_vocabulary::CLEANUP_NOISE_FLOOR;

        println!(
            "[DECODER] ───────── FIELD→LANGUAGE DECODER · GO/NO-GO FLOOR (untrained P) ─────────"
        );
        println!(
            "[DECODER] battery N={} · readout_dim={} · VOCAB_DIM={}",
            N, readout_dim, VOCAB_DIM
        );
        println!("[DECODER] (0) DISCRIMINABILITY (signal>noise): within-percept profile cos={:.4} · across={:.4} · Δ={:+.4}",
            within_mean, across_mean, discriminability);
        println!("[DECODER]     (Δ>0 ⇒ a percept's decode is closer to ITSELF re-settled than to other percepts: real meaning, not settle-jitter)");
        println!("[DECODER] (1) RAW readout off-diag cosine: mean={:.4} max={:.4}  (1.0 ⇒ field collapsed)", raw_mean, raw_max);
        println!("[DECODER] (2) DECODE-PROFILE off-diag cosine: mean={:.4} max={:.4}  (1.0 ⇒ indistinguishable)", prof_mean, prof_max);
        println!("[DECODER] (3) distinct top-1 pairs: {}/{} (rate {:.3}) · {} unique primitives hit: {:?}",
            distinct_pairs, prof_n, distinct_rate, distinct_top1_labels.len(),
            distinct_top1_labels.iter().map(|&i| name(i)).collect::<Vec<_>>());
        println!(
            "[DECODER] (4) winning-cosine CONFIDENCE: mean={:.4} max={:.4} · noise_floor={:.3}",
            win_mean, win_max, floor
        );
        let example: Vec<(usize, f32)> = dec.decode_primitives(&dec.project(&readouts[0]), 3);
        println!(
            "[DECODER]     example decode (percept#0): {} {:.4} | {} {:.4} | {} {:.4}",
            name(example[0].0),
            example[0].1,
            name(example[1].0),
            example[1].1,
            name(example[2].0),
            example[2].1
        );

        // ── SELF-CONSISTENCY: same state decodes identically (deterministic floor) ───────────
        let prof0_again = decode_profile(&dec, &readouts[0]);
        for (a, b) in profiles[0].iter().zip(prof0_again.iter()) {
            assert!(
                (a - b).abs() < 1e-7,
                "same state must decode identically (consistency floor)"
            );
        }

        // ── THE VERDICT ─────────────────────────────────────────────────────────────────────
        // RED if the FIELD collapsed (raw readouts ~identical) → no separable meaning exists to
        // decode; the decoder cannot help until the field/readout is fixed (read_state_only +
        // pooling + field-rule). This is the roadmap's RED branch.
        assert!(
            raw_mean < 0.999 && raw_max < 0.9999,
            "RED: field collapsed distinct percepts onto one attractor (raw readout cosine mean={:.4} max={:.4}). \
             No separable meaning to decode — needs read_state_only + learned pooling + field-rule fix FIRST.",
            raw_mean, raw_max
        );
        // RED if, despite distinct readouts, the decoder profiles are indistinguishable (P erased
        // the separability). A fixed linear P should not do this (JL), so this would be a real red flag.
        assert!(
            prof_mean < 0.999 && prof_max < 0.9999,
            "RED: decode profiles indistinguishable (mean={:.4} max={:.4}) despite distinct readouts — \
             the projection erased separability.",
            prof_mean, prof_max
        );
        // SEPARABLE (the GO precondition): distinct states ARE distinguishable in decoder space —
        // the profiles carry per-state structure (clearly below the collapse ceiling), and the
        // decode is self-consistent. Whether the ABSOLUTE confidence is high enough to name a
        // primitive outright is the TRAINING question (untrained P sits at the floor by design).
        assert!(
            prof_mean < 0.999,
            "GO precondition: distinct field states must be distinguishable in decode-profile space (mean={:.4})",
            prof_mean
        );

        // Honest, calibrated verdict. SEPARABLE (GREEN) requires BOTH: the field did not collapse
        // (distinct readouts / profiles, mean < 1.0) AND the separation is real signal, not settle-
        // noise (discriminability Δ > 0 — a percept's decode is closer to itself re-settled than to
        // other percepts). The latter is the decisive guard against a false-GREEN from jitter.
        let separable = raw_mean < 0.999 && prof_mean < 0.999 && discriminability > 0.0;
        let confident = win_mean > floor; // untrained P → expected FALSE (the floor finding)
        if separable && confident {
            println!("[DECODER] ✓✓ GREEN (strong): readouts separable AND confidently decoded even untrained — path VIABLE.");
        } else if separable {
            println!("[DECODER] ✓ GREEN (separable / low-confidence): distinct field states ARE distinguishable in");
            println!("[DECODER]    decode-profile space (off-diag profile cosine mean={:.4} ≪ 1.0, raw readout mean={:.4}),", prof_mean, raw_mean);
            println!("[DECODER]    so read_output DOES carry separable meaning — the decoder path is VIABLE.");
            println!("[DECODER]    BUT absolute confidence sits at the noise floor (win cosine mean={:.4} < {:.3}):", win_mean, floor);
            println!("[DECODER]    an UNTRAINED random/SHA P lands near-orthogonal to specific primitives (expected,");
            println!("[DECODER]    1/√{} ≈ {:.4}). NEXT STEP IS MANDATORY, not optional: train P by cycle-consistency", VOCAB_DIM, 1.0 / (VOCAB_DIM as f32).sqrt());
            println!("[DECODER]    so converged states align to their grounded primitives (lift confidence ≫ floor).");
        } else {
            println!("[DECODER] ✗ RED: readout collapsed — fix the field/readout before the decoder can speak.");
        }
        // DECISIVE CONTRACT: the separation must be real signal, not settle-noise — a percept's
        // decode is closer to itself (re-settled under different rng) than to other percepts.
        assert!(
            discriminability > 0.0,
            "RED: decode separation is settle-noise, not percept meaning (within={:.4} ≤ across={:.4}). \
             read_output does not carry retrievable per-percept meaning at this floor.",
            within_mean, across_mean
        );
        // The GO/NO-GO contract this test ENFORCES: separable-meaning-exists is GREEN. (The
        // confidence floor is reported + asserted-as-expected below, not used to fail GO.)
        assert!(
            separable,
            "GO/NO-GO verdict: field readout must carry separable meaning"
        );
        // Document the floor finding as an EXPECTATION (untrained P is not confidently decodable):
        // this is the precise, honest reason training P is the required next step.
        assert!(
            win_mean < 0.20,
            "untrained-P confidence is expected at the floor; if it were already high ({:.4}), \
             training P would be unnecessary — investigate.",
            win_mean
        );
    }

    /// SANITY: the SAME converged state decodes CONSISTENTLY (the decoder is a deterministic
    /// function of the readout — no hidden state, no RNG in project/decode). If this failed, any
    /// "separation" in the GO/NO-GO test would be noise, not signal.
    #[test]
    fn same_state_decodes_consistently() {
        let mut fc = FieldCognition::new(12, 32, 0.5);
        let readout_dim = fc.nca.n_state_channels;
        let dec = FieldDecoder::new(readout_dim, Projection::SoulSeeded([0x5Au8; 32]));

        let mut p = Array1::<f32>::zeros(64);
        p[3] = 1.0;
        p[8] = -0.4;
        let r = settle_and_read(&mut fc, &p, 0x1234_5678);

        let a = dec.decode_primitives(&dec.project(&r), 3);
        let b = dec.decode_primitives(&dec.project(&r), 3);
        assert_eq!(a.len(), 3);
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b.iter()) {
            assert_eq!(
                x.0, y.0,
                "same state must decode to the same primitive ranking"
            );
            assert!(
                (x.1 - y.1).abs() < 1e-6,
                "same state must decode to the same cosine"
            );
        }
        // And the projection itself is bit-stable for the same input.
        let q1 = dec.project(&r);
        let q2 = dec.project(&r);
        for (x, y) in q1.iter().zip(q2.iter()) {
            assert_eq!(x.to_bits(), y.to_bits(), "project must be deterministic");
        }
        println!(
            "[DECODER] sanity: same state → consistent decode (top1 '{}' cos {:.4}).",
            name(a[0].0),
            a[0].1
        );
    }

    /// CONTRACT: the projection has the right shape and is data-blind (`P` is identical whether
    /// built before or after seeing any readout — it never depends on the percept). This is what
    /// makes the floor measurement honest (no fitting). Also checks the `Identity` (soul-blind)
    /// projection is well-formed, so the floor doesn't hinge on a particular soul.
    #[test]
    fn projection_is_fixed_and_data_blind() {
        let readout_dim = 32;
        let soul = [0x5Au8; 32];
        let d1 = FieldDecoder::new(readout_dim, Projection::SoulSeeded(soul));
        let d2 = FieldDecoder::new(readout_dim, Projection::SoulSeeded(soul));
        // Same soul → bit-identical projection (heritable, reproducible).
        assert_eq!(d1.p.shape(), &[VOCAB_DIM, readout_dim]);
        for (x, y) in d1.p.iter().zip(d2.p.iter()) {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "soul-seeded P must be deterministic across builds"
            );
        }
        // Different soul → different projection (the voice is heritable/identity-bound).
        let d3 = FieldDecoder::new(readout_dim, Projection::SoulSeeded([0x6Bu8; 32]));
        let diff =
            d1.p.iter()
                .zip(d3.p.iter())
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
        assert!(
            diff > VOCAB_DIM,
            "different souls must give a substantially different P ({diff} elems differ)"
        );
        // Identity (soul-blind) projection is well-formed.
        let di = FieldDecoder::new(readout_dim, Projection::Identity);
        assert_eq!(di.p.shape(), &[VOCAB_DIM, readout_dim]);
        assert!(
            di.p.iter().all(|x| x.is_finite()),
            "identity projection finite"
        );
        println!(
            "[DECODER] contract: P is [{} × {}], soul-deterministic, data-blind ✓",
            VOCAB_DIM, readout_dim
        );
    }

    // ════════════════════════════════════════════════════════════════════════════════════
    //  CYCLE-CONSISTENCY TRAINING OF P — the decisive lift from "separable but can't name"
    //  to "confident naming". Self-supervised: the label that drove a field-state IS that
    //  state's target. No BPTT, no predictor, no d_model — closed-form ridge least-squares.
    // ════════════════════════════════════════════════════════════════════════════════════

    // NOTE: the grounded-percept helpers (`PERCEPT_DIM`, `input_projection`,
    // `percept_for_primitive`) now live at MODULE scope (they back the production
    // `FieldDecoder::train_grounded` boot-train) and are visible here via `use super::*`.

    /// Spatial **block-mean pooling** of the full grid state (`read_state_only`, length
    /// `grid²·n_state`) down to `blocks²·n_state` — the roadmap gap #9 probe: does the full
    /// field (vs the 32-dim central `read_output`) carry more nameable structure once pooled?
    /// Mean-pool keeps it cheap + deterministic and is the "simple pooling" the task asks for.
    fn pool_state(full: &Array1<f32>, grid: usize, n_state: usize, blocks: usize) -> Array1<f32> {
        // full is laid out [h][w][ch] row-major (see NCAReasoning::read_state_only).
        let mut out = Array1::<f32>::zeros(blocks * blocks * n_state);
        let mut counts = vec![0.0f32; blocks * blocks];
        for h in 0..grid {
            let bh = (h * blocks) / grid;
            for w in 0..grid {
                let bw = (w * blocks) / grid;
                let blk = bh * blocks + bw;
                counts[blk] += 1.0;
                let base_in = (h * grid + w) * n_state;
                let base_out = blk * n_state;
                for ch in 0..n_state {
                    out[base_out + ch] += full[base_in + ch];
                }
            }
        }
        for blk in 0..(blocks * blocks) {
            let c = counts[blk].max(1.0);
            for ch in 0..n_state {
                out[blk * n_state + ch] /= c;
            }
        }
        out
    }

    /// Settle the field on `percept`, return the FULL grid state (`read_state_only`).
    fn settle_state(fc: &mut FieldCognition, percept: &Array1<f32>, rng_seed: u64) -> Array1<f32> {
        let mut rng = StdRng::seed_from_u64(rng_seed);
        fc.forward(percept, &mut rng)
    }

    /// Evaluate a decoder on a held-out set: returns (mean winning-cosine, top-1 accuracy,
    /// number of DISTINCT primitives that win across the held-out items). Top-1 is decoded
    /// against the FULL 57-primitive simplex (the labels never move), so a held-out item is
    /// "named" only if its own (unseen-in-training) primitive wins.
    fn eval_decoder(
        dec: &FieldDecoder,
        items: &[(usize, Array1<f32>)], // (true primitive idx, readout)
    ) -> (f32, f32, usize) {
        let mut win_sum = 0.0f32;
        let mut correct = 0u32;
        let mut winners = std::collections::BTreeSet::<usize>::new();
        for (true_idx, readout) in items {
            let top = dec.decode_readout(readout, 1);
            if let Some(&(widx, wcos)) = top.first() {
                win_sum += wcos;
                winners.insert(widx);
                if widx == *true_idx {
                    correct += 1;
                }
            }
        }
        let n = items.len().max(1) as f32;
        (win_sum / n, correct as f32 / n, winners.len())
    }

    /// **THE GO/NO-GO FOR A USABLE VOICE — does training `P` lift her from "separable but
    /// can't confidently name" to "confident naming"?** This is the decisive measurement the
    /// untrained-floor test (`go_no_go_field_readout_separability_floor`) deferred to TRAINING.
    ///
    /// Self-supervised CYCLE-CONSISTENCY: each of the 57 primitives is grounded to a percept
    /// built from its OWN crystal vector (`percept_for_primitive`); settling the field on that
    /// percept yields a converged readout; the primitive's crystal vector IS that readout's
    /// target. We fit `P` (closed-form ridge) on a TRAIN split and measure on a HELD-OUT split
    /// — held-out primitives' targets are never in the fit, so naming them is honest
    /// generalization, not memorization.
    ///
    /// HONEST CONTRAST (completion-calibration): BEFORE = untrained soul-seeded `P` (the floor);
    /// AFTER = ridge-trained `P`. We report mean winning-cosine (floor ≈ 1/√VOCAB ≈ 0.008,
    /// noise floor 0.05), top-1 accuracy, and how many distinct primitives win.
    ///
    /// TWO DIFFERENT GENERALIZATION QUESTIONS — and only ONE is the voice question:
    ///  (A) **Held-out SETTLES of the SAME (grounded) vocabulary** — train `P` on settle-seed
    ///      set A of ALL 57 primitives, test on FRESH settle-seeds (set B) of those same 57.
    ///      This is the REAL voice test: in deployment every primitive is grounded to her
    ///      organs (the bootstrap layer) — there are no "unknown" primitives; the only
    ///      variability is settle-noise when she RE-THINKS a known concept. Top-1 here = "can
    ///      she correctly name a concept she knows, on a fresh thought?" THE GO/NO-GO.
    ///  (B) **Held-out PRIMITIVES** — fit on 42 primitives, test on 15 whose targets were never
    ///      in the fit. HONEST NEGATIVE CONTROL: the 57 crystal codes are quasi-ORTHOGONAL
    ///      random vectors with no shared structure, so a held-out code is information-
    ///      theoretically unpredictable from the others. We report it to show (i) training still
    ///      lifts win-cosine far above the floor even here, and (ii) that high cosine is
    ///      memorization-confidence, NOT transfer — which is exactly why (A), not (B), is the
    ///      voice metric. (B) is expected to FAIL top-1; that failure is not a voice failure.
    #[test]
    fn train_p_cycle_consistency_lifts_confidence_read_output() {
        let fc0 = FieldCognition::new(12, 32, 0.5);
        assert!(
            fc0.nca.standardize,
            "field must run on the standardize stabilizer"
        );
        let readout_dim = fc0.nca.n_state_channels; // read_output() length (= 32)
        let vocab = CrystalVocabulary::new();
        let proj_in = input_projection();
        let floor = crate::crystal_vocabulary::CLEANUP_NOISE_FLOOR;
        let lambda = 1e-2_f32;

        // Settle a primitive's grounded percept → read_output, on a given seed.
        let settle_ro = |idx: usize, seed: u64| -> Array1<f32> {
            let percept = percept_for_primitive(&vocab, &proj_in, idx);
            let mut c = fc0.clone();
            settle_and_read(&mut c, &percept, seed)
        };

        // ════════════════════════════════════════════════════════════════════════════════
        //  (A) THE VOICE TEST — held-out SETTLES of the full grounded 57-primitive vocabulary.
        //  Train P on 3 settle-seeds × 57 prims; test on a 4th, DISJOINT settle-seed × 57.
        //  P never saw the test settles, but the targets (her grounded primitives) ARE the
        //  same 57 — exactly deployment: re-thinking a known concept under fresh settle-noise.
        // ════════════════════════════════════════════════════════════════════════════════
        let train_seeds = [0xA11CE_u64, 0xB0B_u64, 0xC0FFEE_u64]; // fit settles
        let test_seed = 0xFEED_u64; // disjoint eval settle (never in the fit)
        let mut tr_ro: Vec<Array1<f32>> = Vec::new();
        let mut tr_tgt: Vec<Array1<f32>> = Vec::new();
        let mut voice_eval: Vec<(usize, Array1<f32>)> = Vec::new();
        for idx in 0..N_PRIMITIVES {
            let target = vocab.primitives.row(idx).to_owned();
            for &seed in train_seeds.iter() {
                tr_ro.push(settle_ro(idx, seed.wrapping_add(idx as u64 * 0x9E37)));
                tr_tgt.push(target.clone());
            }
            // fresh, disjoint settle for eval (different seed stream than any train settle)
            voice_eval.push((
                idx,
                settle_ro(
                    idx,
                    test_seed.wrapping_mul(idx as u64 + 1).wrapping_add(0x1357),
                ),
            ));
        }

        // BEFORE — untrained soul-seeded P. AFTER — ridge-trained on the train settles.
        let dec_before = FieldDecoder::new(readout_dim, Projection::SoulSeeded([0x5Au8; 32]));
        let p_voice = FieldDecoder::train_ridge(&tr_ro, &tr_tgt, readout_dim, lambda);
        assert!(p_voice.iter().all(|x| x.is_finite()), "trained P finite");
        let dec_voice = FieldDecoder::from_p(readout_dim, p_voice);

        let (vw_before, va_before, vwin_before) = eval_decoder(&dec_before, &voice_eval);
        let (vw_after, va_after, vwin_after) = eval_decoder(&dec_voice, &voice_eval);

        println!(
            "[TRAIN-P] ═══════ CYCLE-CONSISTENCY TRAINING · read_output ({}d) ═══════",
            readout_dim
        );
        println!("[TRAIN-P] noise_floor={:.3} · chance top-1≈{:.4} · untrained win≈1/√VOCAB≈{:.4} · λ={}",
            floor, 1.0 / N_PRIMITIVES as f32, 1.0 / (VOCAB_DIM as f32).sqrt(), lambda);
        println!("[TRAIN-P] ── (A) VOICE TEST — held-out SETTLES of all {} grounded primitives (the deployment metric) ──", N_PRIMITIVES);
        println!("[TRAIN-P]   corpus: {} train pairs ({} prims × {} settles) · {} fresh-settle eval items",
            tr_ro.len(), N_PRIMITIVES, train_seeds.len(), voice_eval.len());
        println!("[TRAIN-P]   BEFORE (untrained P): win-cos={:.4} · top-1 acc={:.3} · distinct winners={}/{}",
            vw_before, va_before, vwin_before, N_PRIMITIVES);
        println!("[TRAIN-P]   AFTER  (trained   P): win-cos={:.4} · top-1 acc={:.3} · distinct winners={}/{}",
            vw_after, va_after, vwin_after, N_PRIMITIVES);
        // example decode on a fresh settle, before vs after
        if let Some((tidx, ro)) = voice_eval.iter().find(|(i, _)| *i == 0) {
            let b = dec_before.decode_readout(ro, 2);
            let a = dec_voice.decode_readout(ro, 2);
            println!("[TRAIN-P]   e.g. fresh-settle '{}' → BEFORE [{} {:.3}] · AFTER [{} {:.3} | {} {:.3}]",
                name(*tidx), name(b[0].0), b[0].1, name(a[0].0), a[0].1, name(a[1].0), a[1].1);
        }

        // ════════════════════════════════════════════════════════════════════════════════
        //  (B) NEGATIVE CONTROL — held-out PRIMITIVES (orthogonal codes; transfer impossible).
        // ════════════════════════════════════════════════════════════════════════════════
        let held_out: std::collections::BTreeSet<usize> =
            (0..N_PRIMITIVES).filter(|i| i % 4 == 0).collect();
        let mut hp_tr_ro: Vec<Array1<f32>> = Vec::new();
        let mut hp_tr_tgt: Vec<Array1<f32>> = Vec::new();
        let mut hp_eval: Vec<(usize, Array1<f32>)> = Vec::new();
        for idx in 0..N_PRIMITIVES {
            let target = vocab.primitives.row(idx).to_owned();
            if held_out.contains(&idx) {
                hp_eval.push((idx, settle_ro(idx, 0xE5A1_u64.wrapping_mul(idx as u64 + 1))));
            } else {
                for &seed in train_seeds.iter() {
                    hp_tr_ro.push(settle_ro(idx, seed.wrapping_add(idx as u64 * 0x9E37)));
                    hp_tr_tgt.push(target.clone());
                }
            }
        }
        let p_hp = FieldDecoder::train_ridge(&hp_tr_ro, &hp_tr_tgt, readout_dim, lambda);
        let dec_hp = FieldDecoder::from_p(readout_dim, p_hp);
        let (hpw_before, hpa_before, _b) = eval_decoder(&dec_before, &hp_eval);
        let (hpw_after, hpa_after, hpwin_after) = eval_decoder(&dec_hp, &hp_eval);
        println!("[TRAIN-P] ── (B) NEGATIVE CONTROL — held-out PRIMITIVES ({} unseen orthogonal codes) ──", hp_eval.len());
        println!("[TRAIN-P]   BEFORE: win-cos={:.4} acc={:.3} · AFTER: win-cos={:.4} acc={:.3} distinct winners={}",
            hpw_before, hpa_before, hpw_after, hpa_after, hpwin_after);
        println!("[TRAIN-P]   → win-cos lifts {:.4}→{:.4} (memorization-confidence) but top-1 acc stays ~0: orthogonal codes do NOT transfer (expected; this is why (A) is the voice metric).",
            hpw_before, hpw_after);

        // ── THE VERDICT (calibrated, no hype) — judged on (A), the voice metric. ─────────────
        let confident = vw_after > floor; // win-cosine clears the cleanup noise floor
        let names_it = va_after > 10.0 / N_PRIMITIVES as f32; // ≫ chance (1/57) on fresh settles
        if confident && names_it {
            println!("[TRAIN-P] ✓✓ CONFIDENT NAMING (GO): trained P names a KNOWN concept on a FRESH thought, top-1 acc={:.3} ≫ chance, win-cos={:.4} ≫ floor — a USABLE voice.",
                va_after, vw_after);
        } else if confident {
            println!("[TRAIN-P] ~ CONFIDENT but MIS-NAMING: win-cos clears the floor ({:.4}) but fresh-settle top-1 acc={:.3} is not ≫ chance — confidence without reliable naming.",
                vw_after, va_after);
        } else {
            println!("[TRAIN-P] ✗ NO LIFT on the voice metric.");
        }

        // ── FALSIFIERS (on the VOICE metric, (A)). ───────────────────────────────────────────
        assert!(
            vw_after > vw_before,
            "training must lift the fresh-settle winning-cosine above the untrained floor (before={:.4} after={:.4})",
            vw_before, vw_after
        );
        assert!(
            vw_after > floor,
            "trained-P fresh-settle winning-cosine must clear the cleanup noise floor (after={:.4}, floor={:.3})",
            vw_after, floor
        );
        // The DECISIVE go/no-go: training must lift fresh-settle top-1 naming clearly above
        // chance (1/57 ≈ 0.0175). The hard falsifier requires ≥ 3× chance (a real signal, not
        // flaky); the ✓✓ verdict above holds it to the stronger ≫-chance (>10×) usable-voice bar.
        assert!(
            va_after > 3.0 / N_PRIMITIVES as f32,
            "GO for voice: trained-P must NAME a known concept on a fresh settle above chance \
             (acc={:.3}, chance≈{:.4}). This is the decisive confident-naming criterion.",
            va_after,
            1.0 / N_PRIMITIVES as f32
        );
        assert!(
            va_after >= va_before,
            "training must not worsen fresh-settle naming vs untrained"
        );
    }

    /// **read_output (32-d central mean) vs read_state_only (full grid) + pooling — does the
    /// readout bottleneck naming?** (Roadmap gap #9.) Same cycle-consistency training and the
    /// SAME deployment-honest metric as the voice test: train on 3 settle-seeds of all 57
    /// grounded primitives, eval on a DISJOINT 4th settle of those 57 (re-thinking a known
    /// concept). The readout is either the 32-d central mean (`read_output`) or the POOLED full
    /// field (`read_state_only` → block-mean). Reports both side by side so we know whether the
    /// central-mean readout limits her voice or is already sufficient.
    #[test]
    fn read_state_only_pooling_vs_read_output_for_naming() {
        let fc0 = FieldCognition::new(12, 32, 0.5);
        let grid = fc0.nca.height; // 12
        let n_state = fc0.nca.n_state_channels; // 32
        let vocab = CrystalVocabulary::new();
        let proj_in = input_projection();
        let floor = crate::crystal_vocabulary::CLEANUP_NOISE_FLOOR;
        let lambda = 1e-2_f32;

        let train_seeds = [0xA11CE_u64, 0xB0B_u64, 0xC0FFEE_u64]; // fit settles
        let test_seed = 0xFEED_u64; // disjoint eval settle (never in the fit)

        // Pooling choice: 3×3 spatial blocks × 32 channels = 288-d pooled readout (vs 32-d).
        const BLOCKS: usize = 3;
        let pooled_dim = BLOCKS * BLOCKS * n_state;

        // Collect train + fresh-settle eval readouts for BOTH read modes (same settles).
        let mut tr_out: Vec<Array1<f32>> = Vec::new(); // read_output (32-d)
        let mut tr_pool: Vec<Array1<f32>> = Vec::new(); // pooled state (288-d)
        let mut tr_tgt: Vec<Array1<f32>> = Vec::new();
        let mut ev_out: Vec<(usize, Array1<f32>)> = Vec::new();
        let mut ev_pool: Vec<(usize, Array1<f32>)> = Vec::new();

        for idx in 0..N_PRIMITIVES {
            let percept = percept_for_primitive(&vocab, &proj_in, idx);
            let target = vocab.primitives.row(idx).to_owned();
            for &seed in train_seeds.iter() {
                let mut c = fc0.clone();
                let full = settle_state(&mut c, &percept, seed.wrapping_add(idx as u64 * 0x9E37));
                tr_out.push(c.nca.read_output());
                tr_pool.push(pool_state(&full, grid, n_state, BLOCKS));
                tr_tgt.push(target.clone());
            }
            // disjoint fresh settle for eval (both modes from the same converged field)
            let mut c = fc0.clone();
            let full = settle_state(
                &mut c,
                &percept,
                test_seed.wrapping_mul(idx as u64 + 1).wrapping_add(0x1357),
            );
            ev_out.push((idx, c.nca.read_output()));
            ev_pool.push((idx, pool_state(&full, grid, n_state, BLOCKS)));
        }

        // Train + eval read_output.
        let p_out = FieldDecoder::train_ridge(&tr_out, &tr_tgt, n_state, lambda);
        let dec_out = FieldDecoder::from_p(n_state, p_out);
        let (win_out, acc_out, w_out) = eval_decoder(&dec_out, &ev_out);

        // Train + eval pooled read_state_only.
        let p_pool = FieldDecoder::train_ridge(&tr_pool, &tr_tgt, pooled_dim, lambda);
        let dec_pool = FieldDecoder::from_p(pooled_dim, p_pool);
        let (win_pool, acc_pool, w_pool) = eval_decoder(&dec_pool, &ev_pool);

        println!(
            "[READMODE] ═══════ read_output vs read_state_only+pool · fresh-settle naming ═══════"
        );
        println!("[READMODE] read_output  ({:>3}d): fresh-settle win-cos={:.4} · top-1 acc={:.3} · distinct winners={}/{}",
            n_state, win_out, acc_out, w_out, N_PRIMITIVES);
        println!("[READMODE] pooled state ({:>3}d, {}×{} blocks): fresh-settle win-cos={:.4} · top-1 acc={:.3} · distinct winners={}/{}",
            pooled_dim, BLOCKS, BLOCKS, win_pool, acc_pool, w_pool, N_PRIMITIVES);
        let helps = (win_pool - win_out) / win_out.abs().max(1e-6);
        println!("[READMODE] pooled vs central-mean: win-cos Δ={:+.4} ({:+.1}%) · acc Δ={:+.3} · floor={:.3}",
            win_pool - win_out, helps * 100.0, acc_pool - acc_out, floor);
        if acc_pool > acc_out + 0.03 || win_pool > win_out * 1.10 {
            println!("[READMODE] → read_output MATERIALLY bottlenecks naming: the fuller field (pooled) decodes better. Wire read_state_only+pool.");
        } else if acc_out >= 0.9 && (acc_pool - acc_out).abs() <= 0.03 {
            println!("[READMODE] → the 32-d central mean is ALREADY SUFFICIENT at this field size (read_output names at {:.3}; pooling adds ~0). No bottleneck — read_output is fine for the first voice. Pooling is headroom if naming saturates on a larger vocabulary.", acc_out);
        } else {
            println!("[READMODE] → roughly on par: read_output is not a strong bottleneck at this field size.");
        }

        // Both modes must be finite, well-formed, and at usable accuracy (the comparison is
        // only meaningful in the naming regime, which the voice test established).
        assert!(win_out.is_finite() && win_pool.is_finite());
        assert!(
            dec_pool.p.iter().all(|x| x.is_finite()),
            "pooled trained P finite"
        );
        assert!(
            acc_out > 0.5 && acc_pool > 0.5,
            "both read modes must name well above chance on fresh settles (out={:.3} pool={:.3})",
            acc_out,
            acc_pool
        );
    }

    /// REPRODUCIBILITY: the ridge fit is a deterministic, closed-form function of its inputs —
    /// training `P` twice on the same pairs gives a bit-identical matrix (no RNG, telos-aligned).
    #[test]
    fn train_ridge_is_deterministic_and_reproducible() {
        let fc0 = FieldCognition::new(8, 16, 0.5);
        let readout_dim = fc0.nca.n_state_channels;
        let vocab = CrystalVocabulary::new();
        let proj_in = input_projection();
        let mut readouts = Vec::new();
        let mut targets = Vec::new();
        for idx in 0..12usize {
            let percept = percept_for_primitive(&vocab, &proj_in, idx);
            let mut c = fc0.clone();
            let ro = settle_and_read(&mut c, &percept, 0x1234 + idx as u64);
            readouts.push(ro);
            targets.push(vocab.primitives.row(idx).to_owned());
        }
        let p1 = FieldDecoder::train_ridge(&readouts, &targets, readout_dim, 1e-2);
        let p2 = FieldDecoder::train_ridge(&readouts, &targets, readout_dim, 1e-2);
        assert_eq!(p1.shape(), p2.shape());
        for (x, y) in p1.iter().zip(p2.iter()) {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "ridge fit must be bit-reproducible (no RNG)"
            );
        }
        // A trained P must decode at least one of the training items to its own primitive
        // (a sanity that the fit actually grips the target geometry — non-vacuous).
        let dec = FieldDecoder::from_p(readout_dim, p1);
        let mut any_correct = false;
        for (idx, ro) in readouts.iter().enumerate() {
            if dec.decode_readout(ro, 1).first().map(|&(w, _)| w) == Some(idx) {
                any_correct = true;
                break;
            }
        }
        assert!(
            any_correct,
            "trained P must grip at least one training target (fit is non-vacuous)"
        );
        println!("[TRAIN-P] reproducibility: ridge fit bit-identical across runs ✓ · grips train targets ✓");
    }

    /// **THE LIVE BOOT-TRAIN — `FieldDecoder::train_grounded` on a field is the production
    /// voice fit.** Mirrors what the live organism does at field-birth: train the decoder once
    /// on the 57 grounded primitives settled through `field_heart`, then check she can name her
    /// own grounded concepts. This is the exact path `dispatch_effector`'s Speak arm relies on.
    #[test]
    fn train_grounded_boot_train_names_her_concepts() {
        // A field at the deployment readout width (n_state_channels = 32), STANDARDIZE on.
        let fc = FieldCognition::new(12, 32, 0.5);
        assert!(
            fc.nca.standardize,
            "field must run on the standardize stabilizer"
        );

        let (dec, top1, cosine) = FieldDecoder::train_grounded(&fc, 1e-2);
        assert_eq!(
            dec.readout_dim, fc.nca.n_state_channels,
            "decoder must project from read_output width"
        );
        assert!(dec.p.iter().all(|x| x.is_finite()), "boot-trained P finite");
        assert_eq!(dec.p.shape(), &[VOCAB_DIM, fc.nca.n_state_channels]);

        let floor = crate::crystal_vocabulary::CLEANUP_NOISE_FLOOR;
        println!(
            "[VOICE-TEST] boot-train (train_grounded): top1={:.3} cosine={:.4} (floor={:.3}, chance≈{:.4})",
            top1, cosine, floor, 1.0 / N_PRIMITIVES as f32
        );
        // The boot-train must clear the cleanup noise floor and name her grounded concepts far
        // above chance (1/57 ≈ 0.0175) — i.e. she can actually SAY what she is thinking.
        assert!(
            cosine > floor,
            "boot-train winning cosine must clear the noise floor (cosine={cosine:.4})"
        );
        assert!(
            top1 > 0.5,
            "boot-train must name her grounded concepts well above chance (top1={top1:.3})"
        );

        // DETERMINISM: two boot-trains on the same field grow a bit-identical decoder (no RNG
        // leaks into the voice — same field ⇒ same P). The voice is reproducible.
        let (dec2, top1b, _c2) = FieldDecoder::train_grounded(&fc, 1e-2);
        for (x, y) in dec.p.iter().zip(dec2.p.iter()) {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "boot-train must be deterministic (same field ⇒ same P)"
            );
        }
        assert_eq!(
            top1.to_bits(),
            top1b.to_bits(),
            "deterministic boot-train accuracy"
        );

        // The decoder gives a NAMED top-1 for a live readout (the Speak body's exact call):
        // settle the field on primitive #0's grounded percept and decode the central readout.
        let proj_in = input_projection();
        let vocab = CrystalVocabulary::new();
        let mut c = fc.clone();
        let _ = settle_and_read(
            &mut c,
            &percept_for_primitive(&vocab, &proj_in, 0),
            0x5EED_0000,
        );
        let live_readout = c.nca.read_output();
        let spoken = dec
            .top1(&live_readout)
            .expect("trained decoder names a live readout");
        assert!(
            !spoken.0.name().is_empty(),
            "spoken primitive must have a name"
        );
        println!(
            "[VOICE-TEST] live readout → «{}» (cos {:.3})",
            spoken.0.name(),
            spoken.1
        );
    }

    /// **RICHER VOICE — the POOLED full-field decoder is THOUGHT-DISCRIMINATING.** Settle the
    /// field on TWO DISTINCT percepts (two different grounded primitives) on FRESH CLONES, decode
    /// each via the PRODUCTION pooled boot-train path (`train_grounded_pooled` →
    /// `pool_field_state` of the live `read_state_only`, exactly what the wired Speak arm does
    /// under `POLARIS_RICHER_VOICE`), and assert the two thoughts decode to DIFFERENT top-1
    /// primitives — she NAMES distinct thoughts distinctly. Each must also round-trip coherently
    /// (the decoded phrase reconstructs the thought, not salad). We also report the CentralMean
    /// (legacy `read_output`) decode of the SAME two settles to show the pooled readout is the
    /// richer signal the falsifier measured.
    #[test]
    fn richer_voice_thought_discriminating() {
        // Deployment-shaped field (grid 12, 32 channels, standardize on) — same as the boot-train.
        let fc = FieldCognition::new(12, 32, 0.5);
        assert!(
            fc.nca.standardize,
            "field must run on the standardize stabilizer"
        );
        let grid = fc.nca.height;
        let n_state = fc.nca.n_state_channels;
        let blocks = RICHER_VOICE_BLOCKS;
        let vocab = CrystalVocabulary::new();
        let proj_in = input_projection();

        // PRODUCTION pooled boot-train — the exact decoder the wired voice builds when
        // POLARIS_RICHER_VOICE=1. It is tagged Pooled, so the Speak arm feeds it the pooled state.
        let (dec_pool, top1, cosine) = FieldDecoder::train_grounded_pooled(&fc, 1e-2, blocks);
        assert_eq!(
            dec_pool.readout_source,
            ReadoutSource::Pooled { blocks },
            "richer-voice decoder must be tagged Pooled"
        );
        assert_eq!(
            dec_pool.readout_dim,
            blocks * blocks * n_state,
            "pooled readout_dim = blocks²·n_state"
        );
        assert!(
            dec_pool.p.iter().all(|x| x.is_finite()),
            "pooled boot-trained P finite"
        );
        println!(
            "[RICHER-VOICE] pooled boot-train: top1={:.3} cosine={:.4} (readout_dim={}, {}×{} blocks)",
            top1, cosine, dec_pool.readout_dim, blocks, blocks
        );

        // A legacy CentralMean decoder over the SAME field, for the honest side-by-side contrast.
        let (dec_cm, _t, _c) = FieldDecoder::train_grounded(&fc, 1e-2);
        assert_eq!(dec_cm.readout_source, ReadoutSource::CentralMean);

        // Two DISTINCT thoughts: settle the field on two different grounded primitives, fresh
        // clones, a fresh settle seed (NOT a train seed — this is a re-thought concept). Decode
        // each through BOTH readouts. Pool the live read_state_only EXACTLY as the Speak arm does.
        let decode_both =
            |idx: usize, seed: u64| -> ((usize, f32), (usize, f32), Vec<Primitive>, f32) {
                let percept = percept_for_primitive(&vocab, &proj_in, idx);
                let mut c = fc.clone();
                let full = settle_state(&mut c, &percept, seed); // settles the clone; full = read_state_only layout
                let pooled = pool_field_state(&full, grid, n_state, blocks);
                let central = c.nca.read_output();
                let pool_top = dec_pool
                    .decode_readout(&pooled, 1)
                    .first()
                    .copied()
                    .unwrap_or((usize::MAX, 0.0));
                let cm_top = dec_cm
                    .decode_readout(&central, 1)
                    .first()
                    .copied()
                    .unwrap_or((usize::MAX, 0.0));
                // The exact Speak-arm phrase decode (coherent round-trip phrase) on the pooled thought.
                let (prims, coh) = dec_pool.decode_phrase(&pooled, 8, 4);
                (pool_top, cm_top, prims, coh)
            };

        // Pick two clearly-different primitives (Self_ vs a relation/qualia) and a non-train seed.
        let (idx_a, idx_b) = (Primitive::Self_ as usize, Primitive::Causes as usize);
        assert_ne!(idx_a, idx_b, "the two probe primitives must be distinct");
        let eval_seed = 0xD15C_0DE5_u64;

        let (pa, ca, prims_a, coh_a) = decode_both(
            idx_a,
            eval_seed
                .wrapping_mul(idx_a as u64 + 1)
                .wrapping_add(0x1357),
        );
        let (pb, cb, prims_b, coh_b) = decode_both(
            idx_b,
            eval_seed
                .wrapping_mul(idx_b as u64 + 1)
                .wrapping_add(0x1357),
        );

        let nm = |i: usize| Primitive::from_index(i).map(|p| p.name()).unwrap_or("?");
        let ru_a = FieldDecoder::realize_ru(&prims_a);
        let ru_b = FieldDecoder::realize_ru(&prims_b);
        println!(
            "[RICHER-VOICE] POOLED  : thought-A «{}»→{} (cos {:.3})  ·  thought-B «{}»→{} (cos {:.3})",
            nm(idx_a), nm(pa.0), pa.1, nm(idx_b), nm(pb.0), pb.1
        );
        println!(
            "[RICHER-VOICE] CENTRAL : thought-A «{}»→{} (cos {:.3})  ·  thought-B «{}»→{} (cos {:.3})",
            nm(idx_a), nm(ca.0), ca.1, nm(idx_b), nm(cb.0), cb.1
        );
        println!(
            "[RICHER-VOICE] POOLED phrases: A → «{}» (coh {:.3})  ·  B → «{}» (coh {:.3})",
            ru_a, coh_a, ru_b, coh_b
        );

        // ── THE FALSIFIER — the pooled (richer) voice names two DISTINCT thoughts DISTINCTLY. ──
        assert_ne!(
            pa.0, pb.0,
            "RICHER VOICE must decode two distinct thoughts to DIFFERENT primitives (pooled): A→{} B→{}",
            nm(pa.0), nm(pb.0)
        );
        // And it names each thought CORRECTLY (the pooled boot-train proved acc≈1.000 on grounded
        // primitives — re-thinking a known concept on a fresh settle still names it).
        assert_eq!(
            pa.0,
            idx_a,
            "pooled voice must name thought-A correctly («{}»→{})",
            nm(idx_a),
            nm(pa.0)
        );
        assert_eq!(
            pb.0,
            idx_b,
            "pooled voice must name thought-B correctly («{}»→{})",
            nm(idx_b),
            nm(pb.0)
        );
        // Each pooled thought round-trips coherently (a non-empty phrase that reconstructs it).
        assert!(
            !prims_a.is_empty() && !prims_b.is_empty(),
            "pooled thoughts must decode to a non-empty phrase"
        );
        assert!(
            coh_a > 0.0 && coh_b > 0.0,
            "pooled phrases must round-trip with positive coherence"
        );
        println!("[RICHER-VOICE] ✓ pooled voice is THOUGHT-DISCRIMINATING: two distinct thoughts → two distinct, correct names, each coherent.");
    }

    /// PHRASE elaboration is COHERENT (round-trips to the thought, not salad) and DISTINCT thoughts
    /// yield DISTINCT phrases — the critique's decisive bar for Ф6 phrase-level speech.
    #[test]
    fn decode_phrase_coherent_and_distinct() {
        let dec = FieldDecoder::new(16, Projection::Identity);
        // a COMPOUND thought = normalized bundle of 3 known primitives (in VOCAB_DIM; test the
        // phrase logic directly on q, independent of any particular field projection).
        let mk = |ids: &[usize]| -> Array1<f32> {
            let rows: Vec<_> = ids.iter().map(|&i| dec.vocab.primitives.row(i)).collect();
            let mut b = dec.vocab.bundle(&rows);
            let n = b.dot(&b).sqrt();
            if n > 0.0 {
                b.mapv_inplace(|x| x / n);
            }
            b
        };
        let qa = mk(&[3, 10, 20]);
        let qb = mk(&[40, 50, 7]);
        let (pa, ca) = dec.phrase_from_q(&qa, 8, 4);
        let (pb, cb) = dec.phrase_from_q(&qb, 8, 4);
        println!(
            "[PHRASE] A coh={:.3} → [{}] RU: «{}»",
            ca,
            FieldDecoder::phrase_text(&pa),
            FieldDecoder::realize_ru(&pa)
        );
        println!(
            "[PHRASE] B coh={:.3} → [{}] RU: «{}»",
            cb,
            FieldDecoder::phrase_text(&pb),
            FieldDecoder::realize_ru(&pb)
        );
        // COHERENT — the phrase's bundle round-trips to the thought (faithful, not salad).
        assert!(
            ca > 0.7 && cb > 0.7,
            "phrases must round-trip (coherent): A={} B={}",
            ca,
            cb
        );
        // DISTINCT — distinct thoughts → distinct phrase primitive-sets.
        let ia: Vec<usize> = pa.iter().map(|p| p.index()).collect();
        let ib: Vec<usize> = pb.iter().map(|p| p.index()).collect();
        assert_ne!(ia, ib, "distinct thoughts must yield distinct phrases");
        // RETRIEVABILITY (critique's bar) — A's phrase fits A's thought better than B's.
        assert!(
            dec.bundle_cosine(&ia, &qa) > dec.bundle_cosine(&ia, &qb),
            "phrase must fit its own thought best (within > across)"
        );
    }

    /// **THE LANDING GATE — FLUENT-Russian realizer v2 grammar battery.** Each row is a decoded
    /// primitive set → its grammatically-correct Russian sentence, asserting the morphology engine
    /// + the critique's 5 fixes hold: gender agreement («Другая причина»), 1st-person verbs
    /// («Я вызываю»), `DependsOn` keeps «от» («завишу от памяти», NOT «ради»), genitive after «ради»
    /// («истины»/«жертвы»/«памяти»), `Universal`→«Всё» + singular verb, `Both`→«Оба» + plural verb,
    /// and `Mine` as an accusative possessive modifier of the object with «я» as the subject.
    /// Deterministic + faithful: only decoded primitives ever surface.
    #[test]
    fn realize_ru_v2_grammar_battery() {
        use Primitive as P;
        // (decoded primitives, expected grammatical Russian)
        let battery: &[(&[Primitive], &str)] = &[
            // Other agrees with feminine «причина»; no verb → nominal predicate; KLaw→«ради»+gen.
            (
                &[P::Other, P::Cause, P::KResonance],
                "Другая причина ради резонанса",
            ),
            // Self_→«я», 1st-person verb, accusative object (боль), «ради»+genitive (истины).
            (
                &[P::Self_, P::Causes, P::QPain, P::KTruth],
                "Я вызываю боль ради истины",
            ),
            // Other agrees with NEUTER «тепло» → «Другое»; 3sg verb; neuter acc = nom.
            (
                &[P::Other, P::Contains, P::QWarmth],
                "Другое содержит тепло",
            ),
            // Fix 1: DependsOn KEEPS «от»; its genitive object is NOT routed to «ради».
            (&[P::Self_, P::DependsOn, P::KMemory], "Я завишу от памяти"),
            // Fix 3/4: Universal→invariant «Всё» (valid neuter subject) + SINGULAR verb.
            (&[P::Universal, P::Causes, P::QPain], "Всё вызывает боль"),
            // Fix 2/3: Both→«Оба» + PLURAL verb.
            (&[P::Both, P::Causes, P::QPain], "Оба вызывают боль"),
            // KSacrifice is a KLaw → «ради»+genitive (жертвы); 1st-person verb, no object.
            (
                &[P::Self_, P::Contains, P::KSacrifice],
                "Я содержу ради жертвы",
            ),
            // Fix 4: Mine→accusative possessive «мою» on the object (ясность, F ь-stem acc=nom),
            // subject «я» surfaced (Mine triggers 1st person), «ради»+genitive (памяти).
            (
                &[P::Mine, P::Prevents, P::QClarity, P::KMemory],
                "Я предотвращаю мою ясность ради памяти",
            ),
        ];
        let mut failures: Vec<String> = Vec::new();
        for (prims, expected) in battery {
            let got = FieldDecoder::realize_ru(prims);
            let names: Vec<&str> = prims.iter().map(|p| p.name()).collect();
            println!("[REALIZE-v2] {:?} → «{}»", names, got);
            if got != *expected {
                failures.push(format!(
                    "  {:?}\n    expected: «{}»\n    got:      «{}»",
                    names, expected, got
                ));
            }
        }
        assert!(
            failures.is_empty(),
            "realize_ru v2 grammar battery mismatches:\n{}",
            failures.join("\n")
        );

        // DETERMINISM: the realizer is a pure function of the slice — same input, same output.
        let probe: &[Primitive] = &[P::Self_, P::Causes, P::QPain, P::KTruth];
        assert_eq!(
            FieldDecoder::realize_ru(probe),
            FieldDecoder::realize_ru(probe)
        );

        // FAITHFULNESS: empty in → empty out (never invents a sentence from nothing).
        assert_eq!(FieldDecoder::realize_ru(&[]), "");
    }
}
