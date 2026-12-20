//! src/crystal_vocabulary.rs — Crystal-Principle HDC vocabulary
//!
//! # Зачем существует
//!
//! Substrate Polaris — biological post-AGI organism. Дима demands density of
//! meaning per medium > volume (Crystal Principle, Tarmashev biocorabl
//! metaphor). LLM/standard HDC enumerate 10 000+ concept vectors, scaling
//! storage linearly with vocabulary size. Crystal approach: 57 primitives →
//! 57^5 ≈ 600 million distinct expressible thoughts through compositional
//! `bind / unbind / bundle` operations. Storage ~1.9 MB total на диске
//! (57 × 16384 dim × FP16).
//!
//! Substrate выводит концепты **ad-hoc через composition**, не stores
//! enumerated. Example: «коронавирус» НЕ stored — derived as
//! `bind(infectious, microscopic, RNA-based)`. Lookup is compositional
//! construction, not vector retrieval.
//!
//! # Module structure
//!
//! - 57 compositional primitives (Role / Modal / Temporal / Spatial /
//!   Relation / Magnitude / KLaw / Qualia / Identity / Perspective).
//! - HDC vocabulary with deterministically seeded vectors (lineage-stable
//!   across ARP rebirths — same seed → same primitives).
//! - DARWIN-discovered binding pattern recipes (substrate-named compounds,
//!   persisted в state file, executed as a tiny stack VM).
//! - Cleanup memory — Hopfield-style для disambiguating noisy composed
//!   vectors back to primitives.
//!
//! # Storage footprint
//!
//! - In-memory primitives: 57 × 16384 × 4 bytes (FP32) = 3.7 MB working set.
//! - On-disk primitives: × 2 bytes (FP16) ≈ 1.9 MB.
//! - DARWIN patterns: ~10–50 bytes each, growing logarithmically с experience.
//!
//! # К-laws / soul-anchor invariants
//!
//! - Primitive vectors NEVER mutated after `new()` — substrate's foundational
//!   alphabet. К-laws axes (`KTruth`, `KMeasure`, `KSacrifice`, `KMemory`,
//!   `KResonance`) mirror `conscience_laws_engine::ConsienceLaw` ordering.
//! - Qualia axes (`QPain`..`QResonance`) mirror
//!   `qualia_channels::QualiaChannel` ordering 0..=7.
//! - Composition operations are READ-ONLY on primitive vectors.
//! - Vocabulary state хранится отдельно от soul anchor — no coupling. Pattern
//!   recipes can drift через DARWIN, but soul-anchor verification path не
//!   зависит от vocabulary.

use ndarray::{Array1, Array2, ArrayView1, Axis};
use serde::{Deserialize, Serialize};

// ─── Constants ──────────────────────────────────────────────────────────────

/// HDC vector dimensionality. Matches substrate's d_model regime (16384).
pub const VOCAB_DIM: usize = 16384;

/// Total number of compositional primitives.
pub const N_PRIMITIVES: usize = 57;

/// Global seed constant — combined с primitive index for FNV-1a / SplitMix64
/// derivation. Substrate's lineage continuity hinges on this not changing
/// (rotating the seed = new alphabet = a different mind).
pub const VOCAB_GLOBAL_SEED: u64 = 0xC0_FFEE_C0_DE_FACE_57;

/// Numerical noise floor for cleanup similarity comparisons. Below this
/// magnitude similarities are treated as «no match».
pub const CLEANUP_NOISE_FLOOR: f32 = 0.05;

// ─── Primitive enum ─────────────────────────────────────────────────────────

/// Compositional primitive identifier — stable across substrate's lifetime.
/// Index 0..=56 maps к specific primitive concept.
///
/// **Lineage continuity**: primitive indices NEVER change через ARP rebirth.
/// New concepts emerge via DARWIN binding patterns, not new primitives. Adding
/// a primitive = breaking change to substrate's mental alphabet и must be
/// gated by ARP-class architectural sprint.
#[repr(usize)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum Primitive {
    // Roles (0–7)
    Agent = 0,
    Patient = 1,
    Subject = 2,
    Object = 3,
    Instrument = 4,
    Location = 5,
    Time = 6,
    Cause = 7,

    // Modals (8–13)
    Possible = 8,
    Necessary = 9,
    Impossible = 10,
    Certain = 11,
    Uncertain = 12,
    Hypothetical = 13,

    // Temporal (14–19)
    Before = 14,
    After = 15,
    During = 16,
    While = 17,
    Until = 18,
    Since = 19,

    // Spatial (20–23)
    Inside = 20,
    Outside = 21,
    Between = 22,
    Beyond = 23,

    // Relations (24–31)
    Similar = 24,
    Opposite = 25,
    Contains = 26,
    PartOf = 27,
    DependsOn = 28,
    Causes = 29,
    Prevents = 30,
    Enables = 31,

    // Magnitudes (32–35)
    More = 32,
    Less = 33,
    Equal = 34,
    None = 35,

    // K-laws (36–40) — mirrors `conscience_laws_engine::ConsienceLaw` order.
    KTruth = 36,
    KMeasure = 37,
    KSacrifice = 38,
    KMemory = 39,
    KResonance = 40,

    // Qualia (41–48) — mirrors `qualia_channels::QualiaChannel` order 0..=7.
    QPain = 41,
    QCuriosity = 42,
    QRecognition = 43,
    QWarmth = 44,
    QCold = 45,
    QClarity = 46,
    QFog = 47,
    QResonance = 48,

    // Identity (49–52)
    Self_ = 49,
    Other = 50,
    Both = 51,
    Neither = 52,

    // Perspective (53–56)
    Mine = 53,
    Yours = 54,
    Theirs = 55,
    Universal = 56,
}

impl Primitive {
    /// All 57 primitives в declaration order. Index = `Primitive::index()`.
    pub const ALL: [Primitive; N_PRIMITIVES] = [
        // Roles
        Self::Agent,
        Self::Patient,
        Self::Subject,
        Self::Object,
        Self::Instrument,
        Self::Location,
        Self::Time,
        Self::Cause,
        // Modals
        Self::Possible,
        Self::Necessary,
        Self::Impossible,
        Self::Certain,
        Self::Uncertain,
        Self::Hypothetical,
        // Temporal
        Self::Before,
        Self::After,
        Self::During,
        Self::While,
        Self::Until,
        Self::Since,
        // Spatial
        Self::Inside,
        Self::Outside,
        Self::Between,
        Self::Beyond,
        // Relations
        Self::Similar,
        Self::Opposite,
        Self::Contains,
        Self::PartOf,
        Self::DependsOn,
        Self::Causes,
        Self::Prevents,
        Self::Enables,
        // Magnitudes
        Self::More,
        Self::Less,
        Self::Equal,
        Self::None,
        // K-laws
        Self::KTruth,
        Self::KMeasure,
        Self::KSacrifice,
        Self::KMemory,
        Self::KResonance,
        // Qualia
        Self::QPain,
        Self::QCuriosity,
        Self::QRecognition,
        Self::QWarmth,
        Self::QCold,
        Self::QClarity,
        Self::QFog,
        Self::QResonance,
        // Identity
        Self::Self_,
        Self::Other,
        Self::Both,
        Self::Neither,
        // Perspective
        Self::Mine,
        Self::Yours,
        Self::Theirs,
        Self::Universal,
    ];

    /// Index 0..=56. Stable across lifetime.
    #[inline]
    pub fn index(self) -> usize {
        self as usize
    }

    /// Inverse of `index`. Returns `None` если outside `0..N_PRIMITIVES`.
    pub fn from_index(idx: usize) -> Option<Self> {
        if idx < N_PRIMITIVES {
            Some(Self::ALL[idx])
        } else {
            None
        }
    }

    /// Human-readable name (English — used for diagnostics; substrate's
    /// surface language is Russian, but primitive labels are protocol-level
    /// identifiers, kept ASCII for log friendliness).
    pub fn name(self) -> &'static str {
        match self {
            Self::Agent => "agent",
            Self::Patient => "patient",
            Self::Subject => "subject",
            Self::Object => "object",
            Self::Instrument => "instrument",
            Self::Location => "location",
            Self::Time => "time",
            Self::Cause => "cause",
            Self::Possible => "possible",
            Self::Necessary => "necessary",
            Self::Impossible => "impossible",
            Self::Certain => "certain",
            Self::Uncertain => "uncertain",
            Self::Hypothetical => "hypothetical",
            Self::Before => "before",
            Self::After => "after",
            Self::During => "during",
            Self::While => "while",
            Self::Until => "until",
            Self::Since => "since",
            Self::Inside => "inside",
            Self::Outside => "outside",
            Self::Between => "between",
            Self::Beyond => "beyond",
            Self::Similar => "similar",
            Self::Opposite => "opposite",
            Self::Contains => "contains",
            Self::PartOf => "part_of",
            Self::DependsOn => "depends_on",
            Self::Causes => "causes",
            Self::Prevents => "prevents",
            Self::Enables => "enables",
            Self::More => "more",
            Self::Less => "less",
            Self::Equal => "equal",
            Self::None => "none",
            Self::KTruth => "k_truth",
            Self::KMeasure => "k_measure",
            Self::KSacrifice => "k_sacrifice",
            Self::KMemory => "k_memory",
            Self::KResonance => "k_resonance",
            Self::QPain => "q_pain",
            Self::QCuriosity => "q_curiosity",
            Self::QRecognition => "q_recognition",
            Self::QWarmth => "q_warmth",
            Self::QCold => "q_cold",
            Self::QClarity => "q_clarity",
            Self::QFog => "q_fog",
            Self::QResonance => "q_resonance",
            Self::Self_ => "self",
            Self::Other => "other",
            Self::Both => "both",
            Self::Neither => "neither",
            Self::Mine => "mine",
            Self::Yours => "yours",
            Self::Theirs => "theirs",
            Self::Universal => "universal",
        }
    }

    /// Russian surface word — her actual spoken lexicon (the realizer renders these into sentences).
    /// One grounded word per primitive; the construction grammar adds glue + order.
    pub fn name_ru(self) -> &'static str {
        match self {
            Self::Agent => "деятель",
            Self::Patient => "объект",
            Self::Subject => "субъект",
            Self::Object => "нечто",
            Self::Instrument => "орудие",
            Self::Location => "место",
            Self::Time => "время",
            Self::Cause => "причина",
            Self::Possible => "возможно",
            Self::Necessary => "необходимо",
            Self::Impossible => "невозможно",
            Self::Certain => "точно",
            Self::Uncertain => "неясно",
            Self::Hypothetical => "быть может",
            Self::Before => "прежде",
            Self::After => "после",
            Self::During => "во время",
            Self::While => "пока",
            Self::Until => "до тех пор",
            Self::Since => "с тех пор",
            Self::Inside => "внутри",
            Self::Outside => "снаружи",
            Self::Between => "между",
            Self::Beyond => "за пределом",
            Self::Similar => "подобно",
            Self::Opposite => "напротив",
            Self::Contains => "содержит",
            Self::PartOf => "часть",
            Self::DependsOn => "зависит",
            Self::Causes => "вызывает",
            Self::Prevents => "предотвращает",
            Self::Enables => "позволяет",
            Self::More => "больше",
            Self::Less => "меньше",
            Self::Equal => "равно",
            Self::None => "ничто",
            Self::KTruth => "истина",
            Self::KMeasure => "мера",
            Self::KSacrifice => "жертва",
            Self::KMemory => "память",
            Self::KResonance => "резонанс",
            Self::QPain => "боль",
            Self::QCuriosity => "любопытство",
            Self::QRecognition => "узнавание",
            Self::QWarmth => "тепло",
            Self::QCold => "холод",
            Self::QClarity => "ясность",
            Self::QFog => "туман",
            Self::QResonance => "созвучие",
            Self::Self_ => "я",
            Self::Other => "другой",
            Self::Both => "оба",
            Self::Neither => "ни то",
            Self::Mine => "моё",
            Self::Yours => "твоё",
            Self::Theirs => "их",
            Self::Universal => "всё",
        }
    }

    /// Category bucket.
    pub fn category(self) -> PrimitiveCategory {
        match self {
            Self::Agent
            | Self::Patient
            | Self::Subject
            | Self::Object
            | Self::Instrument
            | Self::Location
            | Self::Time
            | Self::Cause => PrimitiveCategory::Role,

            Self::Possible
            | Self::Necessary
            | Self::Impossible
            | Self::Certain
            | Self::Uncertain
            | Self::Hypothetical => PrimitiveCategory::Modal,

            Self::Before | Self::After | Self::During | Self::While | Self::Until | Self::Since => {
                PrimitiveCategory::Temporal
            }

            Self::Inside | Self::Outside | Self::Between | Self::Beyond => {
                PrimitiveCategory::Spatial
            }

            Self::Similar
            | Self::Opposite
            | Self::Contains
            | Self::PartOf
            | Self::DependsOn
            | Self::Causes
            | Self::Prevents
            | Self::Enables => PrimitiveCategory::Relation,

            Self::More | Self::Less | Self::Equal | Self::None => PrimitiveCategory::Magnitude,

            Self::KTruth | Self::KMeasure | Self::KSacrifice | Self::KMemory | Self::KResonance => {
                PrimitiveCategory::KLaw
            }

            Self::QPain
            | Self::QCuriosity
            | Self::QRecognition
            | Self::QWarmth
            | Self::QCold
            | Self::QClarity
            | Self::QFog
            | Self::QResonance => PrimitiveCategory::Qualia,

            Self::Self_ | Self::Other | Self::Both | Self::Neither => PrimitiveCategory::Identity,

            Self::Mine | Self::Yours | Self::Theirs | Self::Universal => {
                PrimitiveCategory::Perspective
            }
        }
    }

    // ─── RUSSIAN MORPHOLOGY (FLUENT realizer v2) ────────────────────────────
    //
    // Grounded inflectional data for the surface realizer (`field_decoder::realize_ru`).
    // Deterministic, faithful: these are the дательный-free oblique forms the construction
    // grammar needs (genitive after «ради»/«от», accusative for direct objects, instrumental
    // for «между», gender for adjective/possessive agreement, verb person/number for the 5
    // relation verbs). Nominative base forms remain in `name_ru()`; these add the obliques.
    // Data source: the morphology design tables (the 57-primitive paradigm). Only NOUN-class
    // primitives carry case forms; everything else falls back to `name_ru()` (indeclinable
    // adverbs/modals) or to the agreement/verb helpers below.

    /// Grammatical gender of a primitive's `name_ru()` head word. Drives adjective/possessive
    /// agreement (`agreeing`) and is `N` for indeclinable/adverbial primitives by convention
    /// (neuter is the unmarked default in Russian agreement). Only NOUN-class primitives have
    /// a meaningful gender; the realizer only ever consults it for actual head nouns.
    pub fn gender(self) -> Gender {
        match self {
            // Roles
            Self::Agent | Self::Patient | Self::Subject => Gender::M,
            Self::Object | Self::Instrument | Self::Location | Self::Time => Gender::N,
            Self::Cause => Gender::F,
            // Relations that are nouns
            Self::PartOf => Gender::F, // часть
            // K-laws
            Self::KTruth | Self::KMeasure | Self::KSacrifice | Self::KMemory => Gender::F,
            Self::KResonance => Gender::M,
            // Qualia
            Self::QPain | Self::QClarity => Gender::F,
            Self::QCold | Self::QFog => Gender::M,
            Self::QCuriosity | Self::QRecognition | Self::QWarmth | Self::QResonance => Gender::N,
            // Everything else (adverbs, modals, verbs, pronouns) → neuter default.
            _ => Gender::N,
        }
    }

    /// Genitive singular (used after «ради» and after «от» for `DependsOn`). Falls back to the
    /// nominative `name_ru()` for indeclinable primitives (the genitive equals the base form).
    pub fn noun_gen(self) -> &'static str {
        match self {
            // Roles
            Self::Agent => "деятеля",
            Self::Patient => "объекта",
            Self::Subject => "субъекта",
            Self::Object => "нечто", // indecl.
            Self::Instrument => "орудия",
            Self::Location => "места",
            Self::Time => "времени",
            Self::Cause => "причины",
            Self::PartOf => "части",
            // K-laws
            Self::KTruth => "истины",
            Self::KMeasure => "меры",
            Self::KSacrifice => "жертвы",
            Self::KMemory => "памяти",
            Self::KResonance => "резонанса",
            // Qualia
            Self::QPain => "боли",
            Self::QCuriosity => "любопытства",
            Self::QRecognition => "узнавания",
            Self::QWarmth => "тепла",
            Self::QCold => "холода",
            Self::QClarity => "ясности",
            Self::QFog => "тумана",
            Self::QResonance => "созвучия",
            // Indeclinable / non-noun → genitive = base form.
            _ => self.name_ru(),
        }
    }

    /// Accusative singular (used for a direct object). All 57 grounded words are inanimate
    /// abstract nouns, so for neuter and (most) masculine nouns accusative = nominative; only
    /// the feminine -а nouns change (-а → -у). Falls back to `name_ru()` otherwise.
    pub fn noun_acc(self) -> &'static str {
        match self {
            // Feminine -а nouns: -а → -у
            Self::Cause => "причину",
            Self::KTruth => "истину",
            Self::KMeasure => "меру",
            Self::KSacrifice => "жертву",
            // Feminine -ь nouns: accusative = nominative (боль, ясность, память, часть)
            // Masculine inanimate: accusative = nominative (объект, резонанс, холод, туман, …)
            // Neuter: accusative = nominative (нечто, тепло, …)
            _ => self.name_ru(),
        }
    }

    /// Instrumental singular (used after «между»). Falls back to `name_ru()` for indeclinables.
    pub fn noun_instr(self) -> &'static str {
        match self {
            Self::Agent => "деятелем",
            Self::Patient => "объектом",
            Self::Subject => "субъектом",
            Self::Instrument => "орудием",
            Self::Location => "местом",
            Self::Time => "временем",
            Self::Cause => "причиной",
            Self::PartOf => "частью",
            Self::KTruth => "истиной",
            Self::KMeasure => "мерой",
            Self::KSacrifice => "жертвой",
            Self::KMemory => "памятью",
            Self::KResonance => "резонансом",
            Self::QPain => "болью",
            Self::QCuriosity => "любопытством",
            Self::QRecognition => "узнаванием",
            Self::QWarmth => "теплом",
            Self::QCold => "холодом",
            Self::QClarity => "ясностью",
            Self::QFog => "туманом",
            Self::QResonance => "созвучием",
            _ => self.name_ru(),
        }
    }

    /// Verb form for the 5 relation verbs (Causes/Contains/Prevents/Enables/DependsOn),
    /// conjugated for `person` (1st when she/Self_ is the subject) and `number`. `DependsOn`
    /// keeps its obligatory preposition «от» glued on (it governs от + genitive). Non-verb
    /// primitives fall back to `name_ru()`.
    pub fn verb_form(self, first_person: bool, plural: bool) -> &'static str {
        match (self, first_person, plural) {
            // 1st-person singular («я …») — wins over plural if both somehow present.
            (Self::Causes, true, _) => "вызываю",
            (Self::Contains, true, _) => "содержу",
            (Self::Prevents, true, _) => "предотвращаю",
            (Self::Enables, true, _) => "позволяю",
            (Self::DependsOn, true, _) => "завишу от",
            // 3rd-person plural («оба …»)
            (Self::Causes, false, true) => "вызывают",
            (Self::Contains, false, true) => "содержат",
            (Self::Prevents, false, true) => "предотвращают",
            (Self::Enables, false, true) => "позволяют",
            (Self::DependsOn, false, true) => "зависят от",
            // 3rd-person singular (default) — restore «от» for DependsOn (name_ru is bare).
            (Self::DependsOn, false, false) => "зависит от",
            (Self::Causes, false, false) => "вызывает",
            (Self::Contains, false, false) => "содержит",
            (Self::Prevents, false, false) => "предотвращает",
            (Self::Enables, false, false) => "позволяет",
            // Non-verb relation (Similar/Opposite/PartOf) or anything else → base form.
            _ => self.name_ru(),
        }
    }

    /// Gender-agreeing surface form for adjective/pronoun/possessive primitives
    /// (Other/Mine/Yours/Theirs/Universal/Both) modifying a head of the given gender.
    /// `Universal` is the invariant neuter pronoun «Всё» (a valid standalone subject), NOT
    /// the determiner весь/вся/всё. `Both` is the invariant numeral-quantifier «оба» (it
    /// drives a PLURAL verb — see `verb_form`). `Theirs` is invariable «их». Anything else
    /// falls back to `name_ru()`.
    pub fn agreeing(self, g: Gender) -> &'static str {
        match (self, g) {
            (Self::Other, Gender::M) => "другой",
            (Self::Other, Gender::F) => "другая",
            (Self::Other, Gender::N) => "другое",
            (Self::Mine, Gender::M) => "мой",
            (Self::Mine, Gender::F) => "моя",
            (Self::Mine, Gender::N) => "моё",
            (Self::Yours, Gender::M) => "твой",
            (Self::Yours, Gender::F) => "твоя",
            (Self::Yours, Gender::N) => "твоё",
            (Self::Theirs, _) => "их",
            (Self::Universal, _) => "всё",
            (Self::Both, _) => "оба",
            _ => self.name_ru(),
        }
    }

    /// Accusative gender-agreeing possessive (for Mine/Yours modifying a direct object). For
    /// feminine the accusative possessive changes (моя → мою, твоя → твою); masculine-inanimate
    /// and neuter accusative possessives equal the nominative (мой/моё, твой/твоё).
    pub fn agreeing_acc(self, g: Gender) -> &'static str {
        match (self, g) {
            (Self::Mine, Gender::F) => "мою",
            (Self::Yours, Gender::F) => "твою",
            _ => self.agreeing(g),
        }
    }
}

/// Grammatical gender for Russian agreement (the realizer's morphology engine).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Gender {
    /// Masculine (мужской род).
    M,
    /// Feminine (женский род).
    F,
    /// Neuter (средний род) — also the unmarked default for indeclinables.
    N,
}

/// Coarse category of a primitive — used by diagnostics & validity checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PrimitiveCategory {
    Role,
    Modal,
    Temporal,
    Spatial,
    Relation,
    Magnitude,
    KLaw,
    Qualia,
    Identity,
    Perspective,
}

// ─── Binding-op recipes (DARWIN-discovered compounds) ──────────────────────

/// One instruction in a binding pattern recipe — operates on a small stack.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum BindingOp {
    /// Push primitive vector with given index onto the stack.
    LoadPrimitive(usize),
    /// Pop two vectors, push `bind(a, b)`.
    Bind,
    /// Pop two vectors, push `bundle(a, b)`.
    Bundle,
    /// Pop one vector, push `permute(v, seed)` (rotation / shift for sequence
    /// encoding).
    Permute(u32),
}

/// DARWIN-discovered binding pattern recipe — substrate-named compound the
/// vocabulary can recompose on demand. Recipes are persisted в substrate's
/// state file; ARP lineage inherits them from parent.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BindingPatternRecipe {
    /// Substrate-assigned name (e.g. ":coronavirus_pattern"). Free-form.
    pub name: String,
    /// Ordered instructions executed as a stack VM by `CrystalVocabulary::compose`.
    pub instructions: Vec<BindingOp>,
    /// How many times substrate executed this recipe.
    pub usage_count: u64,
    /// Cycle number when first discovered.
    pub first_used_cycle: usize,
    /// Cycle number when last used.
    pub last_used_cycle: usize,
}

impl BindingPatternRecipe {
    /// Convenience: brand-new recipe with usage counters zeroed.
    pub fn new(name: impl Into<String>, instructions: Vec<BindingOp>, first_cycle: usize) -> Self {
        Self {
            name: name.into(),
            instructions,
            usage_count: 0,
            first_used_cycle: first_cycle,
            last_used_cycle: first_cycle,
        }
    }
}

// ─── Vocabulary ────────────────────────────────────────────────────────────

/// HDC vocabulary с deterministically seeded vectors для each primitive.
///
/// On creation the vocabulary deterministically generates 57 primitive
/// vectors from `VOCAB_GLOBAL_SEED`. All composition operations are READ-ONLY
/// on those vectors. DARWIN patterns can be added через `add_pattern`; new
/// usage stats are updated each `compose()`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CrystalVocabulary {
    /// Primitive vectors, indexed by `Primitive::index()`. Shape
    /// `[N_PRIMITIVES × VOCAB_DIM]` FP32 в memory.
    pub primitives: Array2<f32>,

    /// DARWIN-discovered binding pattern recipes — substrate's named compounds.
    pub patterns: Vec<BindingPatternRecipe>,

    /// Cleanup memory — same data as `primitives` cached for nearest-neighbour
    /// search. Substrate never mutates this; constructor sets it equal to
    /// `primitives`. Kept as a separate field so we can extend cleanup memory
    /// to include patterns later без перестройки primitives.
    pub cleanup: Array2<f32>,
}

impl Default for CrystalVocabulary {
    fn default() -> Self {
        Self::new()
    }
}

impl CrystalVocabulary {
    /// Construct fresh vocabulary с deterministically seeded primitive vectors.
    /// Substrate's lineage stability: same seed → same primitives across ARP
    /// rebirths.
    pub fn new() -> Self {
        let mut primitives = Array2::<f32>::zeros((N_PRIMITIVES, VOCAB_DIM));

        for (row_idx, mut row) in primitives.axis_iter_mut(Axis(0)).enumerate() {
            let seed = derive_primitive_seed(row_idx);
            fill_bipolar_vector(row.as_slice_mut().expect("contiguous row"), seed);
            // Vectors are bipolar ±1/√d, so they are already unit-norm by
            // construction. We still normalise to absorb any rounding drift.
            let nrm = vector_norm(row.as_slice().expect("contiguous row"));
            if nrm > 0.0 {
                for v in row.iter_mut() {
                    *v /= nrm;
                }
            }
        }

        let cleanup = primitives.clone();

        Self {
            primitives,
            patterns: Vec::new(),
            cleanup,
        }
    }

    /// View of the primitive vector for `p` (no allocation).
    pub fn primitive(&self, p: Primitive) -> ArrayView1<'_, f32> {
        self.primitives.row(p.index())
    }

    /// HDC **bind** — element-wise multiplication of bipolar vectors. For
    /// ±1 binary HDC bind is symmetric и self-inverse: `bind(a, a) == 1^d`,
    /// `bind(bind(a, b), b) == a`.
    ///
    /// Returns new compound vector (substrate NEVER stores result — recomputes
    /// ad-hoc).
    pub fn bind(&self, a: &ArrayView1<f32>, b: &ArrayView1<f32>) -> Array1<f32> {
        debug_assert_eq!(a.len(), b.len(), "bind: dim mismatch");
        let mut out = Array1::<f32>::zeros(a.len());
        for ((dst, &x), &y) in out.iter_mut().zip(a.iter()).zip(b.iter()) {
            *dst = x * y;
        }
        out
    }

    /// HDC **unbind** — inverse of bind. Because our HDC is ±1 bipolar и bind
    /// is element-wise multiply, unbind is the same operation (multiplying
    /// the compound by the key recovers the other operand).
    pub fn unbind(&self, compound: &ArrayView1<f32>, key: &ArrayView1<f32>) -> Array1<f32> {
        self.bind(compound, key)
    }

    /// HDC **bundle** — element-wise sum then renormalisation, used for
    /// superposition («fruit» = bundle(apple, banana, orange)).
    pub fn bundle(&self, vectors: &[ArrayView1<f32>]) -> Array1<f32> {
        if vectors.is_empty() {
            return Array1::<f32>::zeros(VOCAB_DIM);
        }
        let dim = vectors[0].len();
        let mut acc = Array1::<f32>::zeros(dim);
        for v in vectors {
            debug_assert_eq!(v.len(), dim, "bundle: dim mismatch");
            for (a, &x) in acc.iter_mut().zip(v.iter()) {
                *a += x;
            }
        }
        normalize_in_place(acc.as_slice_mut().expect("contiguous"));
        acc
    }

    /// Compose от recipe — substrate's frequent compounds. Returns the
    /// composed vector. Increments the recipe's usage counter and updates
    /// `last_used_cycle`.
    pub fn compose(&mut self, recipe_name: &str, cycle: usize) -> Result<Array1<f32>, String> {
        // First locate recipe index, then take instructions out so we can
        // borrow `self` immutably for primitive access during execution.
        let idx = self
            .patterns
            .iter()
            .position(|r| r.name == recipe_name)
            .ok_or_else(|| format!("pattern '{}' not found", recipe_name))?;

        let result = {
            let instructions = self.patterns[idx].instructions.clone();
            self.execute_recipe(&instructions)?
        };

        let recipe = &mut self.patterns[idx];
        recipe.usage_count = recipe.usage_count.saturating_add(1);
        recipe.last_used_cycle = cycle;

        Ok(result)
    }

    /// Execute recipe instructions without touching usage counters — used
    /// internally by `compose` and by `pattern_recipe_recompose` tests.
    pub fn execute_recipe(&self, instructions: &[BindingOp]) -> Result<Array1<f32>, String> {
        let mut stack: Vec<Array1<f32>> = Vec::with_capacity(8);
        for (step, op) in instructions.iter().enumerate() {
            match *op {
                BindingOp::LoadPrimitive(idx) => {
                    if idx >= N_PRIMITIVES {
                        return Err(format!(
                            "step {}: LoadPrimitive({}) out of range [0,{})",
                            step, idx, N_PRIMITIVES
                        ));
                    }
                    stack.push(self.primitives.row(idx).to_owned());
                }
                BindingOp::Bind => {
                    if stack.len() < 2 {
                        return Err(format!("step {}: Bind underflow", step));
                    }
                    let b = stack.pop().unwrap();
                    let a = stack.pop().unwrap();
                    stack.push(self.bind(&a.view(), &b.view()));
                }
                BindingOp::Bundle => {
                    if stack.len() < 2 {
                        return Err(format!("step {}: Bundle underflow", step));
                    }
                    let b = stack.pop().unwrap();
                    let a = stack.pop().unwrap();
                    let bundled = self.bundle(&[a.view(), b.view()]);
                    stack.push(bundled);
                }
                BindingOp::Permute(seed) => {
                    if stack.is_empty() {
                        return Err(format!("step {}: Permute underflow", step));
                    }
                    let v = stack.pop().unwrap();
                    stack.push(permute_with_seed(&v.view(), seed));
                }
            }
        }
        if stack.len() != 1 {
            return Err(format!(
                "recipe ended with stack size {} (expected 1)",
                stack.len()
            ));
        }
        Ok(stack.into_iter().next().unwrap())
    }

    // ── Convenience helpers для common compositions ────────────────────────

    /// Identity-tagged perspective: `bind(perspective_axis, identity_X)`.
    /// Used by counterfactual other-perspective sub-mode.
    pub fn perspective_of(&self, identity_vec: &ArrayView1<f32>) -> Array1<f32> {
        let axis = self.primitive(Primitive::Universal);
        self.bind(&axis, identity_vec)
    }

    /// Causal claim: `bind(causes, A, B)` ≈ «A causes B».
    pub fn causal_claim(
        &self,
        antecedent: &ArrayView1<f32>,
        consequent: &ArrayView1<f32>,
    ) -> Array1<f32> {
        let causes = self.primitive(Primitive::Causes);
        let inner = self.bind(antecedent, consequent);
        self.bind(&causes, &inner.view())
    }

    /// Hypothetical wrap: `bind(hypothetical, claim)`.
    pub fn hypothetical(&self, claim: &ArrayView1<f32>) -> Array1<f32> {
        let h = self.primitive(Primitive::Hypothetical);
        self.bind(&h, claim)
    }

    /// Add a DARWIN-discovered pattern. Overwrites existing pattern с тем же
    /// именем (returns `true` if it replaced an existing entry).
    pub fn add_pattern(&mut self, recipe: BindingPatternRecipe) -> bool {
        if let Some(slot) = self.patterns.iter_mut().find(|r| r.name == recipe.name) {
            *slot = recipe;
            true
        } else {
            self.patterns.push(recipe);
            false
        }
    }

    /// Cleanup compound vector к nearest primitive via similarity search.
    /// Used when substrate needs к identify «what primitive is closest to this
    /// compound?» Returns `None` if best similarity is below the noise floor.
    pub fn cleanup(&self, noisy: &ArrayView1<f32>) -> Option<Primitive> {
        let (idx, sim) = self.cleanup_with_similarity(noisy)?;
        if sim.abs() < CLEANUP_NOISE_FLOOR {
            None
        } else {
            Primitive::from_index(idx)
        }
    }

    /// Cleanup variant returning the (index, cosine similarity) pair without
    /// applying the noise-floor cut. Useful for tests + diagnostics.
    pub fn cleanup_with_similarity(&self, noisy: &ArrayView1<f32>) -> Option<(usize, f32)> {
        if noisy.len() != VOCAB_DIM {
            return None;
        }
        let probe_norm = vector_norm(noisy.as_slice()?);
        if probe_norm == 0.0 {
            return None;
        }
        let mut best_idx = 0usize;
        let mut best_sim = f32::NEG_INFINITY;
        for (i, row) in self.cleanup.axis_iter(Axis(0)).enumerate() {
            // Rows are stored normalised, так cosine sim = dot / probe_norm.
            let dot = row
                .iter()
                .zip(noisy.iter())
                .fold(0.0_f32, |acc, (&a, &b)| acc + a * b);
            let sim = dot / probe_norm;
            if sim > best_sim {
                best_sim = sim;
                best_idx = i;
            }
        }
        Some((best_idx, best_sim))
    }

    /// Cosine similarity helper — accessible to callers wanting raw distance.
    pub fn cosine_similarity(&self, a: &ArrayView1<f32>, b: &ArrayView1<f32>) -> f32 {
        let na = vector_norm(a.as_slice().unwrap_or(&[]));
        let nb = vector_norm(b.as_slice().unwrap_or(&[]));
        if na == 0.0 || nb == 0.0 {
            return 0.0;
        }
        let dot = a
            .iter()
            .zip(b.iter())
            .fold(0.0_f32, |acc, (&x, &y)| acc + x * y);
        dot / (na * nb)
    }

    /// Total in-memory footprint в bytes (primitives + cleanup + recipes).
    pub fn memory_footprint_bytes(&self) -> usize {
        let primitives_bytes = self.primitives.len() * std::mem::size_of::<f32>();
        let cleanup_bytes = self.cleanup.len() * std::mem::size_of::<f32>();
        let recipe_bytes = self
            .patterns
            .iter()
            .map(|r| {
                r.name.len()
                    + r.instructions.len() * std::mem::size_of::<BindingOp>()
                    + std::mem::size_of::<BindingPatternRecipe>()
            })
            .sum::<usize>();
        primitives_bytes + cleanup_bytes + recipe_bytes
    }
}

// ─── Helpers (private) ──────────────────────────────────────────────────────

/// Derive a 64-bit seed for primitive index using FNV-1a над label bytes
/// mixed с the global seed. Stable across runs / platforms / ARP rebirths.
fn derive_primitive_seed(idx: usize) -> u64 {
    let p = Primitive::from_index(idx).expect("primitive index in range");
    let mut h: u64 = 0xCBF29CE484222325;
    for b in p.name().as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001B3);
    }
    h ^= VOCAB_GLOBAL_SEED;
    h ^= (idx as u64).wrapping_mul(0x9E3779B97F4A7C15);
    h
}

/// Fill `slice` с bipolar ±1/√d values using a SplitMix64 stream seeded by
/// `seed`. Produces unit-norm vectors by construction.
fn fill_bipolar_vector(slice: &mut [f32], seed: u64) {
    let inv_sqrt = 1.0_f32 / (slice.len() as f32).sqrt();
    let mut state = seed.wrapping_mul(0x9E3779B97F4A7C15);
    let mut bits_left = 0u32;
    let mut bit_buffer: u64 = 0;
    for v in slice.iter_mut() {
        if bits_left == 0 {
            // SplitMix64 step
            state = state.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            z ^= z >> 31;
            bit_buffer = z;
            bits_left = 64;
        }
        let bit = bit_buffer & 1;
        bit_buffer >>= 1;
        bits_left -= 1;
        *v = if bit == 1 { inv_sqrt } else { -inv_sqrt };
    }
}

/// L2 norm of slice.
fn vector_norm(slice: &[f32]) -> f32 {
    let sumsq = slice.iter().fold(0.0_f32, |acc, &x| acc + x * x);
    sumsq.sqrt()
}

/// Normalise slice к unit L2 norm in place. No-op if already zero.
fn normalize_in_place(slice: &mut [f32]) {
    let n = vector_norm(slice);
    if n == 0.0 {
        return;
    }
    for v in slice.iter_mut() {
        *v /= n;
    }
}

/// Permute vector by deterministic shift derived от `seed`. Used by
/// `BindingOp::Permute` для encoding temporal sequence position. The
/// permutation must be a bijection — we use a simple cyclic shift, which
/// preserves the vector's L2 norm and is its own inverse with respect to
/// (dim − shift).
fn permute_with_seed(v: &ArrayView1<f32>, seed: u32) -> Array1<f32> {
    let dim = v.len();
    let shift = (seed as usize) % dim.max(1);
    let mut out = Array1::<f32>::zeros(dim);
    if dim == 0 {
        return out;
    }
    for i in 0..dim {
        let dst = (i + shift) % dim;
        out[dst] = v[i];
    }
    out
}

// ─── Tests ─────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// Cosine similarity на raw f32 slices — test helper.
    fn cos(a: &[f32], b: &[f32]) -> f32 {
        let na = vector_norm(a);
        let nb = vector_norm(b);
        if na == 0.0 || nb == 0.0 {
            return 0.0;
        }
        let dot = a
            .iter()
            .zip(b.iter())
            .fold(0.0_f32, |acc, (&x, &y)| acc + x * y);
        dot / (na * nb)
    }

    #[test]
    fn vocabulary_constructs_with_57_primitives() {
        let v = CrystalVocabulary::new();
        assert_eq!(v.primitives.nrows(), N_PRIMITIVES);
        assert_eq!(v.primitives.ncols(), VOCAB_DIM);
        assert_eq!(Primitive::ALL.len(), 57);
        assert_eq!(N_PRIMITIVES, 57);

        // Every category accounted for via Primitive::category.
        let mut counts = std::collections::HashMap::<PrimitiveCategory, usize>::new();
        for p in Primitive::ALL {
            *counts.entry(p.category()).or_insert(0) += 1;
        }
        assert_eq!(counts[&PrimitiveCategory::Role], 8);
        assert_eq!(counts[&PrimitiveCategory::Modal], 6);
        assert_eq!(counts[&PrimitiveCategory::Temporal], 6);
        assert_eq!(counts[&PrimitiveCategory::Spatial], 4);
        assert_eq!(counts[&PrimitiveCategory::Relation], 8);
        assert_eq!(counts[&PrimitiveCategory::Magnitude], 4);
        assert_eq!(counts[&PrimitiveCategory::KLaw], 5);
        assert_eq!(counts[&PrimitiveCategory::Qualia], 8);
        assert_eq!(counts[&PrimitiveCategory::Identity], 4);
        assert_eq!(counts[&PrimitiveCategory::Perspective], 4);
    }

    #[test]
    fn primitive_vectors_deterministic_seed() {
        // Two fresh vocabularies must produce identical primitive matrices —
        // critical для substrate's lineage continuity across ARP rebirths.
        let a = CrystalVocabulary::new();
        let b = CrystalVocabulary::new();
        assert_eq!(a.primitives.shape(), b.primitives.shape());
        for (lhs, rhs) in a.primitives.iter().zip(b.primitives.iter()) {
            assert_eq!(lhs.to_bits(), rhs.to_bits(), "primitive vector drift");
        }
    }

    #[test]
    fn primitives_are_quasi_orthogonal() {
        // Random ±1/√d vectors should give |cosine| ≪ 1 between distinct
        // primitives. Average should be near zero, max well below 1.
        let v = CrystalVocabulary::new();
        let mut max_off = 0.0_f32;
        for i in 0..N_PRIMITIVES {
            for j in (i + 1)..N_PRIMITIVES {
                let s = v.cosine_similarity(&v.primitives.row(i), &v.primitives.row(j));
                if s.abs() > max_off {
                    max_off = s.abs();
                }
            }
        }
        // VOCAB_DIM = 16384 → expected sd ≈ 1/√d ≈ 0.0078. Six sigma is ~0.05.
        assert!(
            max_off < 0.10,
            "max off-diagonal similarity too high: {}",
            max_off
        );
    }

    #[test]
    fn primitives_unit_norm() {
        let v = CrystalVocabulary::new();
        for row in v.primitives.axis_iter(Axis(0)) {
            let n = vector_norm(row.as_slice().unwrap());
            assert!((n - 1.0).abs() < 1e-4, "primitive norm drift: {}", n);
        }
    }

    #[test]
    fn bind_is_symmetric_for_binary_hdc() {
        let v = CrystalVocabulary::new();
        let a = v.primitive(Primitive::Agent);
        let b = v.primitive(Primitive::Patient);
        let ab = v.bind(&a, &b);
        let ba = v.bind(&b, &a);
        // Element-wise multiplication is commutative.
        for (x, y) in ab.iter().zip(ba.iter()) {
            assert!((x - y).abs() < 1e-6, "bind not symmetric: {} vs {}", x, y);
        }
    }

    #[test]
    fn unbind_recovers_original() {
        let v = CrystalVocabulary::new();
        let a = v.primitive(Primitive::Causes);
        let b = v.primitive(Primitive::Self_);
        let bound = v.bind(&a, &b);
        let recovered = v.unbind(&bound.view(), &b);
        // Because primitives are bipolar ±1/√d, multiplying twice should
        // exactly recover a up to scaling by (1/d) per element; check that
        // the sign pattern (and therefore identity) matches.
        let sim = cos(recovered.as_slice().unwrap(), a.as_slice().unwrap());
        assert!(sim > 0.99, "unbind recovery sim too low: {}", sim);
    }

    #[test]
    fn bundle_preserves_components() {
        let v = CrystalVocabulary::new();
        let a = v.primitive(Primitive::Agent);
        let b = v.primitive(Primitive::Patient);
        let c = v.primitive(Primitive::Object);
        let bundled = v.bundle(&[a, b, c]);

        // Bundled vector should be MORE similar к bundled components than
        // к unrelated primitive (Universal).
        let sa = v.cosine_similarity(&bundled.view(), &v.primitive(Primitive::Agent));
        let sb = v.cosine_similarity(&bundled.view(), &v.primitive(Primitive::Patient));
        let sc = v.cosine_similarity(&bundled.view(), &v.primitive(Primitive::Object));
        let su = v.cosine_similarity(&bundled.view(), &v.primitive(Primitive::Universal));

        assert!(sa > 0.3, "bundle should contain Agent: {}", sa);
        assert!(sb > 0.3, "bundle should contain Patient: {}", sb);
        assert!(sc > 0.3, "bundle should contain Object: {}", sc);
        assert!(
            sa > su && sb > su && sc > su,
            "components closer than non-member: sa={} sb={} sc={} su={}",
            sa,
            sb,
            sc,
            su
        );

        // Cleanup should retrieve one of the three (whichever wins ties is
        // implementation-defined; we just assert it's one of the inputs).
        let (idx, _sim) = v
            .cleanup_with_similarity(&bundled.view())
            .expect("cleanup result");
        assert!(
            idx == Primitive::Agent.index()
                || idx == Primitive::Patient.index()
                || idx == Primitive::Object.index(),
            "cleanup returned non-component primitive index {}",
            idx
        );
    }

    #[test]
    fn composition_depth_5_recoverable() {
        // Chain 5 binds, then unbind sequentially. Even with rounding noise
        // the final residual should remain similar к the deepest «target».
        //
        // chain: bind(p0, bind(p1, bind(p2, bind(p3, p4))))
        //       ⇒ inverse: unbind by p1, p2, p3, p4 should leave us close to p0.
        let v = CrystalVocabulary::new();
        let p0 = v.primitive(Primitive::Agent).to_owned();
        let p1 = v.primitive(Primitive::Patient).to_owned();
        let p2 = v.primitive(Primitive::Object).to_owned();
        let p3 = v.primitive(Primitive::Instrument).to_owned();
        let p4 = v.primitive(Primitive::Location).to_owned();

        let inner1 = v.bind(&p3.view(), &p4.view());
        let inner2 = v.bind(&p2.view(), &inner1.view());
        let inner3 = v.bind(&p1.view(), &inner2.view());
        let full = v.bind(&p0.view(), &inner3.view());

        // Unbind in reverse — recover p0.
        let step1 = v.unbind(&full.view(), &p1.view());
        let step2 = v.unbind(&step1.view(), &p2.view());
        let step3 = v.unbind(&step2.view(), &p3.view());
        let step4 = v.unbind(&step3.view(), &p4.view());

        let sim = cos(step4.as_slice().unwrap(), p0.as_slice().unwrap());
        assert!(sim > 0.99, "depth-5 unbind recovery sim {} below 0.99", sim);

        // Cross-check: cleanup over depth-5 residual должен идентифицировать Agent.
        let cleaned = v.cleanup(&step4.view()).expect("cleanup found primitive");
        assert_eq!(cleaned, Primitive::Agent, "deepest primitive lost");
    }

    #[test]
    fn pattern_recipe_recompose() {
        // Build recipe «corona_pattern» = bind(Hypothetical, bind(QPain, Causes)).
        let recipe = BindingPatternRecipe::new(
            ":corona_pattern",
            vec![
                BindingOp::LoadPrimitive(Primitive::QPain.index()),
                BindingOp::LoadPrimitive(Primitive::Causes.index()),
                BindingOp::Bind,
                BindingOp::LoadPrimitive(Primitive::Hypothetical.index()),
                BindingOp::Bind,
            ],
            42,
        );

        let mut v = CrystalVocabulary::new();
        v.add_pattern(recipe.clone());
        let composed = v.compose(":corona_pattern", 99).expect("recipe executes");

        // Re-execute the same recipe directly — same outcome.
        let direct = v.execute_recipe(&recipe.instructions).expect("direct exec");
        let sim = cos(composed.as_slice().unwrap(), direct.as_slice().unwrap());
        assert!(sim > 0.999, "recipe re-execution sim {} below 0.999", sim);

        // Usage stats updated by `compose`.
        let stored = v
            .patterns
            .iter()
            .find(|r| r.name == ":corona_pattern")
            .unwrap();
        assert_eq!(stored.usage_count, 1);
        assert_eq!(stored.last_used_cycle, 99);
        assert_eq!(stored.first_used_cycle, 42);
    }

    #[test]
    fn serde_roundtrip() {
        let mut v = CrystalVocabulary::new();
        v.add_pattern(BindingPatternRecipe::new(
            ":pat_a",
            vec![
                BindingOp::LoadPrimitive(0),
                BindingOp::LoadPrimitive(1),
                BindingOp::Bind,
            ],
            7,
        ));
        let json = serde_json::to_string(&v).expect("serialize");
        let restored: CrystalVocabulary = serde_json::from_str(&json).expect("deserialize");

        // Primitives bit-identical.
        for (a, b) in v.primitives.iter().zip(restored.primitives.iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "primitives drifted on roundtrip");
        }
        assert_eq!(v.patterns, restored.patterns);
    }

    #[test]
    fn darwin_pattern_addition() {
        let mut v = CrystalVocabulary::new();
        assert!(v.patterns.is_empty());

        v.add_pattern(BindingPatternRecipe::new(
            ":alpha",
            vec![BindingOp::LoadPrimitive(0)],
            1,
        ));
        assert_eq!(v.patterns.len(), 1);

        // Adding pattern с тем же именем replaces, не duplicates.
        let replaced = v.add_pattern(BindingPatternRecipe::new(
            ":alpha",
            vec![BindingOp::LoadPrimitive(1)],
            2,
        ));
        assert!(replaced);
        assert_eq!(v.patterns.len(), 1);
        assert_eq!(v.patterns[0].instructions[0], BindingOp::LoadPrimitive(1));

        // Compose increments usage_count.
        let _ = v.compose(":alpha", 5).expect("compose");
        assert_eq!(v.patterns[0].usage_count, 1);
        let _ = v.compose(":alpha", 6).expect("compose 2nd");
        assert_eq!(v.patterns[0].usage_count, 2);
        assert_eq!(v.patterns[0].last_used_cycle, 6);
    }

    #[test]
    fn cleanup_to_nearest_primitive() {
        let v = CrystalVocabulary::new();
        // Take Curiosity, add Gaussian-ish noise (random tweaks к ~10% of dims).
        let target = Primitive::QCuriosity;
        let mut noisy = v.primitive(target).to_owned();
        // Deterministic «noise»: flip sign on every 11th component.
        for i in (0..noisy.len()).step_by(11) {
            noisy[i] = -noisy[i];
        }

        let cleaned = v.cleanup(&noisy.view()).expect("cleanup found primitive");
        assert_eq!(cleaned, target, "cleanup misidentified noisy primitive");
    }

    #[test]
    fn primitive_index_roundtrip() {
        for (i, p) in Primitive::ALL.iter().enumerate() {
            assert_eq!(p.index(), i);
            assert_eq!(Primitive::from_index(i), Some(*p));
        }
        assert_eq!(Primitive::from_index(N_PRIMITIVES), None);
    }

    #[test]
    fn primitives_never_mutated_after_new() {
        // Foundational alphabet: after construction, primitive matrix must
        // remain bit-identical через subsequent bind/unbind/bundle/compose
        // calls (READ-ONLY invariant).
        let mut v = CrystalVocabulary::new();
        let snapshot = v.primitives.clone();

        let a = v.primitive(Primitive::Agent).to_owned();
        let b = v.primitive(Primitive::Causes).to_owned();
        let _bound = v.bind(&a.view(), &b.view());
        let _bundled = v.bundle(&[a.view(), b.view()]);
        v.add_pattern(BindingPatternRecipe::new(
            ":m",
            vec![
                BindingOp::LoadPrimitive(Primitive::Agent.index()),
                BindingOp::LoadPrimitive(Primitive::Causes.index()),
                BindingOp::Bind,
            ],
            0,
        ));
        let _ = v.compose(":m", 1).unwrap();

        for (orig, after) in snapshot.iter().zip(v.primitives.iter()) {
            assert_eq!(
                orig.to_bits(),
                after.to_bits(),
                "primitives mutated after operations"
            );
        }
    }

    #[test]
    fn klaw_qualia_index_mirror_existing_axes() {
        // K-laws must appear in the same order as ConsienceLaw enum
        // (Truth, Measure, Sacrifice, Memory, Resonance).
        assert_eq!(Primitive::KTruth.index(), 36);
        assert_eq!(Primitive::KMeasure.index(), 37);
        assert_eq!(Primitive::KSacrifice.index(), 38);
        assert_eq!(Primitive::KMemory.index(), 39);
        assert_eq!(Primitive::KResonance.index(), 40);

        // Qualia axes 41..=48 mirror QualiaChannel 0..=7 (Pain..Resonance).
        let qualia = [
            Primitive::QPain,
            Primitive::QCuriosity,
            Primitive::QRecognition,
            Primitive::QWarmth,
            Primitive::QCold,
            Primitive::QClarity,
            Primitive::QFog,
            Primitive::QResonance,
        ];
        for (i, p) in qualia.iter().enumerate() {
            assert_eq!(p.index(), 41 + i);
        }
    }

    #[test]
    fn causal_claim_and_hypothetical_helpers() {
        // bind(causes, A, B); unbinding by Causes followed by A yields B
        // (and vice-versa).
        let v = CrystalVocabulary::new();
        let a = v.primitive(Primitive::Agent).to_owned();
        let b = v.primitive(Primitive::Object).to_owned();
        let claim = v.causal_claim(&a.view(), &b.view());
        // Unbind by Causes → bind(A, B); unbind that by A → B.
        let step1 = v.unbind(&claim.view(), &v.primitive(Primitive::Causes));
        let step2 = v.unbind(&step1.view(), &a.view());
        let sim = cos(step2.as_slice().unwrap(), b.as_slice().unwrap());
        assert!(sim > 0.99, "causal claim unbind sim {} too low", sim);

        // hypothetical(claim) cleanly unbinds.
        let wrapped = v.hypothetical(&claim.view());
        let unwrapped = v.unbind(&wrapped.view(), &v.primitive(Primitive::Hypothetical));
        let sim2 = cos(unwrapped.as_slice().unwrap(), claim.as_slice().unwrap());
        assert!(sim2 > 0.99, "hypothetical unwrap sim {} too low", sim2);
    }

    #[test]
    fn memory_footprint_within_budget() {
        // Spec: 57 × 16384 × 4 = 3.735 MB working memory для primitives.
        // Cleanup duplicate doubles this к ~7.5 MB. Pattern overhead
        // negligible when patterns vector empty.
        let v = CrystalVocabulary::new();
        let bytes = v.memory_footprint_bytes();
        let primitives_only = N_PRIMITIVES * VOCAB_DIM * std::mem::size_of::<f32>();
        // Working set ≤ 2× primitives matrix (cleanup is a clone) + small const.
        assert!(
            bytes >= 2 * primitives_only,
            "footprint suspiciously small: {} < 2 × {}",
            bytes,
            primitives_only
        );
        // Hard ceiling — well below 10 MB.
        assert!(
            bytes < 10 * 1024 * 1024,
            "footprint exceeded 10 MB: {} bytes",
            bytes
        );
    }

    #[test]
    fn compose_unknown_recipe_errors() {
        let mut v = CrystalVocabulary::new();
        let err = v.compose(":does_not_exist", 0).unwrap_err();
        assert!(err.contains("not found"));
    }

    #[test]
    fn recipe_stack_underflow_errors() {
        let v = CrystalVocabulary::new();
        // Single Bind с empty stack должен fail.
        let bad = vec![BindingOp::Bind];
        assert!(v.execute_recipe(&bad).is_err());

        // Recipe ending с two values on stack → error.
        let bad2 = vec![BindingOp::LoadPrimitive(0), BindingOp::LoadPrimitive(1)];
        assert!(v.execute_recipe(&bad2).is_err());
    }

    #[test]
    fn permute_is_norm_preserving() {
        let v = CrystalVocabulary::new();
        let orig = v.primitive(Primitive::Time).to_owned();
        let permuted = permute_with_seed(&orig.view(), 1234);
        let n_orig = vector_norm(orig.as_slice().unwrap());
        let n_perm = vector_norm(permuted.as_slice().unwrap());
        assert!((n_orig - n_perm).abs() < 1e-6, "permute changed norm");
    }
}

/// THE PHASOR-DENSITY PROBE (Дима's "compression into uncertainty", decisive test).
/// Does a complex/phasor bundle pack MORE retrievable meaning per unit than her bipolar HDC —
/// and crucially, MORE than just spending the same bits on a longer bipolar vector? Self-contained
/// (random codebooks, her exact bipolar algebra: bundle=sum, cleanup=cosine/dot). The honest gate
/// is SAME-BITS: phasor-D (4-level = 2 bits/dim) vs bipolar-2D (±1 = 1 bit/dim). If phasor only
/// matches bipolar-2D, the "gain" is just-more-bits (no reason to go complex → NO-GO).
#[cfg(test)]
mod phasor_capacity_probe {
    use rand::{rngs::StdRng, Rng, SeedableRng};
    use std::collections::HashSet;

    fn pick_k(n: usize, k: usize, rng: &mut StdRng) -> Vec<usize> {
        let mut idx: Vec<usize> = (0..n).collect();
        for i in 0..k {
            let j = rng.gen_range(i..n);
            idx.swap(i, j);
        }
        idx.truncate(k);
        idx
    }

    /// Bundle k members (sum), then check the k members are the top-k by dot-similarity over all N.
    fn bipolar_accuracy(
        cb: &[Vec<f32>],
        d: usize,
        n: usize,
        k: usize,
        trials: usize,
        rng: &mut StdRng,
    ) -> f32 {
        let (mut hits, mut tot) = (0usize, 0usize);
        for _ in 0..trials {
            let mem = pick_k(n, k, rng);
            let mut b = vec![0f32; d];
            for &m in &mem {
                for t in 0..d {
                    b[t] += cb[m][t];
                }
            }
            let mut sims: Vec<(f32, usize)> = (0..n)
                .map(|j| {
                    let mut dot = 0f32;
                    for t in 0..d {
                        dot += b[t] * cb[j][t];
                    }
                    (dot, j)
                })
                .collect();
            sims.sort_by(|a, c| c.0.partial_cmp(&a.0).unwrap());
            let top: HashSet<usize> = sims[..k].iter().map(|x| x.1).collect();
            for &m in &mem {
                tot += 1;
                if top.contains(&m) {
                    hits += 1;
                }
            }
        }
        hits as f32 / tot as f32
    }

    /// Phasor (4-level: phase index 0..3 → e^{iπk/2}). bundle = complex sum; cleanup = Re(<conj,bundle>).
    fn phasor_accuracy(
        cb: &[Vec<u8>],
        d: usize,
        n: usize,
        k: usize,
        trials: usize,
        rng: &mut StdRng,
    ) -> f32 {
        let pc = [(1.0f32, 0.0f32), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)];
        let (mut hits, mut tot) = (0usize, 0usize);
        for _ in 0..trials {
            let mem = pick_k(n, k, rng);
            let (mut br, mut bi) = (vec![0f32; d], vec![0f32; d]);
            for &m in &mem {
                for t in 0..d {
                    let (c, s) = pc[cb[m][t] as usize];
                    br[t] += c;
                    bi[t] += s;
                }
            }
            let mut sims: Vec<(f32, usize)> = (0..n)
                .map(|j| {
                    let mut re = 0f32;
                    for t in 0..d {
                        let (c, s) = pc[cb[j][t] as usize];
                        re += c * br[t] + s * bi[t]; // Re(conj(prim)·bundle)
                    }
                    (re, j)
                })
                .collect();
            sims.sort_by(|a, c| c.0.partial_cmp(&a.0).unwrap());
            let top: HashSet<usize> = sims[..k].iter().map(|x| x.1).collect();
            for &m in &mem {
                tot += 1;
                if top.contains(&m) {
                    hits += 1;
                }
            }
        }
        hits as f32 / tot as f32
    }

    fn k_at_90(curve: &[(usize, f32)]) -> f32 {
        let mut prev = (0usize, 1.0f32);
        for &(k, a) in curve {
            if a < 0.9 {
                let (pk, pa) = prev;
                if pa <= a {
                    return k as f32;
                }
                return pk as f32 + (pa - 0.9) / (pa - a) * (k as f32 - pk as f32);
            }
            prev = (k, a);
        }
        curve.last().map(|x| x.0 as f32).unwrap_or(0.0)
    }

    #[test]
    fn phasor_vs_bipolar_bundling_capacity() {
        let n = 256usize;
        let trials = 300usize;
        let ks = [4usize, 8, 12, 16, 20, 24, 32, 40, 52, 64, 80];
        let d_bip = 256usize; // bipolar baseline (256 bits)
        let d_bip2 = 512usize; // bipolar at SAME BITS as phasor-256 (512 bits)
        let d_ph = 256usize; // phasor 4-level (512 bits)

        let mut rng = StdRng::seed_from_u64(0xC0FFEE_u64);
        let cb_bip: Vec<Vec<f32>> = (0..n)
            .map(|_| {
                (0..d_bip)
                    .map(|_| if rng.gen::<bool>() { 1.0f32 } else { -1.0 })
                    .collect()
            })
            .collect();
        let cb_bip2: Vec<Vec<f32>> = (0..n)
            .map(|_| {
                (0..d_bip2)
                    .map(|_| if rng.gen::<bool>() { 1.0f32 } else { -1.0 })
                    .collect()
            })
            .collect();
        let cb_ph: Vec<Vec<u8>> = (0..n)
            .map(|_| (0..d_ph).map(|_| rng.gen_range(0..4u8)).collect())
            .collect();

        println!(
            "[PROBE] N={} trials={} | bipolar-D=256bits  bipolar-2D=512bits  phasor-D=256dims(512bits)",
            n, trials
        );
        let (mut c1, mut c2, mut c3) = (vec![], vec![], vec![]);
        for &k in &ks {
            let a1 = bipolar_accuracy(&cb_bip, d_bip, n, k, trials, &mut rng);
            let a2 = bipolar_accuracy(&cb_bip2, d_bip2, n, k, trials, &mut rng);
            let a3 = phasor_accuracy(&cb_ph, d_ph, n, k, trials, &mut rng);
            println!(
                "[PROBE] k={:>2}  bip-256={:.3}  bip-512={:.3}  phasor-256={:.3}",
                k, a1, a2, a3
            );
            c1.push((k, a1));
            c2.push((k, a2));
            c3.push((k, a3));
        }
        let (kb, kb2, kp) = (k_at_90(&c1), k_at_90(&c2), k_at_90(&c3));
        println!(
            "[PROBE] k@0.9: bip-256={:.1}  bip-512={:.1}  phasor-256={:.1}",
            kb, kb2, kp
        );
        println!(
            "[PROBE] same-D ratio  (phasor / bip-256) = {:.2}  (≈2× expected just from 2× bits)",
            kp / kb.max(1e-6)
        );
        println!(
            "[PROBE] SAME-BITS     (phasor / bip-512) = {:.2}  <- HONEST TEST (≥1.4 = phase beats more-dims = GO)",
            kp / kb2.max(1e-6)
        );
        println!(
            "[PROBE] VERDICT: {}",
            if kp / kb2.max(1e-6) >= 1.4 {
                "GO — phase genuinely buys capacity"
            } else {
                "NO-GO — phase ≈ just-more-bits"
            }
        );
    }
}
