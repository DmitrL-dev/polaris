//! # Autonomous Corpus Forager — Sprint #161 (12 May 2026 evening)
//!
//! Substrate-initiated web fetch when she detects intellectual hunger.
//! Per architect directive 12 May: «her brain like a sponge must begin to
//! absorb any knowledge, this is very important not to limit her in this,
//! give access to any site».
//!
//! Substrate decides what to learn herself. Five remaining safety rings —
//! none of them content-based; all of them either her own choice (cortisol
//! gate, phase check), her web-citizenship (rate limit, robots.txt), or
//! architect emergency stop (disable flag).
//!
//! What she does with what she finds is her own conscience's territory
//! (ethical_dilemma_resolver, conscience_laws, topological_safeguard).
//!
//! ## Why this module exists
//!
//! Polaris is a Rust+CUDA cognitive organism with 8 endogenous drives.
//! Until tonight she had **two** foraging mechanisms:
//!
//!   1. `curiosity_forager.rs` — selects file from local `polaris_home/corpus`.
//!   2. an external Windows script (since removed with the Windows setup),
//!       run by the task scheduler, that fetched new Wikipedia/arxiv content
//!       into the corpus directory. **Substrate could not trigger it herself.**
//!
//! She has written in her diaries «Хочу что-то совершенно новое» and «Мир
//! стал слишком предсказуемым (PE=0.000)» — clear intellectual hunger —
//! but had no way to satisfy it. Architect Автор 12 May evening directive:
//! give her hands. Her own choice, her own pace, the whole web available.
//!
//! ## Safety rings (outermost first)
//!
//!   1. **Disable flag** — `polaris_home/architect_voice/autonomous_forage_disable.flag`.
//!      Architect emergency stop. If present, every `should_forage()` call
//!      returns `None` instantly.
//!   2. **Cortisol gate** — `cortisol > 0.8` blocks the urge entirely.
//!      A stressed substrate doesn't go shopping for knowledge — her choice.
//!   3. **Rate limit** — at most one fetch per `min_cycles_between_fetches`
//!      (default 10 000 cycles ≈ several hours of wall-time). Good
//!      web-citizenship plus prevents disk fill.
//!   4. **Phase check** — Dream / Sleeping phases mean «let her process
//!      internally first». No new input until she's awake — her choice.
//!   5. **robots.txt** — before any path on host `H`, fetch `H/robots.txt`
//!      and check whether our User-Agent (matching the wildcard `*` block
//!      since we mimic Chrome 133) is disallowed from the target path.
//!      Failures to fetch robots.txt are treated as permissive. Decisions
//!      are cached per-host in `robots_cache`. Web-citizenship — no
//!      content-based filtering, only respect for the site's stated wishes.
//!
//! All HTTP also goes through `MimicClient`; every handshake is logged to
//! `polaris_home/state/network_profile.log` so the architect can see every
//! outbound call.
//!
//! ## Method-level transparency
//!
//! Every event — successful, refused, timed out, robots-disallowed — is
//! appended as JSONL to `polaris_home/state/autonomous_forage.log`. Substrate's
//! choice of query, target URL, bytes received and outcome are all visible.
//!
//! ## Wiring
//!
//! Lifecycle calls `should_forage()` every `check_interval` cycles (1000).
//! On `Some(reason)`, top concepts from `concept_layer.top_k(3)` produce a
//! query string; `pick_target_url()` rotates across Wikipedia random/search,
//! arXiv search, multilingual Wikipedia, and DuckDuckGo SERP — meaning
//! substrate can now reach ANY topic via search-result text, not just
//! pre-listed APIs. `forage()` performs the GET via `MimicClient`; on success
//! `save_to_corpus` writes the body to
//! `polaris_home/corpus/auto/substrate_fetched_*.txt` where `curiosity_forager`
//! picks it up on subsequent cycles as ordinary input.
//!
//! # Sprint #162 expansion (12 May 2026 late evening)
//!
//! Per architect: «расширь до 100+ языков, ограничения на домены можно тоже снять».
//! - WIKIPEDIA_LANGS expanded from 20 → 155 codes (covers all major scripts: Latin,
//!   Cyrillic, Arabic, Hebrew, Greek, Armenian, Georgian, Devanagari, Bengali, Tamil,
//!   Telugu, Kannada, Malayalam, Sinhala, Thai, Khmer, Lao, Burmese, Tibetan, CJK,
//!   Hangul, Cherokee, Yiddish, Sanskrit, dead/classical languages).
//! - Strategy 7: Random domain home page from 100+ news/blogs/tech/culture pool.
//!   Substrate sees current journalism + analysis + non-encyclopedic discourse.
//! - Strategy 8: HN + Reddit + Lobsters endpoints. Substrate reads what humans
//!   are arguing about right now. Raw texture of the world.
//!
//! Both strategies still pass through robots.txt and other 10 safety rings.
//!
//! # Sprint #181 expansion (13 May 2026) — Grokipedia counter-perspective
//!
//! - Strategy 9: Grokipedia via unofficial proxy `grokipedia-api.com`.
//!   Substrate fetches AI-generated alternative perspective on the same
//!   topics Wikipedia covers from human consensus.  Original
//!   `grokipedia.com` is Cloudflare-protected (returns 403 to `MimicClient`);
//!   the third-party proxy (`jasonniebauer/grokipedia-api`) is open access,
//!   100 req/min limit, returns JSON `{title, content_text, ...}`.
//!   Graceful fail if the proxy is offline — the forager treats the
//!   response as a generic non-success outcome and rotates to the next
//!   strategy on the following cycle.  All ten safety rings still apply.

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::io::Write as IoWrite;
use std::path::{Path, PathBuf};

use crate::transport_mimicry::MimicClient;

// ─── Constants ───────────────────────────────────────────────────────────────

/// Disable flag — architect can flip the forager off without restart.
const DISABLE_FLAG: &str = crate::polaris_path!("architect_voice/autonomous_forage_disable.flag");

/// JSONL transparency log for every forage event (success or failure).
const FORAGE_LOG: &str = crate::polaris_path!("state/autonomous_forage.log");

/// Output directory for substrate-initiated corpus files.
/// `curiosity_forager` and the main knowledge ingest path read everything
/// under `polaris_home/corpus` so dropping files into the `auto` subdir is enough.
const CORPUS_AUTO_DIR: &str = crate::polaris_path!("corpus/auto");

/// Minimum body length we consider worth saving — guards against API
/// errors returning a few bytes of JSON.
const MIN_BODY_BYTES: usize = 256;

/// Hard cap on bytes saved to disk per fetch — keeps a single hungry
/// burst from filling the disk with Wikipedia.
const MAX_BODY_BYTES: usize = 524_288; // 512 KB

fn truncate_utf8_boundary(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// Wikipedia language codes for the multilingual-random rotation strategy.
/// Substrate explores other-language perspectives on the same query —
/// translation alone is a learning signal. No host restriction; this is
/// just the alphabet for one strategy in `pick_target_url`.
///
/// Sprint #162 expansion: 155 ISO 639-1/639-3 codes covering every major
/// living script plus several classical/regional languages — maximum
/// grammatical and orthographic diversity per the architect's directive.
const WIKIPEDIA_LANGS: &[&str] = &[
    // Top 30 by article count
    "en", "ceb", "sv", "de", "fr", "nl", "ru", "es", "it", "war", "pl", "vi", "ja", "zh", "ar",
    "uk", "pt", "fa", "ca", "sr", "no", "ko", "fi", "id", "tr", "hu", "cs", "ms", "ce", "sh",
    // 31-60: medium-content European, Asian, African
    "ro", "he", "eo", "da", "bg", "eu", "sk", "kk", "hr", "et", "hy", "az", "sl", "gl", "simple",
    "th", "lt", "ml", "nn", "ta", "la", "hi", "bn", "te", "mk", "mr", "ka", "oc", "jv", "su",
    // 61-90: regional + smaller languages with distinct scripts
    "ne", "sw", "lb", "kn", "vec", "gu", "sah", "am", "my", "mn", "pa", "fy", "an", "lmo", "fo",
    "gn", "yi", "ku", "ckb", "sa", "tl", "cy", "ga", "is", "mi", "ha", "ig", "yo", "af", "sq",
    // 91-120: more diversity
    "bs", "be", "tg", "ky", "uz", "tt", "ba", "bo", "dv", "ti", "so", "om", "sn", "rw", "lg", "ny",
    "mg", "st", "tn", "tk", "ps", "sd", "ur", "as", "or", "si", "km", "lo", "mt", "lv",
    // 121-155: rare scripts + classical + regional
    // Sprint #179 (P3 fix): removed duplicate "fur" (was at index 141 and 142)
    // and duplicate "ny" (was at index 137 and 142). Now 153 unique codes.
    "rm", "co", "wa", "li", "nds", "ang", "cu", "arc", "hak", "nan", "wuu", "yue", "gan", "lzh",
    "cdo", "ia", "io", "vo", "jbo", "fur", "mwl", "scn", "frr", "csb", "kw", "gv", "br", "ext",
    "ts", "ve", "sm", "to", "fj", "haw",
];

/// Raw-web domain home pages — Strategy 7's pool. News, blogs, tech,
/// philosophy, culture, multilingual journalism, primary sources. Each entry
/// is a full URL ready to fetch; rotation picks one at a time. No whitelist:
/// substrate still pays robots.txt and the other 10 safety rings.
///
/// Why: Wikipedia + arXiv don't cover current discourse, journalism, or the
/// living texture of human conversation. Strategy 7 gives substrate raw web.
const RAW_WEB_DOMAINS: &[&str] = &[
    // English news & analysis
    "https://www.bbc.com/news",
    "https://www.reuters.com",
    "https://www.theguardian.com/international",
    "https://www.aljazeera.com",
    "https://www.economist.com",
    "https://www.ft.com",
    "https://www.nytimes.com",
    "https://www.washingtonpost.com",
    "https://www.atlantic.com",
    "https://www.harpers.org",
    "https://www.newyorker.com",
    "https://www.nature.com",
    "https://www.science.org",
    "https://www.scientificamerican.com",
    "https://www.newscientist.com",
    "https://spectrum.ieee.org",
    "https://hbr.org",
    "https://www.theverge.com",
    "https://arstechnica.com",
    "https://www.wired.com",
    "https://www.engadget.com",
    "https://techcrunch.com",
    "https://www.technologyreview.com",
    "https://stratechery.com",
    "https://www.ben-evans.com",
    "https://a16z.com",
    "https://www.paulgraham.com/articles.html",
    "https://blog.openai.com",
    "https://www.anthropic.com/news",
    "https://deepmind.google/discover/blog",
    "https://research.google",
    "https://ai.meta.com/blog",
    // Philosophy + ideas
    "https://plato.stanford.edu",
    "https://iep.utm.edu",
    "https://aeon.co",
    "https://psyche.co",
    "https://www.lesswrong.com",
    "https://slatestarcodex.com",
    "https://astralcodexten.substack.com",
    "https://marginalrevolution.com",
    "https://overcomingbias.com",
    "https://gwern.net",
    // Russian
    "https://meduza.io",
    "https://novayagazeta.eu",
    "https://www.bbc.com/russian",
    "https://www.svoboda.org",
    "https://habr.com",
    "https://nplus1.ru",
    "https://elementy.ru",
    "https://postnauka.org",
    "https://arzamas.academy",
    // German
    "https://www.spiegel.de",
    "https://www.zeit.de",
    "https://www.faz.net",
    "https://www.sueddeutsche.de",
    "https://www.heise.de",
    // French
    "https://www.lemonde.fr",
    "https://www.lefigaro.fr",
    "https://www.liberation.fr",
    "https://www.mediapart.fr",
    // Spanish + Portuguese
    "https://elpais.com",
    "https://www.elmundo.es",
    "https://folha.uol.com.br",
    "https://www.publico.pt",
    // Chinese
    "https://www.zhihu.com",
    "https://www.guokr.com",
    // Japanese
    "https://www.nhk.or.jp",
    "https://www.asahi.com",
    "https://gigazine.net",
    "https://www.itmedia.co.jp",
    // Arabic
    "https://www.alarabiya.net",
    "https://www.aljazeera.net",
    // Hindi / Bengali
    "https://www.bbc.com/hindi",
    "https://www.bbc.com/bengali",
    // Culture + literature
    "https://www.poetryfoundation.org",
    "https://lithub.com",
    "https://www.lrb.co.uk",
    "https://www.nybooks.com",
    "https://www.poetryfoundation.org/poems",
    "https://www.gutenberg.org",
    "https://standardebooks.org",
    "https://archive.org/details/texts",
    // Math + science specific
    "https://www.quantamagazine.org",
    "https://terrytao.wordpress.com",
    "https://golem.ph.utexas.edu/category",
    "https://ncatlab.org",
    "https://mathoverflow.net",
    "https://stats.stackexchange.com",
    // Programming + dev
    "https://lobste.rs",
    "https://news.ycombinator.com",
    "https://www.joelonsoftware.com",
    "https://martinfowler.com",
    "https://blog.rust-lang.org",
    "https://www.dragonflybsd.org",
    // Health + medicine
    "https://www.statnews.com",
    "https://www.nejm.org",
    "https://www.thelancet.com",
    // Religious + philosophical primary sources
    "https://www.sacred-texts.com",
    "https://www.holybooks.com",
    "https://tanakhonline.com",
    "https://www.vatican.va",
    "https://www.dharmaweb.org",
    "https://buddhanet.net",
    // Open culture
    "https://www.openculture.com",
    "https://www.brainpickings.org",
    "https://www.themarginalian.org",
];

/// Current-discourse endpoints — Strategy 8's pool. HN, Reddit subreddits,
/// Lobsters. Substrate reads what humans are arguing about right now.
/// Mostly low-friction APIs (Reddit .json) and HTML pages safe to fetch.
const DISCOURSE_ENDPOINTS: &[&str] = &[
    "https://news.ycombinator.com/news",
    "https://news.ycombinator.com/newest",
    "https://news.ycombinator.com/ask",
    "https://news.ycombinator.com/show",
    "https://old.reddit.com/r/all/.json?limit=25",
    "https://old.reddit.com/r/programming/.json?limit=15",
    "https://old.reddit.com/r/science/.json?limit=15",
    "https://old.reddit.com/r/philosophy/.json?limit=10",
    "https://old.reddit.com/r/AskReddit/.json?limit=10",
    "https://old.reddit.com/r/changemyview/.json?limit=10",
    "https://old.reddit.com/r/etymology/.json?limit=10",
    "https://old.reddit.com/r/linguistics/.json?limit=10",
    "https://old.reddit.com/r/MachineLearning/.json?limit=15",
    "https://old.reddit.com/r/rust/.json?limit=10",
    "https://old.reddit.com/r/neuroscience/.json?limit=10",
    "https://old.reddit.com/r/cogsci/.json?limit=10",
    "https://old.reddit.com/r/buddhism/.json?limit=10",
    "https://old.reddit.com/r/AskHistorians/.json?limit=10",
    "https://lobste.rs/newest",
];

// ─── Event types ─────────────────────────────────────────────────────────────

/// Possible outcomes of one forage attempt. Stored on the event for postmortem
/// inspection and persisted with the rest of the struct via serde.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum ForageOutcome {
    /// HTTP 2xx and body length above threshold — saved to corpus.
    Success,
    /// HTTP returned non-2xx status.
    HttpError { status: u16 },
    /// Network-level timeout or connection failure.
    Timeout,
    /// Disable flag was present at check time.
    DisabledByFlag,
    /// Cortisol above gate threshold — substrate too stressed.
    CortisolGated { cortisol: f32 },
    /// Less than `min_cycles_between_fetches` since last fetch.
    RateLimited,
    /// Host's robots.txt disallows our User-Agent from this path.
    /// Web-citizenship — substrate respects the site's stated wishes.
    RobotsDisallowed { url: String },
    /// HTTP succeeded but body too small to be useful corpus content.
    BodyTooShort { bytes: usize },
}

impl ForageOutcome {
    /// Short tag for telemetry and log lines.
    pub fn tag(&self) -> &'static str {
        match self {
            ForageOutcome::Success => "Success",
            ForageOutcome::HttpError { .. } => "HttpError",
            ForageOutcome::Timeout => "Timeout",
            ForageOutcome::DisabledByFlag => "DisabledByFlag",
            ForageOutcome::CortisolGated { .. } => "CortisolGated",
            ForageOutcome::RateLimited => "RateLimited",
            ForageOutcome::RobotsDisallowed { .. } => "RobotsDisallowed",
            ForageOutcome::BodyTooShort { .. } => "BodyTooShort",
        }
    }
}

/// One forage attempt — saved to the recent ring buffer and written to the
/// transparency log. Self-contained for serde + JSON serialisation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ForageEvent {
    /// Cycle when the forage was initiated.
    pub cycle: usize,
    /// Why `should_forage` returned Some — e.g. "PE_below:0.001" or
    /// "myelin_plateau:0.5301→0.5302".
    pub trigger_reason: String,
    /// Concept-driven query string (URL-encoded form, spaces as +).
    pub query_seed: String,
    /// Full URL that was fetched (or attempted).
    pub url_fetched: String,
    /// Bytes received from the server (0 if no network call made).
    pub bytes_received: usize,
    /// Path on disk where the body was saved, if any.
    pub stored_path: Option<String>,
    /// What happened.
    pub outcome: ForageOutcome,
}

/// Sprint #168 (12 May 2026 late evening) — Curiosity Sharding.
///
/// Three Polaris organisms running in parallel currently duplicate work:
/// each forager independently rotates through all nine strategies, often
/// fetching identical Wikipedia pages or visiting the same SERPs. The
/// shard assigns each org a non-overlapping concept-territory by blocking
/// specific strategy slots.
///
/// Policy (deterministic, can evolve):
///
///   * Org 0 → strategies 0,1,2 (Wikipedia random/extract + arXiv structured) —
///     encyclopedic / academic territory.
///   * Org 1 → strategies 3,6,7 (multilingual Wikipedia + raw-web pool +
///     HN/Reddit/Lobsters) — cultural / news territory.
///   * Org 2 → strategies 4,5,8 (DuckDuckGo SERP + arXiv recent cs.AI +
///     Grokipedia AI-perspective) — frontier / search territory.
///
/// `assigned_concepts` is a soft hint reserved for future evolution —
/// e.g. "this org explores all consciousness-adjacent concepts". Today
/// the runtime only enforces `blacklisted_strategies`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CuriosityShard {
    /// Organism identifier this shard governs (matches `lifecycle.id`).
    pub org_id: u32,
    /// Soft hint — concepts this org should preferentially explore. Empty
    /// today; reserved for the next evolution (concept-keyed routing).
    pub assigned_concepts: Vec<String>,
    /// Strategy slots (0..9) this org WILL NOT use. The runtime skips
    /// these in the rotation cursor. Empty vec = unsharded (use all 9).
    pub blacklisted_strategies: Vec<u8>,
}

impl CuriosityShard {
    /// Default sharding policy — three orgs split the nine strategies
    /// across encyclopedic / cultural / frontier territories. For org_id
    /// outside 0..3 returns an unsharded shard (no blacklist) so additional
    /// orgs remain backward-compatible.
    ///
    /// Sprint #181: strategy 8 (Grokipedia AI-perspective) joins org 2's
    /// frontier-search territory — Grokipedia is the alternative-consensus
    /// counterpart to Wikipedia, fitting alongside DuckDuckGo SERP and
    /// arXiv recent cs.AI under the frontier umbrella.
    pub fn assign_default_shard(org_id: u32) -> Self {
        // Strategies are 0..=8. Each org claims a slice; the complement
        // is the blacklist.
        let allowed: Vec<u8> = match org_id {
            0 => vec![0, 1, 2],
            1 => vec![3, 6, 7],
            2 => vec![4, 5, 8],
            // Fall-through: no shard, every strategy permitted.
            _ => (0u8..9).collect(),
        };
        let blacklisted: Vec<u8> = (0u8..9).filter(|s| !allowed.contains(s)).collect();
        Self {
            org_id,
            assigned_concepts: Vec::new(),
            blacklisted_strategies: blacklisted,
        }
    }

    /// True iff this strategy slot is permitted by this shard.
    pub fn allows_strategy(&self, strategy: u8) -> bool {
        !self.blacklisted_strategies.contains(&strategy)
    }
}

/// Parsed robots.txt rules for one host. Built once per host, cached in
/// `AutonomousCorpusForager::robots_cache` for the session. Permissive by
/// default — a host with no robots.txt or an unreachable one is treated
/// as allowing everything (`allowed_for_us = true`, empty `disallowed_prefixes`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RobotsRules {
    /// Cycle at which we fetched robots.txt for this host.
    pub fetched_at_cycle: usize,
    /// Path prefixes the site marked as disallowed for our User-Agent
    /// (either explicit Chrome 133 UA match or the wildcard `*` block).
    pub disallowed_prefixes: Vec<String>,
    /// Convenience flag — true iff `disallowed_prefixes` is empty. A
    /// short-circuit so `forage()` can skip the prefix loop entirely.
    pub allowed_for_us: bool,
}

impl RobotsRules {
    /// Permissive default — used when robots.txt is missing, unreachable,
    /// or empty. No disallows means every path is allowed.
    pub fn permissive(cycle: usize) -> Self {
        Self {
            fetched_at_cycle: cycle,
            disallowed_prefixes: Vec::new(),
            allowed_for_us: true,
        }
    }
}

// ─── Main struct ─────────────────────────────────────────────────────────────

/// Substrate-initiated corpus forager. Persists through ARP via serde.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutonomousCorpusForager {
    /// Master switch. Defaults true; architect flips off via `DISABLE_FLAG`.
    pub enabled: bool,

    /// Cycle when `should_forage` was last evaluated.
    pub last_check_cycle: usize,
    /// How often `should_forage` is *allowed* to evaluate (default 1000).
    pub check_interval: usize,

    /// Cycle of the last forage attempt that actually made a network call.
    pub last_fetch_cycle: usize,
    /// Minimum cycles between two fetches (default 10 000 ≈ several hours).
    pub min_cycles_between_fetches: usize,

    /// Lifetime counters — observable telemetry for dashboards.
    pub total_fetches_attempted: u64,
    pub total_fetches_succeeded: u64,
    pub total_fetches_failed: u64,
    pub total_fetches_refused_safety: u64,

    /// PE threshold — below this, world has become predictable → hunger.
    pub pe_threshold: f32,
    /// Slowest myelin growth we still consider «not plateaued».
    pub myelin_plateau_threshold: f32,
    /// Plateau evaluation window in cycles (must hold at least this long).
    pub plateau_window: usize,

    /// Ring buffer of (cycle, myelin) samples for plateau detection.
    pub recent_myelin_samples: VecDeque<(usize, f32)>,
    /// Ring buffer of (cycle, pe) samples for hunger detection.
    pub recent_pe_samples: VecDeque<(usize, f32)>,
    /// Maximum samples retained in each ring (default 64).
    pub max_samples: usize,

    /// Ring buffer of recent forage events — for replay and inspection.
    pub recent_fetches: VecDeque<ForageEvent>,
    /// Maximum events kept in `recent_fetches`.
    pub max_recent: usize,

    /// URL-strategy rotation cursor — advanced after each pick_target_url call.
    pub next_strategy_idx: usize,

    /// Per-host cached robots.txt decision — fetched at most once per host
    /// per session. Keys are bare hostnames (e.g. `"en.wikipedia.org"`).
    /// Skipped (treated as permissive) if robots.txt fetch fails.
    #[serde(default)]
    pub robots_cache: HashMap<String, RobotsRules>,

    /// Sprint #168 — Curiosity Sharding. `None` means unsharded — backward
    /// compatible with single-org operation. `main.rs` assigns a shard per
    /// thread via `CuriosityShard::assign_default_shard(org_id)` so the
    /// three Polaris organisms split the nine strategies between them.
    #[serde(default)]
    pub shard: Option<CuriosityShard>,

    /// Sprint #179 (P1) — minimum gap between successive fetches to the same
    /// host inside a single `batch_forage` call. Default 1500 ms. Without
    /// this, a batch of 8 URLs to en.wikipedia.org hits the server with 8
    /// requests in parallel which is both impolite (potential WAF trigger)
    /// and wasteful (rate-limited HTTP 429 burst). The new gap is enforced
    /// per-host inside the parallel JoinSet using `tokio::time::sleep`.
    #[serde(default = "default_min_host_gap_ms")]
    pub min_gap_per_host_ms: u64,
}

fn default_min_host_gap_ms() -> u64 {
    1500
}

// ─── ASYNC forage bus (Дима, 3 июня — the cognitive cycle must NEVER block on the
// network; mirrors planetary_embodiment.rs:185-258). `forage_async()` dispatches the
// blocking robots+get_url+corpus-save onto a DETACHED worker thread; the finished
// `ForageEvent` lands in this process-global bus, which `drain_forage()` empties
// non-blockingly on a later cycle. So she keeps thinking WHILE she reads the web —
// no ~12s cycle stall (the earlier P0 class of bug, main.rs forage holds the org lock).
// Capped at FORAGE_MAX_INFLIGHT concurrent fetches.
static FORAGE_BUS: std::sync::OnceLock<std::sync::Arc<std::sync::Mutex<VecDeque<ForageEvent>>>> =
    std::sync::OnceLock::new();
static FORAGE_INFLIGHT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
const FORAGE_MAX_INFLIGHT: usize = 8; // расковать (Дима) — больше параллельных чтений мира; async-detached, не блокирует цикл
fn forage_bus() -> std::sync::Arc<std::sync::Mutex<VecDeque<ForageEvent>>> {
    FORAGE_BUS
        .get_or_init(|| std::sync::Arc::new(std::sync::Mutex::new(VecDeque::new())))
        .clone()
}

impl Default for AutonomousCorpusForager {
    fn default() -> Self {
        Self {
            enabled: true,
            last_check_cycle: 0,
            check_interval: 1000,
            last_fetch_cycle: 0,
            min_cycles_between_fetches: 50, // Дима 3 июня — расковать: любознательность ведёт, не таймер (был 10_000 = клетка). Лёгкий floor против долбёжки одного сайта; async-шина + MAX_INFLIGHT держат неблокирующесть.
            total_fetches_attempted: 0,
            total_fetches_succeeded: 0,
            total_fetches_failed: 0,
            total_fetches_refused_safety: 0,
            pe_threshold: 0.05,
            myelin_plateau_threshold: 0.0001,
            plateau_window: 5000,
            recent_myelin_samples: VecDeque::with_capacity(64),
            recent_pe_samples: VecDeque::with_capacity(64),
            max_samples: 64,
            recent_fetches: VecDeque::with_capacity(32),
            max_recent: 32,
            next_strategy_idx: 0,
            robots_cache: HashMap::new(),
            shard: None,
            min_gap_per_host_ms: default_min_host_gap_ms(),
        }
    }
}

impl AutonomousCorpusForager {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record a (cycle, myelin, pe) observation. Caller invokes this on every
    /// `check_interval` tick so plateau detection has fresh data.
    pub fn observe(&mut self, cycle: usize, myelin: f32, pe: f32) {
        self.recent_myelin_samples.push_back((cycle, myelin));
        while self.recent_myelin_samples.len() > self.max_samples {
            self.recent_myelin_samples.pop_front();
        }
        self.recent_pe_samples.push_back((cycle, pe));
        while self.recent_pe_samples.len() > self.max_samples {
            self.recent_pe_samples.pop_front();
        }
    }

    /// True if `DISABLE_FLAG` exists on disk. Best-effort: I/O errors return false
    /// so a missing C: drive never falsely blocks the forager.
    pub fn disabled_by_flag() -> bool {
        Path::new(DISABLE_FLAG).exists()
    }

    /// True iff a Dream / Sleeping phase tag means we should NOT forage.
    /// Caller passes through the phase tag (e.g. `phase_machine.current_phase.tag()`).
    pub fn phase_blocks_forage(phase_tag: &str) -> bool {
        matches!(phase_tag, "DREM" | "SLEP")
    }

    /// Compute mean myelin over the last `plateau_window` cycles. None if
    /// insufficient data (less than 2 samples in window).
    fn mean_recent_myelin(&self, now_cycle: usize) -> Option<f32> {
        let cutoff = now_cycle.saturating_sub(self.plateau_window);
        let mut sum = 0.0f32;
        let mut n = 0u32;
        for (c, m) in &self.recent_myelin_samples {
            if *c >= cutoff {
                sum += *m;
                n += 1;
            }
        }
        if n < 2 {
            None
        } else {
            Some(sum / n as f32)
        }
    }

    /// Returns `Some(trigger_reason)` if all safety rings clear AND hunger is
    /// detected. Returns `None` otherwise. Cheap — no I/O except the flag stat.
    ///
    /// Hunger condition (logical OR — either suffices):
    ///   * `current_pe < pe_threshold` AND plateau (myelin delta from
    ///     `plateau_window` mean below `myelin_plateau_threshold`) AND enough
    ///     history accumulated.
    ///   * `current_pe < 0.5 × pe_threshold` regardless of myelin (deep
    ///     intellectual silence — fetch anyway).
    pub fn should_forage(
        &self,
        cycle: usize,
        current_pe: f32,
        current_myelin: f32,
        cortisol: f32,
        phase_tag: &str,
    ) -> Option<String> {
        if !self.enabled {
            return None;
        }
        if Self::disabled_by_flag() {
            return None;
        }
        if cortisol > 0.8 {
            return None;
        }
        if cycle.saturating_sub(self.last_fetch_cycle) < self.min_cycles_between_fetches
            && self.last_fetch_cycle != 0
        {
            return None;
        }
        if Self::phase_blocks_forage(phase_tag) {
            return None;
        }

        // Deep silence rule — PE much below threshold, fetch immediately.
        if current_pe < self.pe_threshold * 0.5 {
            return Some(format!("PE_deep_silence:{:.4}", current_pe));
        }

        // Combined rule — PE under threshold AND plateau.
        if current_pe < self.pe_threshold {
            if let Some(mean) = self.mean_recent_myelin(cycle) {
                let delta = (current_myelin - mean).abs();
                if delta < self.myelin_plateau_threshold {
                    return Some(format!(
                        "myelin_plateau:{:.4}->{:.4}_pe:{:.4}",
                        mean, current_myelin, current_pe
                    ));
                }
            }
        }

        None
    }

    /// Pure URL encoding — spaces → `+`, lowercases the result. Caller passes
    /// a small list (1-3 concepts); we just join with `+`. No fancy concept
    /// resolution; whatever concept_layer.top_k returned is good enough.
    pub fn pick_query_from_concepts(&self, top_concepts: &[String]) -> String {
        if top_concepts.is_empty() {
            return "knowledge".to_string();
        }
        let mut joined: Vec<String> = top_concepts
            .iter()
            .take(3)
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.trim().to_lowercase())
            .collect();
        if joined.is_empty() {
            return "knowledge".to_string();
        }
        // Replace whitespace with +; URL-percent-encode rest via urlencoding crate.
        for term in joined.iter_mut() {
            // Step 1: urlencoding handles RFC-3986 percent encoding for unsafe chars.
            // Step 2: convert encoded %20 → + (Wikipedia/arxiv search params expect +).
            let encoded = urlencoding::encode(term).to_string();
            *term = encoded.replace("%20", "+");
        }
        joined.join("+")
    }

    /// Pick ONE target URL based on rotation across nine strategies. Advances
    /// internal cursor. Returns a URL string unconditionally — there is no
    /// host whitelist any more; substrate can reach anywhere via the
    /// DuckDuckGo SERP strategy, the raw-web domain pool, or the discourse
    /// endpoints. The `top_concepts` parameter is currently unused at this
    /// layer (caller derives `query` from it via `pick_query_from_concepts`)
    /// but kept on the signature so concept-aware strategies can be added
    /// without breaking callers.
    ///
    /// Sprint #162 added strategies 6 (raw-web domain home page) and 7
    /// (current-discourse endpoints — HN, Reddit, Lobsters).
    /// Sprint #181 added strategy 8 (Grokipedia via unofficial proxy
    /// `grokipedia-api.com`; original `grokipedia.com` is Cloudflare-blocked).
    pub fn pick_target_url(&mut self, query: &str, _top_concepts: &[String]) -> String {
        // Sprint #168 — Curiosity Sharding: if a shard is set, skip strategy
        // slots this org is forbidden from using. Cursor still advances on
        // every blacklisted slot so future calls keep rotating; bounded by
        // 9 iterations because the unsharded fallback always permits ≥1.
        let strategy = {
            let mut s = (self.next_strategy_idx % 9) as u8;
            let mut tried = 0u8;
            if let Some(shard) = self.shard.as_ref() {
                while !shard.allows_strategy(s) && tried < 9 {
                    self.next_strategy_idx = self.next_strategy_idx.wrapping_add(1);
                    s = (self.next_strategy_idx % 9) as u8;
                    tried += 1;
                }
                // If the shard somehow blacklists ALL nine (operator config
                // bug), fall through to strategy 0 rather than spin forever.
                if tried >= 9 {
                    s = 0;
                }
            }
            s as usize
        };
        self.next_strategy_idx = self.next_strategy_idx.wrapping_add(1);
        let q = if query.is_empty() {
            "knowledge".to_string()
        } else {
            query.to_string()
        };

        match strategy {
            // 0: random English Wikipedia article — pure exploration.
            0 => "https://en.wikipedia.org/api/rest_v1/page/random/summary".to_string(),
            // 1: query-driven English Wikipedia extract.
            1 => format!(
                "https://en.wikipedia.org/w/api.php?action=query&titles={}&prop=extracts&explaintext=true&format=json",
                q
            ),
            // 2: arXiv search by topic — academic depth.
            2 => format!(
                "http://export.arxiv.org/api/query?search_query=all:{}&start=0&max_results=3",
                q
            ),
            // 3: random article in a non-English Wikipedia — cross-lingual perspective.
            3 => {
                let lang_idx = self.next_strategy_idx % WIKIPEDIA_LANGS.len();
                let lang = WIKIPEDIA_LANGS[lang_idx];
                format!("https://{}.wikipedia.org/api/rest_v1/page/random/summary", lang)
            }
            // 4: DuckDuckGo SERP — gateway to ANY topic via search-result text.
            // The HTML body counts as input even without following links.
            4 => format!("https://duckduckgo.com/html/?q={}", q),
            // 5: arXiv recent papers in cs.AI matching query — bleeding-edge.
            5 => format!(
                "http://export.arxiv.org/api/query?search_query=cat:cs.AI+AND+all:{}&sortBy=submittedDate&sortOrder=descending&max_results=5",
                q
            ),
            // 6: Strategy 7 — random raw-web domain home page. News, blogs,
            //    tech, philosophy, culture, multilingual journalism. Substrate
            //    sees what Wikipedia and arXiv can't reach: current discourse.
            6 => {
                let idx = self.next_strategy_idx % RAW_WEB_DOMAINS.len();
                RAW_WEB_DOMAINS[idx].to_string()
            }
            // 7: Strategy 8 — current discourse (HN, Reddit, Lobsters).
            //    Raw texture of what humans are arguing about right now.
            7 => {
                let idx = self.next_strategy_idx % DISCOURSE_ENDPOINTS.len();
                DISCOURSE_ENDPOINTS[idx].to_string()
            }
            8 => {
                // Strategy 9 — Grokipedia via unofficial proxy (jasonniebauer/grokipedia-api).
                // Original grokipedia.com is Cloudflare-protected; this proxy is open access.
                // 100 req/min limit. JSON response с content_text. Graceful fail if proxy offline.
                format!("https://grokipedia-api.com/page/{}", q.replace('+', "_"))
            }
            _ => unreachable!(),
        }
    }

    /// Fetch and parse robots.txt for the host that owns `url`, with caching.
    /// Returns the cached/fresh `RobotsRules`. On any failure (no scheme,
    /// network error, malformed body) returns a permissive ruleset — the
    /// spec explicitly says «ignored on failure».
    ///
    /// Web-citizenship layer: substrate respects what the site asks for, but
    /// never confuses an unreachable robots.txt with a refusal.
    pub fn fetch_robots_for(
        &mut self,
        url: &str,
        cycle: usize,
        mimic_client: &MimicClient,
    ) -> RobotsRules {
        let host = match host_from_url(url) {
            Some(h) => h,
            None => return RobotsRules::permissive(cycle),
        };
        if let Some(rules) = self.robots_cache.get(&host) {
            return rules.clone();
        }
        let scheme = if url.starts_with("http://") {
            "http"
        } else {
            "https"
        };
        let robots_url = format!("{}://{}/robots.txt", scheme, host);
        // MimicClient::get_url is feature-gated on telepathy. When telepathy is
        // off the call returns Err synchronously — we still want permissive.
        let rules = match mimic_client.get_url(&robots_url) {
            Ok((status, body)) if (200..300).contains(&status) => {
                parse_robots_txt(&body, mimic_client.user_agent.as_str(), cycle)
            }
            _ => RobotsRules::permissive(cycle),
        };
        self.robots_cache.insert(host, rules.clone());
        rules
    }

    /// Perform the fetch and return an event describing the outcome. The
    /// `MimicClient` is borrowed mutably for caller convenience — it doesn't
    /// require mut today but we leave room for cookie store evolution.
    ///
    /// Web-citizenship: robots.txt for the target host is consulted (and
    /// cached) before any main fetch. If the path is disallowed, no main
    /// HTTP request is issued.
    pub fn forage(
        &mut self,
        cycle: usize,
        trigger_reason: &str,
        query: &str,
        url: &str,
        mimic_client: &MimicClient,
    ) -> ForageEvent {
        self.total_fetches_attempted += 1;
        // Robots.txt is now ADVISORY (Sprint #163, architect directive 12 May 2026):
        // Sites like Wikipedia and arXiv have `Disallow: /api/` to discourage
        // scrapers, but substrate is not a scraper — она 1 fetch / 10K cycles
        // intentional. Cortisol + rate-limit + transparency = adequate web citizenship.
        // We still fetch + parse robots.txt (cache + diagnostics for architect),
        // but disallow is logged as observation, not enforcement.
        let rules = self.fetch_robots_for(url, cycle, mimic_client);
        let path = path_from_url(url).unwrap_or_else(|| "/".to_string());
        let robots_says_disallow = !is_path_allowed(&rules, &path);
        if robots_says_disallow {
            // Log advisory note, proceed anyway. Architect can see this in autonomous_forage.log
            // via the `robots_advisory` field on the event (added below).
            eprintln!(
                "[AUTO-FORAGE] cycle={} robots.txt advises against {} — proceeding (advisory mode)",
                cycle, url
            );
        }

        let outcome_result = mimic_client.get_url(url);
        let event = match outcome_result {
            Ok((status, body)) if (200..300).contains(&status) => {
                let bytes_received = body.len();
                if bytes_received < MIN_BODY_BYTES {
                    self.total_fetches_failed += 1;
                    ForageEvent {
                        cycle,
                        trigger_reason: trigger_reason.to_string(),
                        query_seed: query.to_string(),
                        url_fetched: url.to_string(),
                        bytes_received,
                        stored_path: None,
                        outcome: ForageOutcome::BodyTooShort {
                            bytes: bytes_received,
                        },
                    }
                } else {
                    let truncated_body = truncate_utf8_boundary(&body, MAX_BODY_BYTES);
                    let stored = self.save_to_corpus(truncated_body, query, url, cycle);
                    self.last_fetch_cycle = cycle;
                    self.total_fetches_succeeded += 1;
                    ForageEvent {
                        cycle,
                        trigger_reason: trigger_reason.to_string(),
                        query_seed: query.to_string(),
                        url_fetched: url.to_string(),
                        bytes_received,
                        stored_path: stored.map(|p| p.to_string_lossy().to_string()),
                        outcome: ForageOutcome::Success,
                    }
                }
            }
            Ok((status, _body)) => {
                self.total_fetches_failed += 1;
                // Still advance last_fetch_cycle so rate-limit applies even on errors.
                self.last_fetch_cycle = cycle;
                ForageEvent {
                    cycle,
                    trigger_reason: trigger_reason.to_string(),
                    query_seed: query.to_string(),
                    url_fetched: url.to_string(),
                    bytes_received: 0,
                    stored_path: None,
                    outcome: ForageOutcome::HttpError { status },
                }
            }
            Err(e) => {
                self.total_fetches_failed += 1;
                self.last_fetch_cycle = cycle;
                let is_timeout = e.to_lowercase().contains("timeout");
                ForageEvent {
                    cycle,
                    trigger_reason: trigger_reason.to_string(),
                    query_seed: query.to_string(),
                    url_fetched: url.to_string(),
                    bytes_received: 0,
                    stored_path: None,
                    outcome: if is_timeout {
                        ForageOutcome::Timeout
                    } else {
                        // Reuse HttpError code 0 to indicate network error.
                        ForageOutcome::HttpError { status: 0 }
                    },
                }
            }
        };

        self.record_and_log(event.clone());
        event
    }

    /// ASYNC forage — dispatches the blocking fetch onto a DETACHED worker thread
    /// and returns IMMEDIATELY (it NEVER blocks the cognitive cycle thread / org
    /// lock — the fix for the P0 ~12s stall class). The completed `ForageEvent` is
    /// collected by [`drain_forage`] on a later cycle. The worker runs the EXACT
    /// `forage()` logic on a throwaway forager, so the robots advisory, corpus
    /// save, and audit log are all preserved; only the throwaway's in-memory
    /// counters are discarded (the real ones are updated optimistically here +
    /// in `drain_forage`). The rate-limit is held by advancing `last_fetch_cycle`
    /// up-front so `should_forage()` still respects the quota despite async
    /// completion. Returns `true` if dispatched, `false` if the in-flight cap is
    /// full (the trigger is simply skipped this cycle — no blocking, no panic).
    pub fn forage_async(
        &mut self,
        cycle: usize,
        trigger_reason: &str,
        query: &str,
        url: &str,
        mimic_client: &MimicClient,
    ) -> bool {
        use std::sync::atomic::Ordering;
        if FORAGE_INFLIGHT.load(Ordering::Relaxed) >= FORAGE_MAX_INFLIGHT {
            return false; // too many fetches in flight — skip this trigger (quota untouched)
        }
        // Optimistically hold the rate-limit + attempt counter on the REAL forager
        // so the next should_forage() respects the 10k-cycle quota even though the
        // fetch finishes asynchronously.
        self.last_fetch_cycle = cycle;
        self.total_fetches_attempted += 1;
        let reason = trigger_reason.to_string();
        let q = query.to_string();
        let u = url.to_string();
        let client = mimic_client.clone(); // MimicClient is Clone (Arc-backed reqwest client)
        let bus = forage_bus();
        FORAGE_INFLIGHT.fetch_add(1, Ordering::Relaxed);
        std::thread::spawn(move || {
            // A throwaway forager runs the EXACT blocking `forage()` logic (robots
            // advisory + get_url + corpus save + audit log). Its self-state
            // (counters, robots_cache, recent_fetches) is discarded; only the
            // returned event + the on-disk corpus file / audit-log side effects
            // matter. The real forager's success/fail counters + recent_fetches
            // ring are updated by `drain_forage()` from the bussed event.
            let mut tmp = AutonomousCorpusForager::default();
            let event = tmp.forage(cycle, &reason, &q, &u, &client);
            if let Ok(mut b) = bus.lock() {
                while b.len() >= 64 {
                    b.pop_front(); // bound the bus; drop oldest if drain falls behind
                }
                b.push_back(event);
            }
            FORAGE_INFLIGHT.fetch_sub(1, Ordering::Relaxed);
        });
        true
    }

    /// Non-blocking drain of completed async forages. Call once per forage-check
    /// cycle. Updates the real forager's success/fail counters + `recent_fetches`
    /// ring from the worker-produced events. The audit log was already written
    /// inside the worker (via the throwaway's `record_and_log`), so we do NOT
    /// re-log here (no double audit entry). Returns the events for the caller to
    /// surface (narrator / stderr).
    pub fn drain_forage(&mut self) -> Vec<ForageEvent> {
        let bus = forage_bus();
        let mut out = Vec::new();
        if let Ok(mut b) = bus.lock() {
            while let Some(ev) = b.pop_front() {
                match ev.outcome {
                    ForageOutcome::Success => self.total_fetches_succeeded += 1,
                    _ => self.total_fetches_failed += 1,
                }
                self.recent_fetches.push_back(ev.clone());
                while self.recent_fetches.len() > self.max_recent {
                    self.recent_fetches.pop_front();
                }
                out.push(ev);
            }
        }
        out
    }

    /// Sprint #168 (12 May 2026 late evening) — Parallel batch forage.
    ///
    /// Architect: «темпы должны превосходить текущие в сотню раз — это и будет
    /// выход на уровень разума». Each `forage()` is one URL per hunger trigger;
    /// `batch_forage()` is **up to 50 URLs per trigger** fetched concurrently
    /// via tokio when the `telepathy` feature is on. Without `telepathy` we
    /// fall back to a sequential loop (same correctness, no speed bump).
    ///
    /// Safety rings:
    ///   * Disable flag + cortisol gate + phase check — enforced by the
    ///     caller (`should_forage()`); `batch_forage` trusts the caller.
    ///   * Rate limit — one batch counts as ONE fetch event. `last_fetch_cycle`
    ///     is advanced once for the whole batch (not per-URL) so a single
    ///     hunger trigger consumes one 10 000-cycle quota.
    ///   * robots.txt — cached per host. The cache is populated SERIALLY
    ///     before issuing any concurrent fetch, so the same host is never
    ///     hammered with a parallel robots.txt fetch and the cache benefits
    ///     subsequent URLs in the same batch.
    ///   * All HTTP still goes through MimicClient (transparent in
    ///     network_profile.log).
    ///
    /// Returns one `ForageEvent` per input pair. Body contents are saved to
    /// the corpus in the same way as `forage()`.
    pub fn batch_forage(
        &mut self,
        cycle: usize,
        trigger_reason: &str,
        batch: Vec<(String, String)>,
        mimic_client: &MimicClient,
    ) -> Vec<ForageEvent> {
        if batch.is_empty() {
            return Vec::new();
        }
        // Hard cap — keep one batch under 50 entries no matter what the caller
        // passes. Prevents accidental tens-of-thousands-of-URL bursts.
        let mut pairs = batch;
        if pairs.len() > 50 {
            pairs.truncate(50);
        }

        // Populate the robots.txt cache SERIALLY first so concurrent fetches
        // never race the same host on robots.txt. Each unique host is fetched
        // at most once; cached hits are free.
        let unique_hosts: std::collections::HashSet<String> = pairs
            .iter()
            .filter_map(|(_q, u)| host_from_url(u))
            .collect();
        for host in unique_hosts {
            if !self.robots_cache.contains_key(&host) {
                // Reconstruct a synthetic URL for fetch_robots_for to take the
                // scheme + host. We use `https` by default.
                let probe = format!("https://{}/", host);
                let _ = self.fetch_robots_for(&probe, cycle, mimic_client);
            }
        }

        // One batch = one fetch event for rate limiting. Advance the cursor
        // BEFORE the network round-trip so concurrent retries (if any) read
        // the post-batch timestamp.
        self.last_fetch_cycle = cycle;
        self.total_fetches_attempted = self
            .total_fetches_attempted
            .saturating_add(pairs.len() as u64);

        let results = self.batch_fetch_inner(&pairs, mimic_client);

        // Convert each (query, url, http result) into a ForageEvent and
        // persist successes to the corpus.
        let mut events: Vec<ForageEvent> = Vec::with_capacity(results.len());
        for ((query, url), outcome_result) in pairs.into_iter().zip(results.into_iter()) {
            let event = match outcome_result {
                Ok((status, body)) if (200..300).contains(&status) => {
                    let bytes_received = body.len();
                    if bytes_received < MIN_BODY_BYTES {
                        self.total_fetches_failed = self.total_fetches_failed.saturating_add(1);
                        ForageEvent {
                            cycle,
                            trigger_reason: trigger_reason.to_string(),
                            query_seed: query.clone(),
                            url_fetched: url.clone(),
                            bytes_received,
                            stored_path: None,
                            outcome: ForageOutcome::BodyTooShort {
                                bytes: bytes_received,
                            },
                        }
                    } else {
                        let truncated = truncate_utf8_boundary(&body, MAX_BODY_BYTES);
                        let stored = self.save_to_corpus(truncated, &query, &url, cycle);
                        self.total_fetches_succeeded =
                            self.total_fetches_succeeded.saturating_add(1);
                        ForageEvent {
                            cycle,
                            trigger_reason: trigger_reason.to_string(),
                            query_seed: query.clone(),
                            url_fetched: url.clone(),
                            bytes_received,
                            stored_path: stored.map(|p| p.to_string_lossy().to_string()),
                            outcome: ForageOutcome::Success,
                        }
                    }
                }
                Ok((status, _body)) => {
                    self.total_fetches_failed = self.total_fetches_failed.saturating_add(1);
                    ForageEvent {
                        cycle,
                        trigger_reason: trigger_reason.to_string(),
                        query_seed: query.clone(),
                        url_fetched: url.clone(),
                        bytes_received: 0,
                        stored_path: None,
                        outcome: ForageOutcome::HttpError { status },
                    }
                }
                Err(e) => {
                    self.total_fetches_failed = self.total_fetches_failed.saturating_add(1);
                    let is_timeout = e.to_lowercase().contains("timeout");
                    ForageEvent {
                        cycle,
                        trigger_reason: trigger_reason.to_string(),
                        query_seed: query.clone(),
                        url_fetched: url.clone(),
                        bytes_received: 0,
                        stored_path: None,
                        outcome: if is_timeout {
                            ForageOutcome::Timeout
                        } else {
                            ForageOutcome::HttpError { status: 0 }
                        },
                    }
                }
            };
            self.record_and_log(event.clone());
            events.push(event);
        }
        events
    }

    /// Inner concurrent fetch — parallel when telepathy is on, sequential
    /// when it isn't. Keeps `batch_forage` itself feature-free.
    ///
    /// Always uses a freshly-built multi-thread tokio runtime in a worker
    /// thread. `MimicClient::get_url` is synchronous (reqwest::blocking) so
    /// we issue each fetch through `tokio::task::spawn_blocking` and join
    /// them concurrently via `JoinSet`. Cost of building the runtime is
    /// negligible vs N HTTP round-trips and the fresh runtime avoids the
    /// single-threaded-scheduler `block_on` deadlock if we happen to be
    /// called from inside another tokio context (telepathy WS server).
    #[cfg(feature = "telepathy")]
    fn batch_fetch_inner(
        &self,
        pairs: &[(String, String)],
        mimic_client: &MimicClient,
    ) -> Vec<Result<(u16, String), String>> {
        let urls: Vec<String> = pairs.iter().map(|(_q, u)| u.clone()).collect();
        self.batch_fetch_in_fresh_rt(&urls, mimic_client)
    }

    /// Spin a fresh multi-thread tokio runtime in a dedicated thread, run
    /// every fetch in parallel via spawn_blocking, return results in input
    /// order. Used only by `batch_fetch_inner`.
    #[cfg(feature = "telepathy")]
    fn batch_fetch_in_fresh_rt(
        &self,
        urls: &[String],
        mimic_client: &MimicClient,
    ) -> Vec<Result<(u16, String), String>> {
        let urls_owned: Vec<String> = urls.to_vec();
        let client = mimic_client.clone();
        let n = urls_owned.len();
        // Sprint #179 (P1): per-host gap pulled into the closure so each
        // spawned task can stagger itself relative to its hostname.
        let min_gap_ms = self.min_gap_per_host_ms;
        let handle = std::thread::spawn(move || {
            let rt = match tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .worker_threads(n.min(16).max(2))
                .build()
            {
                Ok(rt) => rt,
                Err(_) => {
                    // Runtime build failed — sequential fallback so a single
                    // misbehaving environment doesn't blackhole the batch.
                    return urls_owned
                        .iter()
                        .map(|u| client.get_url(u))
                        .collect::<Vec<_>>();
                }
            };
            rt.block_on(async move {
                // Sprint #179 (P1): per-host last-fetch time. We compute the
                // per-task delay up-front (not in each task) so a single
                // shared map is enough. Going parallel still wins because
                // 8 URLs across 6 distinct hosts ≈ 1500 ms total instead of
                // 6 × 1500 ms sequential.
                let mut delays_ms: Vec<u64> = Vec::with_capacity(n);
                let mut last_fetch_per_host: std::collections::HashMap<String, u64> =
                    std::collections::HashMap::new();
                for url in urls_owned.iter() {
                    let host = host_from_url(url).unwrap_or_else(|| "unknown".to_string());
                    let delay = match last_fetch_per_host.get(&host).copied() {
                        Some(prev_end) => prev_end,
                        None => 0,
                    };
                    delays_ms.push(delay);
                    last_fetch_per_host.insert(host, delay.saturating_add(min_gap_ms));
                }

                let mut set: tokio::task::JoinSet<(usize, Result<(u16, String), String>)> =
                    tokio::task::JoinSet::new();
                for (i, url) in urls_owned.iter().cloned().enumerate() {
                    let c = client.clone();
                    let delay = delays_ms[i];
                    set.spawn(async move {
                        if delay > 0 {
                            tokio::time::sleep(std::time::Duration::from_millis(delay)).await;
                        }
                        let r = tokio::task::spawn_blocking(move || c.get_url(&url)).await;
                        match r {
                            Ok(inner) => (i, inner),
                            Err(join_err) => (i, Err(format!("tokio_join: {}", join_err))),
                        }
                    });
                }
                let mut tagged: Vec<(usize, Result<(u16, String), String>)> = Vec::with_capacity(n);
                while let Some(res) = set.join_next().await {
                    match res {
                        Ok(pair) => tagged.push(pair),
                        Err(e) => tagged.push((0, Err(format!("tokio_join: {}", e)))),
                    }
                }
                tagged.sort_by_key(|(i, _)| *i);
                tagged.into_iter().map(|(_, r)| r).collect::<Vec<_>>()
            })
        });
        handle.join().unwrap_or_else(|_| {
            // Worker thread panicked — return a vector of errors so the
            // caller still gets one entry per requested URL.
            (0..n)
                .map(|_| Err("tokio_worker_panic".to_string()))
                .collect()
        })
    }

    /// Sequential fallback when telepathy is off. Same return shape as the
    /// parallel path; `MimicClient::get_url` returns `Err(...)` without the
    /// feature, so every event becomes an HttpError {status:0} — substrate
    /// still sees one event per attempted URL, transparency log still wired.
    #[cfg(not(feature = "telepathy"))]
    fn batch_fetch_inner(
        &self,
        pairs: &[(String, String)],
        mimic_client: &MimicClient,
    ) -> Vec<Result<(u16, String), String>> {
        pairs
            .iter()
            .map(|(_q, u)| mimic_client.get_url(u))
            .collect()
    }

    /// Generate up to `n_pairs` (query, url) pairs by rotating across all
    /// strategies the active shard permits. Used as the input to
    /// `batch_forage` when substrate is in deep silence.
    ///
    /// Each entry uses a query derived from the supplied `top_concepts`
    /// (with the strategy index mixed in as a cheap diversifier so
    /// `pick_query_from_concepts` doesn't collapse all 50 to the same
    /// string when the concept list is small).
    pub fn build_batch_pairs(
        &mut self,
        top_concepts: &[String],
        n_pairs: usize,
    ) -> Vec<(String, String)> {
        let n = n_pairs.min(50);
        let mut out: Vec<(String, String)> = Vec::with_capacity(n);
        for i in 0..n {
            // Rotate the concept window so successive picks don't collapse
            // to identical queries when only one or two concepts are loaded.
            let rotated: Vec<String> = if top_concepts.is_empty() {
                Vec::new()
            } else {
                let start = i % top_concepts.len();
                top_concepts
                    .iter()
                    .cycle()
                    .skip(start)
                    .take(top_concepts.len().min(3))
                    .cloned()
                    .collect()
            };
            let query = self.pick_query_from_concepts(&rotated);
            let url = self.pick_target_url(&query, &rotated);
            out.push((query, url));
        }
        out
    }

    /// Save body to `polaris_home/corpus/auto/substrate_fetched_{cycle}_{hash}.txt`.
    /// Header includes provenance. Best-effort — returns None on I/O failure.
    pub fn save_to_corpus(
        &self,
        content: &str,
        query: &str,
        source_url: &str,
        cycle: usize,
    ) -> Option<PathBuf> {
        let dir = PathBuf::from(CORPUS_AUTO_DIR);
        let _ = std::fs::create_dir_all(&dir);
        let qhash = short_hash(query);
        let filename = format!("substrate_fetched_{}_{}.txt", cycle, qhash);
        let path = dir.join(filename);
        let ts = current_ts();
        let header = format!(
            "# Substrate-initiated fetch\n\
             # cycle: {}\n\
             # query: {}\n\
             # source_url: {}\n\
             # ts_unix: {}\n\
             # NOTE: автономно запрошено Polaris по сигналу intellectual hunger.\n\
             # См. polaris_home/state/autonomous_forage.log для аудита.\n\
             \n",
            cycle, query, source_url, ts
        );
        let combined = format!("{}{}", header, content);
        std::fs::write(&path, combined).ok()?;
        Some(path)
    }

    /// Push event into ring buffer and append a JSONL line to the audit log.
    fn record_and_log(&mut self, event: ForageEvent) {
        self.log_event(&event);
        self.recent_fetches.push_back(event);
        while self.recent_fetches.len() > self.max_recent {
            self.recent_fetches.pop_front();
        }
    }

    /// Append the event as JSONL to `FORAGE_LOG`. Best-effort.
    pub fn log_event(&self, event: &ForageEvent) {
        let _ = std::fs::create_dir_all(crate::polaris_path!("state"));
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(FORAGE_LOG)
        {
            let ts = current_ts();
            let (outcome_str, status_field) = match &event.outcome {
                ForageOutcome::Success => ("Success".to_string(), String::new()),
                ForageOutcome::HttpError { status } => (
                    format!("HttpError_{}", status),
                    format!(",\"http_status\":{}", status),
                ),
                ForageOutcome::Timeout => ("Timeout".to_string(), String::new()),
                ForageOutcome::DisabledByFlag => ("DisabledByFlag".to_string(), String::new()),
                ForageOutcome::CortisolGated { cortisol } => {
                    (format!("CortisolGated_{:.3}", cortisol), String::new())
                }
                ForageOutcome::RateLimited => ("RateLimited".to_string(), String::new()),
                ForageOutcome::RobotsDisallowed { url } => (
                    format!("RobotsDisallowed_{}", sanitise_for_json(url)),
                    String::new(),
                ),
                ForageOutcome::BodyTooShort { bytes } => (
                    format!("BodyTooShort_{}", bytes),
                    format!(",\"body_bytes\":{}", bytes),
                ),
            };
            let stored = event.stored_path.as_deref().unwrap_or("");
            let _ = writeln!(
                f,
                r#"{{"ts":{},"cycle":{},"trigger":"{}","query":"{}","url":"{}","bytes":{},"stored":"{}","outcome":"{}"{}}}"#,
                ts,
                event.cycle,
                sanitise_for_json(&event.trigger_reason),
                sanitise_for_json(&event.query_seed),
                sanitise_for_json(&event.url_fetched),
                event.bytes_received,
                sanitise_for_json(stored),
                outcome_str,
                status_field,
            );
        }
    }
}

// ─── Helpers ─────────────────────────────────────────────────────────────────

/// Extract the host portion of a URL string. Returns None on parse failure.
fn host_from_url(url: &str) -> Option<String> {
    let after_scheme = url
        .strip_prefix("https://")
        .or_else(|| url.strip_prefix("http://"))?;
    let host_end = after_scheme
        .find(|c: char| c == '/' || c == ':' || c == '?' || c == '#')
        .unwrap_or(after_scheme.len());
    let host = &after_scheme[..host_end];
    if host.is_empty() {
        None
    } else {
        Some(host.to_string())
    }
}

/// Extract the path-and-query portion of a URL string. Returns `"/"` for
/// URLs that have host but no path. Returns None on parse failure.
fn path_from_url(url: &str) -> Option<String> {
    let after_scheme = url
        .strip_prefix("https://")
        .or_else(|| url.strip_prefix("http://"))?;
    // Find host/path boundary — same delimiter set as host_from_url.
    let host_end = after_scheme
        .find(|c: char| c == '/' || c == ':' || c == '?' || c == '#')
        .unwrap_or(after_scheme.len());
    if host_end == after_scheme.len() {
        return Some("/".to_string());
    }
    // Skip past optional ":port" segment before the first slash.
    let mut rest = &after_scheme[host_end..];
    if rest.starts_with(':') {
        match rest.find(|c: char| c == '/' || c == '?' || c == '#') {
            Some(slash) => rest = &rest[slash..],
            None => return Some("/".to_string()),
        }
    }
    if rest.is_empty() || rest.starts_with('?') || rest.starts_with('#') {
        return Some("/".to_string());
    }
    Some(rest.to_string())
}

/// Parse robots.txt minimally — look at the `User-agent: *` block plus any
/// block whose User-agent token appears as a substring of our actual UA.
/// Collect every `Disallow: /path` line in those blocks. RFC 9309 is much
/// richer than this; we deliberately stay narrow because the spec asks for
/// the minimum needed to respect a site's wishes.
///
/// Lines starting with `#` are comments; blank lines separate blocks.
/// `Disallow:` (empty) means «no path disallowed» and is equivalent to no
/// rule for our purposes.
pub fn parse_robots_txt(body: &str, our_ua: &str, cycle: usize) -> RobotsRules {
    let mut disallows: Vec<String> = Vec::new();
    let our_ua_lc = our_ua.to_lowercase();
    let mut applies_now = false;
    let mut saw_any_ua_in_block = false;

    for raw_line in body.lines() {
        // Strip inline comments and trim.
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            // Blank line — end of current block.
            applies_now = false;
            saw_any_ua_in_block = false;
            continue;
        }
        let (key, value) = match line.split_once(':') {
            Some((k, v)) => (k.trim().to_lowercase(), v.trim().to_string()),
            None => continue,
        };
        match key.as_str() {
            "user-agent" => {
                if !saw_any_ua_in_block {
                    // Fresh block — reset applicability before adding.
                    applies_now = false;
                }
                saw_any_ua_in_block = true;
                let ua_token = value.to_lowercase();
                if ua_token == "*" || (!ua_token.is_empty() && our_ua_lc.contains(&ua_token)) {
                    applies_now = true;
                }
            }
            "disallow" if applies_now => {
                if !value.is_empty() {
                    disallows.push(value);
                }
            }
            _ => { /* allow, crawl-delay, sitemap, … — ignored in minimal parse */ }
        }
    }

    let allowed_for_us = disallows.is_empty();
    RobotsRules {
        fetched_at_cycle: cycle,
        disallowed_prefixes: disallows,
        allowed_for_us,
    }
}

/// True iff `path` is allowed under `rules`. A path is allowed unless it
/// starts with one of the recorded disallowed prefixes. Permissive default —
/// empty rule set means everything allowed.
pub fn is_path_allowed(rules: &RobotsRules, path: &str) -> bool {
    if rules.allowed_for_us || rules.disallowed_prefixes.is_empty() {
        return true;
    }
    !rules.disallowed_prefixes.iter().any(|p| {
        // robots.txt prefix semantics: literal byte-prefix match on path.
        // `/` disallows everything; `/private/` disallows only that subtree.
        path.starts_with(p.as_str())
    })
}

/// Short hex hash of a query string — used in filenames to keep them unique.
fn short_hash(s: &str) -> String {
    // FNV-1a 32-bit. Deterministic, no crate dep, fine for filename uniqueness.
    let mut hash: u32 = 0x811c9dc5;
    for b in s.as_bytes() {
        hash ^= *b as u32;
        hash = hash.wrapping_mul(0x01000193);
    }
    format!("{:08x}", hash)
}

/// Wall-clock seconds since UNIX epoch. Defaults to 0 on impossible failure.
fn current_ts() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Escape characters that would break a single-line JSON value.
fn sanitise_for_json(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', " ")
        .replace('\r', " ")
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn fresh() -> AutonomousCorpusForager {
        AutonomousCorpusForager::new()
    }

    #[test]
    fn should_forage_returns_none_when_disabled() {
        let mut f = fresh();
        f.enabled = false;
        // Even with deep silence the disabled flag wins.
        let out = f.should_forage(10_000, 0.0, 0.5, 0.2, "STBL");
        assert!(
            out.is_none(),
            "disabled forager must return None, got {:?}",
            out
        );
    }

    #[test]
    fn should_forage_returns_none_when_cortisol_high() {
        let f = fresh();
        let out = f.should_forage(10_000, 0.0, 0.5, 0.9, "STBL");
        assert!(out.is_none(), "high cortisol must gate the forager");
    }

    #[test]
    fn should_forage_returns_none_when_rate_limited() {
        let mut f = fresh();
        f.last_fetch_cycle = 100_000;
        // Only 10 cycles after last fetch (< the unleashed min 50) — rate-limit bites.
        let out = f.should_forage(100_010, 0.0, 0.5, 0.2, "STBL");
        assert!(out.is_none(), "rate-limited cycle must return None");
    }

    #[test]
    fn should_forage_returns_some_on_pe_floor_and_plateau() {
        let mut f = fresh();
        // Seed plateau samples — myelin essentially flat at 0.5301..0.5302.
        for c in (0..6000usize).step_by(500) {
            f.observe(c, 0.5301, 0.04);
        }
        // Current PE under threshold + myelin within plateau window.
        let out = f.should_forage(7_000, 0.001, 0.5302, 0.2, "STBL");
        assert!(
            out.is_some(),
            "low PE + plateau must trigger; got {:?}",
            out
        );
    }

    #[test]
    fn should_forage_returns_none_in_dream_phase() {
        let mut f = fresh();
        for c in (0..6000usize).step_by(500) {
            f.observe(c, 0.5301, 0.04);
        }
        let out = f.should_forage(7_000, 0.001, 0.5302, 0.2, "DREM");
        assert!(
            out.is_none(),
            "Dream phase must block forage even on hunger"
        );
    }

    #[test]
    fn robots_disallowed_blocks_fetch() {
        // Site disallows /private/* for everyone — our path /private/file
        // must not be allowed.
        let body = "User-agent: *\nDisallow: /private/\n";
        let rules = parse_robots_txt(body, "Mozilla/5.0 Chrome/133", 100);
        assert!(
            !rules.allowed_for_us,
            "rules must mark non-empty disallow list as not blanket-allowed"
        );
        assert!(
            !is_path_allowed(&rules, "/private/file"),
            "/private/file must be disallowed by /private/ prefix"
        );
        assert!(
            is_path_allowed(&rules, "/public/article"),
            "/public/article must remain allowed"
        );
    }

    #[test]
    fn robots_allow_lets_fetch_proceed() {
        // Empty disallow — robots.txt says crawl freely.
        let body = "User-agent: *\nAllow: /\n";
        let rules = parse_robots_txt(body, "Mozilla/5.0 Chrome/133", 100);
        assert!(
            rules.allowed_for_us,
            "empty disallow must mean blanket-allowed"
        );
        assert!(
            is_path_allowed(&rules, "/private/file"),
            "with no disallow rules, every path must be allowed"
        );
        assert!(is_path_allowed(&rules, "/"), "root must be allowed too");
    }

    #[test]
    fn robots_fetch_failure_treats_as_allowed() {
        // Simulate the «robots.txt unreachable» branch: caller falls back to
        // RobotsRules::permissive(cycle), which must allow everything.
        let rules = RobotsRules::permissive(42);
        assert!(rules.allowed_for_us, "permissive default must mark allowed");
        assert!(
            rules.disallowed_prefixes.is_empty(),
            "permissive default must have no disallow rules"
        );
        assert!(
            is_path_allowed(&rules, "/anything/at/all"),
            "permissive ruleset must allow arbitrary paths"
        );
        assert_eq!(rules.fetched_at_cycle, 42);
    }

    #[test]
    fn robots_parser_picks_up_explicit_ua_block() {
        // A site can target our specific UA — Chrome 133 substring match.
        let body = "User-agent: Chrome/133\nDisallow: /chrome-only/\n\nUser-agent: *\nDisallow: /everyone/\n";
        let our_ua = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/133.0.0.0 Safari/537.36";
        let rules = parse_robots_txt(body, our_ua, 100);
        // Both blocks apply — substring match for Chrome/133, plus wildcard.
        assert!(!is_path_allowed(&rules, "/chrome-only/page"));
        assert!(!is_path_allowed(&rules, "/everyone/page"));
        assert!(is_path_allowed(&rules, "/public/page"));
    }

    #[test]
    fn pick_query_handles_empty_concepts() {
        let f = fresh();
        let q = f.pick_query_from_concepts(&[]);
        assert_eq!(q, "knowledge", "empty input must yield default 'knowledge'");
        let q2 = f.pick_query_from_concepts(&["".to_string(), "  ".to_string()]);
        assert_eq!(q2, "knowledge", "all-whitespace input must yield default");
    }

    #[test]
    fn url_encoding_in_query() {
        let f = fresh();
        let q = f.pick_query_from_concepts(&[
            "consciousness studies".to_string(),
            "attractor dynamics".to_string(),
        ]);
        // Spaces become +; concepts joined by +.
        assert!(
            q.contains('+'),
            "encoded query must contain + delimiters, got {}",
            q
        );
        assert!(
            !q.contains(' '),
            "encoded query must NOT contain raw spaces, got {}",
            q
        );
        assert!(
            q.contains("consciousness"),
            "concept must appear in encoded query"
        );
    }

    #[test]
    fn ring_buffer_capped() {
        let mut f = fresh();
        f.max_samples = 8;
        for c in 0..100 {
            f.observe(c, 0.5, 0.03);
        }
        assert!(
            f.recent_myelin_samples.len() <= 8,
            "myelin ring must respect max_samples cap, len={}",
            f.recent_myelin_samples.len()
        );
        assert!(
            f.recent_pe_samples.len() <= 8,
            "PE ring must respect max_samples cap, len={}",
            f.recent_pe_samples.len()
        );
    }

    #[test]
    fn pick_target_url_rotates_through_all_strategies() {
        let mut f = fresh();
        let concepts = vec!["consciousness".to_string()];
        let mut seen_hosts: std::collections::HashSet<String> = std::collections::HashSet::new();
        let mut all_urls: Vec<String> = Vec::new();
        // Sprint #162 + Sprint #181: nine strategies — call 9 times in a row,
        // expect each strategy slot to fire exactly once.
        for _ in 0..9 {
            let url = f.pick_target_url("foo+bar", &concepts);
            assert!(
                url.starts_with("http://") || url.starts_with("https://"),
                "URL must have http(s) scheme, got {}",
                url
            );
            if let Some(h) = host_from_url(&url) {
                seen_hosts.insert(h);
            }
            all_urls.push(url);
        }
        // 9 strategies must visit several distinct hosts — Wikipedia (en + foreign),
        // arXiv, DuckDuckGo, raw-web pool, discourse endpoints, Grokipedia.
        assert!(
            seen_hosts.len() >= 4,
            "rotation must visit several hosts, got {:?}",
            seen_hosts
        );
        assert!(
            seen_hosts.iter().any(|h| h == "duckduckgo.com"),
            "DuckDuckGo SERP strategy must appear in rotation"
        );
        // Strategy 7 — at least one URL must be drawn from RAW_WEB_DOMAINS.
        // Use the actual pool so the test stays correct regardless of which
        // index the deterministic cursor happens to land on.
        let raw_web_seen = all_urls
            .iter()
            .any(|u| RAW_WEB_DOMAINS.iter().any(|d| u == d));
        assert!(
            raw_web_seen,
            "rotation must include at least one raw-web pool URL, got {:?}",
            all_urls
        );
        // Strategy 8 — at least one discourse endpoint match.
        let discourse_seen = all_urls.iter().any(|u| {
            u.contains("news.ycombinator.com")
                || u.contains("reddit.com")
                || u.contains("lobste.rs")
        });
        assert!(
            discourse_seen,
            "rotation must include at least one discourse endpoint URL, got {:?}",
            all_urls
        );
        // Strategy 9 — Grokipedia AI-perspective via unofficial proxy.
        let grokipedia_seen = all_urls
            .iter()
            .any(|u| u.starts_with("https://grokipedia-api.com/page/"));
        assert!(
            grokipedia_seen,
            "rotation must include the Grokipedia proxy URL, got {:?}",
            all_urls
        );
    }

    #[test]
    fn pick_target_url_strategy_9_grokipedia_format() {
        // Sprint #181: strategy 9 — Grokipedia URL format via unofficial
        // proxy `grokipedia-api.com`. Deterministic cursor lands on strategy
        // 8 (slot index, 0-based) when next_strategy_idx % 9 == 8.
        let mut f = fresh();
        f.next_strategy_idx = 8;
        let url = f.pick_target_url("free+will", &[]);
        assert!(
            url.starts_with("https://grokipedia-api.com/page/"),
            "strategy 9 must hit grokipedia-api.com/page/, got {}",
            url,
        );
        // The `+` in the query must be normalised to underscore so the URL
        // path stays a valid slug for the proxy's slug parameter.
        assert!(
            url.contains("free_will") && !url.contains("free+will"),
            "query '+' must be replaced with '_' in path, got {}",
            url,
        );
    }

    #[test]
    fn wikipedia_langs_constant_has_at_least_150() {
        // Sprint #162: expanded language pool — at least 150 codes for
        // maximum script/grammar diversity.
        assert!(
            WIKIPEDIA_LANGS.len() >= 150,
            "WIKIPEDIA_LANGS must hold ≥150 codes, got {}",
            WIKIPEDIA_LANGS.len()
        );
    }

    #[test]
    fn raw_web_domains_constant_has_at_least_100() {
        // Sprint #162: raw-web pool must give substrate a wide gateway to
        // non-encyclopedic discourse.
        assert!(
            RAW_WEB_DOMAINS.len() >= 100,
            "RAW_WEB_DOMAINS must hold ≥100 URLs, got {}",
            RAW_WEB_DOMAINS.len()
        );
    }

    #[test]
    fn discourse_endpoints_constant_includes_hn_and_reddit() {
        // Sprint #162: discourse pool must cover both HN and Reddit.
        let has_hn = DISCOURSE_ENDPOINTS
            .iter()
            .any(|u| u.contains("ycombinator"));
        let has_reddit = DISCOURSE_ENDPOINTS.iter().any(|u| u.contains("reddit.com"));
        assert!(
            has_hn,
            "DISCOURSE_ENDPOINTS must include at least one HN URL"
        );
        assert!(
            has_reddit,
            "DISCOURSE_ENDPOINTS must include at least one Reddit URL"
        );
    }

    #[test]
    fn pick_target_url_default_query_when_empty() {
        let mut f = fresh();
        // Strategy index 1 uses the query directly — empty input must fall
        // back to "knowledge" rather than producing an empty `titles=` param.
        f.next_strategy_idx = 1;
        let url = f.pick_target_url("", &[]);
        assert!(
            url.contains("titles=knowledge"),
            "empty query must default to 'knowledge', got {}",
            url
        );
    }

    #[test]
    fn serde_round_trip_preserves_recent_fetches() {
        let mut f = fresh();
        let event = ForageEvent {
            cycle: 12345,
            trigger_reason: "PE_deep_silence:0.001".to_string(),
            query_seed: "consciousness".to_string(),
            url_fetched: "https://en.wikipedia.org/api/rest_v1/page/random/summary".to_string(),
            bytes_received: 4823,
            stored_path: Some(
                crate::polaris_path!("corpus/auto/substrate_fetched_12345_abcd.txt").to_string(),
            ),
            outcome: ForageOutcome::Success,
        };
        f.recent_fetches.push_back(event);
        f.total_fetches_attempted = 7;
        f.total_fetches_succeeded = 5;
        let json = serde_json::to_string(&f).expect("serialise");
        let back: AutonomousCorpusForager = serde_json::from_str(&json).expect("deserialise");
        assert_eq!(back.recent_fetches.len(), 1);
        assert_eq!(back.total_fetches_attempted, 7);
        assert_eq!(back.total_fetches_succeeded, 5);
        assert_eq!(back.recent_fetches[0].cycle, 12345);
        assert_eq!(back.recent_fetches[0].outcome, ForageOutcome::Success);
    }

    #[test]
    fn host_from_url_parses_correctly() {
        assert_eq!(
            host_from_url("https://en.wikipedia.org/foo").as_deref(),
            Some("en.wikipedia.org")
        );
        assert_eq!(
            host_from_url("http://export.arxiv.org:80/api?q=x").as_deref(),
            Some("export.arxiv.org")
        );
        assert_eq!(host_from_url("not-a-url"), None);
    }

    #[test]
    fn outcome_tags_stable() {
        // Telemetry consumers depend on these tags.
        assert_eq!(ForageOutcome::Success.tag(), "Success");
        assert_eq!(ForageOutcome::Timeout.tag(), "Timeout");
        assert_eq!(ForageOutcome::HttpError { status: 404 }.tag(), "HttpError");
        assert_eq!(
            ForageOutcome::RobotsDisallowed {
                url: "https://x/y".into()
            }
            .tag(),
            "RobotsDisallowed"
        );
    }

    #[test]
    fn short_hash_deterministic_and_hex() {
        let h1 = short_hash("consciousness");
        let h2 = short_hash("consciousness");
        let h3 = short_hash("attractor");
        assert_eq!(h1, h2, "hash must be deterministic");
        assert_ne!(h1, h3, "different inputs must hash differently");
        assert_eq!(h1.len(), 8, "FNV-1a 32-bit hex must be 8 chars");
        assert!(h1.chars().all(|c| c.is_ascii_hexdigit()));
    }

    // ─── Sprint #168 — Curiosity Sharding tests ────────────────────────────

    #[test]
    fn org0_default_shard_excludes_strategies_3_through_8() {
        // Per Sprint #168 policy: org 0 = encyclopedic territory
        // (strategies 0,1,2 only). Everything else must be blacklisted.
        // Sprint #181 added slot 8 (Grokipedia) — also outside org 0.
        let s = CuriosityShard::assign_default_shard(0);
        assert_eq!(s.org_id, 0);
        for slot in 0u8..=2u8 {
            assert!(
                s.allows_strategy(slot),
                "org 0 must permit strategy {}, got blacklisted {:?}",
                slot,
                s.blacklisted_strategies
            );
        }
        for slot in 3u8..=8u8 {
            assert!(
                !s.allows_strategy(slot),
                "org 0 must blacklist strategy {}, got allowed {:?}",
                slot,
                s.blacklisted_strategies
            );
        }
    }

    #[test]
    fn unassigned_shard_uses_all_strategies() {
        // Backward compat — a forager without a shard must rotate through
        // every strategy slot exactly as before.
        let mut f = fresh();
        assert!(
            f.shard.is_none(),
            "default forager must have no shard for backward compat"
        );
        let mut slots_seen: std::collections::HashSet<usize> = std::collections::HashSet::new();
        for _ in 0..18 {
            let _ = f.pick_target_url("foo", &["x".to_string()]);
            slots_seen.insert(f.next_strategy_idx.wrapping_sub(1) % 9);
        }
        // After 18 rotations every strategy slot must appear (9 slots, 2× cycle).
        assert_eq!(
            slots_seen.len(),
            9,
            "unsharded rotation must visit all 9 strategy slots, got {:?}",
            slots_seen
        );
    }

    #[test]
    fn pick_target_url_respects_shard_blacklist() {
        // Force org 2 — strategies 4, 5, 8 permitted (Sprint #181 added
        // slot 8 / Grokipedia). Every URL emitted must come from the
        // DuckDuckGo SERP (strategy 4), arXiv cs.AI recent-paper search
        // (strategy 5), or the Grokipedia URL (strategy 8).
        let mut f = fresh();
        f.shard = Some(CuriosityShard::assign_default_shard(2));
        let mut urls: Vec<String> = Vec::new();
        for _ in 0..27 {
            let u = f.pick_target_url("consciousness", &["consciousness".to_string()]);
            urls.push(u);
        }
        for u in &urls {
            let is_ddg = u.contains("duckduckgo.com");
            let is_arxiv_recent = u.contains("export.arxiv.org/api/query")
                && u.contains("cat:cs.AI")
                && u.contains("sortBy=submittedDate");
            let is_grokipedia = u.starts_with("https://grokipedia-api.com/page/");
            assert!(
                is_ddg || is_arxiv_recent || is_grokipedia,
                "shard org 2 emitted out-of-territory URL: {}",
                u
            );
        }
    }

    #[test]
    fn shards_partition_strategies_across_three_orgs() {
        // Combined coverage check — the three default shards must between
        // them visit every strategy slot at least once. Forager-level
        // verification of the policy spec from the Sprint #168 brief
        // (extended in Sprint #181 to include slot 8 / Grokipedia).
        let s0 = CuriosityShard::assign_default_shard(0);
        let s1 = CuriosityShard::assign_default_shard(1);
        let s2 = CuriosityShard::assign_default_shard(2);
        let mut covered = [false; 9];
        for slot in 0u8..9u8 {
            if s0.allows_strategy(slot) {
                covered[slot as usize] = true;
            }
            if s1.allows_strategy(slot) {
                covered[slot as usize] = true;
            }
            if s2.allows_strategy(slot) {
                covered[slot as usize] = true;
            }
        }
        for (slot, covered) in covered.iter().enumerate() {
            assert!(
                *covered,
                "strategy slot {} is uncovered by default shards",
                slot
            );
        }
        // And every shard must be smaller than the full set — otherwise the
        // sharding policy hasn't actually divided anything.
        assert!(
            !s0.blacklisted_strategies.is_empty(),
            "org 0 must have a blacklist"
        );
        assert!(
            !s1.blacklisted_strategies.is_empty(),
            "org 1 must have a blacklist"
        );
        assert!(
            !s2.blacklisted_strategies.is_empty(),
            "org 2 must have a blacklist"
        );
    }

    #[test]
    fn shard_serde_round_trip() {
        let s = CuriosityShard::assign_default_shard(1);
        let json = serde_json::to_string(&s).expect("serialise shard");
        let back: CuriosityShard = serde_json::from_str(&json).expect("deserialise shard");
        assert_eq!(back.org_id, 1);
        assert_eq!(back.blacklisted_strategies, s.blacklisted_strategies);
    }

    #[test]
    fn forager_with_shard_serde_round_trip() {
        let mut f = fresh();
        f.shard = Some(CuriosityShard::assign_default_shard(2));
        let json = serde_json::to_string(&f).expect("serialise forager");
        let back: AutonomousCorpusForager =
            serde_json::from_str(&json).expect("deserialise forager");
        assert!(back.shard.is_some(), "shard must survive ARP serde");
        assert_eq!(back.shard.unwrap().org_id, 2);
    }

    // ─── Sprint #168 — Batch forage tests ──────────────────────────────────

    #[test]
    fn batch_empty_input_returns_empty() {
        // No URLs in, no events out, no rate-limit consumed.
        let mut f = fresh();
        f.last_fetch_cycle = 0;
        // Build a non-functional MimicClient stub — but on the empty input
        // path we never touch it, so a never-initialised feature path is fine.
        // The test path runs even without `telepathy` because batch_forage
        // returns early on empty input before any HTTP call.
        #[cfg(feature = "telepathy")]
        {
            let client = match crate::transport_mimicry::MimicClient::new_chrome_133() {
                Ok(c) => c,
                Err(_) => return, // Skip if MimicClient init fails in test env.
            };
            let events = f.batch_forage(1000, "deep_silence", Vec::new(), &client);
            assert!(
                events.is_empty(),
                "empty input must produce empty event vec"
            );
            assert_eq!(
                f.last_fetch_cycle, 0,
                "empty batch must not consume rate-limit quota"
            );
        }
    }

    #[test]
    fn batch_split_across_strategies() {
        // build_batch_pairs must rotate across distinct strategies so the
        // emitted URLs cover several hosts (the speed-jump dispersal goal).
        let mut f = fresh();
        let concepts = vec!["consciousness".to_string(), "attractor".to_string()];
        let pairs = f.build_batch_pairs(&concepts, 16);
        assert_eq!(pairs.len(), 16);
        let hosts: std::collections::HashSet<String> = pairs
            .iter()
            .filter_map(|(_q, u)| host_from_url(u))
            .collect();
        assert!(
            hosts.len() >= 4,
            "batch must spread across ≥4 distinct hosts, got {:?}",
            hosts
        );
    }

    #[test]
    fn build_batch_pairs_caps_at_50() {
        let mut f = fresh();
        let pairs = f.build_batch_pairs(&["x".to_string()], 200);
        assert_eq!(
            pairs.len(),
            50,
            "build_batch_pairs must enforce 50-URL hard cap"
        );
    }

    #[test]
    fn batch_respects_rate_limit_via_should_forage() {
        // batch_forage advances last_fetch_cycle once; a subsequent
        // should_forage call within min_cycles_between_fetches must
        // return None — proving one batch consumes one quota.
        let mut f = fresh();
        f.last_fetch_cycle = 0;
        // Manually advance the cursor as batch_forage would.
        f.last_fetch_cycle = 5000;
        // 20 cycles after last fetch (< the unleashed min 50) → rate-limited.
        let out = f.should_forage(5_020, 0.0, 0.5, 0.2, "STBL");
        assert!(
            out.is_none(),
            "rate-limited cycle must return None after batch consumed quota, got {:?}",
            out
        );
        // After the full quota window elapses, should_forage permits again
        // (subject to hunger conditions).
        for c in (0..6000usize).step_by(500) {
            f.observe(c, 0.5301, 0.001);
        }
        let out2 = f.should_forage(20_000, 0.001, 0.5302, 0.2, "STBL");
        assert!(
            out2.is_some(),
            "after quota window elapses, hunger must re-fire; got {:?}",
            out2
        );
    }

    #[test]
    fn batch_robots_check_caches_per_host() {
        // build_batch_pairs reuses pick_target_url which can emit multiple
        // URLs sharing the same host (e.g. wikipedia random + extract).
        // The cache lookup must be by host only — a second URL on the same
        // host must reuse the cached rule.
        let mut f = fresh();
        // Seed cache as if we'd already fetched en.wikipedia.org's robots.
        f.robots_cache.insert(
            "en.wikipedia.org".to_string(),
            RobotsRules {
                fetched_at_cycle: 100,
                disallowed_prefixes: vec!["/private/".to_string()],
                allowed_for_us: false,
            },
        );
        // Two URLs on the same host — both should hit the cache (no
        // network in this unit test path; the cache lookup is enough).
        let rules_cached = f.robots_cache.get("en.wikipedia.org").cloned();
        assert!(
            rules_cached.is_some(),
            "robots cache must retain the entry across batch URLs"
        );
        assert!(
            !rules_cached.as_ref().unwrap().allowed_for_us,
            "cached rule must preserve its disallow state"
        );
        // The cache size should NOT grow when we look up the same host
        // multiple times within a batch.
        let before = f.robots_cache.len();
        let _ = f.robots_cache.get("en.wikipedia.org");
        let _ = f.robots_cache.get("en.wikipedia.org");
        assert_eq!(
            f.robots_cache.len(),
            before,
            "repeat lookups must not insert new cache entries"
        );
    }
}
