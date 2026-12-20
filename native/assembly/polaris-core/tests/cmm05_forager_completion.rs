//! CMM-05: prospective full-file completion receipts through actual production modules.
//! Restart/descendant replay of an already delivered prefix is permitted. An unread
//! suffix must not disappear. Existing ambiguous legacy hashes remain authoritative.
//! Synthetic files are created under the test cwd and retained, including on failure.
//! No hunter, network, organism, token sensing, weight update, or learning is invoked.

use polaris_core::content_memory::ContentMemory;
use polaris_core::knowledge_forager::KnowledgeForager;
use polaris_core::sensory_cortex::SensoryCortex;
use serde::{de::DeserializeOwned, Serialize};
use std::collections::{hash_map::DefaultHasher, BTreeSet, HashMap, HashSet};
use std::fs;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

#[path = "support/cmm05_wire_v1.rs"]
mod wire_v1;

static FIXTURE_ID: AtomicUsize = AtomicUsize::new(0);

fn corpus(label: &str, files: &[(&str, &str)]) -> PathBuf {
    let cwd = std::env::current_dir().expect("test cwd");
    // create_dir, not create_dir_all: never reuse an earlier test's corpus.
    let path = (0..100)
        .find_map(|_| {
            let id = FIXTURE_ID.fetch_add(1, Ordering::Relaxed);
            let path = cwd.join(format!("cmm05-owned-{}-{label}-{id}", std::process::id()));
            match fs::create_dir(&path) {
                Ok(()) => Some(path),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => None,
                Err(e) => panic!("create owned synthetic corpus: {e}"),
            }
        })
        .expect("unique retained fixture directory");
    for (name, text) in files {
        assert_eq!(Path::new(name).components().count(), 1);
        fs::write(path.join(name), text).expect("write synthetic corpus text");
    }
    eprintln!("CMM05 retained synthetic corpus: {}", path.display());
    path
}

fn five_batches() -> String {
    ['a', 'b', 'c', 'd', 'e'].iter().map(|ch| ch.to_string().repeat(100)).collect()
}

fn cortex() -> SensoryCortex {
    // Tiny actual cortex. Target 4 adds the seed alphabet but performs no BPE
    // merges. Random embedding/prediction values never decide any assertion.
    SensoryCortex::new(2, 4)
}

fn bytes<T: Serialize>(value: &T) -> Vec<u8> {
    bincode::serde::encode_to_vec(value, bincode::config::standard())
        .expect("encode synthetic checkpoint")
}

fn restore<T: DeserializeOwned>(encoded: &[u8]) -> T {
    let (value, consumed) = bincode::serde::decode_from_slice(encoded, bincode::config::standard())
        .expect("decode synthetic checkpoint");
    assert_eq!(consumed, encoded.len(), "unexpected trailing checkpoint bytes");
    value
}

fn wire(memory: &ContentMemory) -> wire_v1::ContentMemory {
    serde_json::from_value(serde_json::to_value(memory).unwrap()).unwrap()
}

fn legacy_hash(text: &str) -> u64 {
    // Freeze the existing hash recipe, not a portable hash-algorithm migration.
    let mut hasher = DefaultHasher::new();
    text.hash(&mut hasher);
    hasher.finish()
}

#[derive(Debug)]
struct Delivery {
    text: String,
    file: Option<String>,
}

fn observed_feed(
    forager: &mut KnowledgeForager,
    cortex: &mut SensoryCortex,
    memory: &mut ContentMemory,
) -> Delivery {
    let before = serde_json::to_value(&*cortex).unwrap();
    let count = forager.feed_next_batch(cortex, memory);
    let after = serde_json::to_value(&*cortex).unwrap();
    let old_corpus = before["corpus_accumulator"].as_str().unwrap();
    let new_corpus = after["corpus_accumulator"].as_str().unwrap();
    let old_tokens: Vec<usize> = serde_json::from_value(before["text_buffer"].clone()).unwrap();
    let new_tokens: Vec<usize> = serde_json::from_value(after["text_buffer"].clone()).unwrap();
    let appended = new_corpus.strip_prefix(old_corpus).expect("queued corpus was changed");
    assert!(new_tokens.starts_with(&old_tokens), "queued token prefix was changed");
    let text = if count == 0 {
        assert!(appended.is_empty(), "zero return hid an actual cortex feed");
        assert_eq!(new_tokens, old_tokens);
        String::new()
    } else {
        let text = appended.strip_prefix(' ').expect("actual feed_text separator");
        assert_eq!(text.len(), count, "returned byte count must match queued text");
        assert_eq!(
            &new_tokens[old_tokens.len()..],
            cortex.tokenizer.encode(text).as_slice(),
            "actual cortex tokens must encode the exact delivered batch"
        );
        text.to_owned()
    };
    assert_eq!(cortex.total_tokens_processed, 0, "test must not sense or learn");
    Delivery {
        file: if count == 0 { None } else { forager.last_read_file().map(str::to_owned) },
        text,
    }
}

fn drain(
    forager: &mut KnowledgeForager,
    cortex: &mut SensoryCortex,
    memory: &mut ContentMemory,
    max_calls: usize,
) -> Vec<Delivery> {
    let mut deliveries = Vec::new();
    for _ in 0..max_calls {
        let delivery = observed_feed(forager, cortex, memory);
        if delivery.text.is_empty() {
            return deliveries;
        }
        deliveries.push(delivery);
    }
    panic!("synthetic corpus did not finish within {max_calls} feed calls");
}

fn joined(deliveries: &[Delivery]) -> String {
    deliveries.iter().map(|delivery| delivery.text.as_str()).collect()
}

fn assert_completed_once(memory: &ContentMemory, content: &str) {
    assert_eq!(memory.file_content_hashes, HashSet::from([legacy_hash(content)]));
    assert_eq!(memory.total_files_seen, 1, "one unique full content completion");
}

#[test]
fn cmm05_partial_file_does_not_publish_completion() {
    let content = five_batches();
    let path = corpus("partial", &[("story.txt", &content)]);
    let mut forager = KnowledgeForager::new(&path, 100);
    let mut cortex = cortex();
    let mut memory = ContentMemory::new();
    for batch_index in 0..4 {
        let start = batch_index * 100;
        let end = start + 100;
        assert_eq!(observed_feed(&mut forager, &mut cortex, &mut memory).text, content[start..end]);
        assert_eq!(forager.stats().total_chars_fed, end);
        assert!(!forager.is_corpus_exhausted());
        assert!(memory.file_content_hashes.is_empty(),
            "CMM-05: only {end} of 500 bytes reached the real cortex, but full-file dedup was recorded");
        assert_eq!(memory.total_files_seen, 0, "incomplete content is not a completion");
    }
}

fn restart_delivers_suffix(label: &str, inherit: fn(&ContentMemory) -> ContentMemory) {
    let content = five_batches();
    let path = corpus(label, &[("story.txt", &content)]);
    let mut parent = KnowledgeForager::new(&path, 100);
    let mut parent_cortex = cortex();
    let mut parent_memory = ContentMemory::new();
    assert_eq!(observed_feed(&mut parent, &mut parent_cortex, &mut parent_memory).text, content[..100]);
    let parent_before = wire(&parent_memory);
    let mut inherited = inherit(&parent_memory);
    let mut restarted = KnowledgeForager::new(&path, 100);
    let mut child_cortex = cortex();
    // Deliberately do not assert partial hash metadata before driving the actual
    // restart. A red metadata assertion must not mask the missing-suffix evidence.
    let deliveries = drain(&mut restarted, &mut child_cortex, &mut inherited, 8);
    let delivered = joined(&deliveries);
    eprintln!("CMM05 {label}: parent queued 100 bytes; fresh forager queued {} bytes; unread suffix is 400 bytes", delivered.len());
    assert!(delivered.ends_with(&content[100..]),
        "CMM-05 {label}: actual cortex lacks the exact 400-byte unread suffix; queued {} bytes after restart", delivered.len());
    assert_completed_once(&inherited, &content);
    assert_eq!(wire(&parent_memory), parent_before, "descendant changed its parent's memory");
}

#[test]
fn cmm05_json_restart_delivers_unread_suffix() {
    restart_delivers_suffix("json-restart", |memory| {
        serde_json::from_slice(&serde_json::to_vec(memory).unwrap()).unwrap()
    });
}

#[test]
fn cmm05_bincode_restart_delivers_unread_suffix() {
    restart_delivers_suffix("bincode-restart", |memory| restore(&bytes(memory)));
}

#[test]
fn cmm05_clone_descendant_delivers_unread_suffix() {
    restart_delivers_suffix("clone-descendant", Clone::clone);
}

#[test]
fn cmm05_duplicate_paths_in_flight_complete_idempotently() {
    let content = five_batches();
    let path = corpus("duplicate-in-flight", &[("a.txt", &content), ("b.txt", &content)]);
    let mut forager = KnowledgeForager::new(&path, 100);
    let mut cortex = cortex();
    let mut memory = ContentMemory::new();
    let deliveries = drain(&mut forager, &mut cortex, &mut memory, 14);
    let mut per_file: HashMap<String, String> = HashMap::new();
    for delivery in &deliveries {
        per_file.entry(delivery.file.clone().unwrap()).or_default().push_str(&delivery.text);
    }
    eprintln!("CMM05 duplicate-in-flight: per-file delivered byte counts {:?}; files_seen={}; skipped={}",
        per_file.iter().map(|(name, text)| (name, text.len())).collect::<Vec<_>>(),
        memory.total_files_seen, memory.total_duplicates_skipped);
    assert_eq!(deliveries.first().and_then(|d| d.file.as_deref()), Some("a.txt"));
    assert_eq!(deliveries.get(1).and_then(|d| d.file.as_deref()), Some("b.txt"),
        "both identical paths must be able to start before either content completes");
    assert_eq!(per_file.get("a.txt"), Some(&content));
    assert_eq!(per_file.get("b.txt"), Some(&content));
    assert_completed_once(&memory, &content);
    assert_eq!(memory.total_duplicates_skipped, 0,
        "idempotent completion is not a skipped file: both paths actually fed their content");
}

#[test]
fn cmm05_utf8_no_progress_does_not_publish_completion() {
    let content = "🦀unread-suffix";
    let path = corpus("utf8-no-progress", &[("story.txt", content)]);
    let mut forager = KnowledgeForager::new(&path, 1);
    let mut cortex = cortex();
    let mut memory = ContentMemory::new();
    assert!(observed_feed(&mut forager, &mut cortex, &mut memory).text.is_empty());
    assert!(memory.file_content_hashes.is_empty(),
        "no valid UTF-8 batch reached feed_text; it must not publish a completion receipt");
    assert_eq!(memory.total_files_seen, 0);
    // This does not promise progress for a batch smaller than one scalar value.
}

#[test]
fn control_uninterrupted_completion_then_restart_deduplicates() {
    let content = five_batches();
    let path = corpus("uninterrupted", &[("story.txt", &content)]);
    let mut forager = KnowledgeForager::new(&path, 100);
    let mut cortex = cortex();
    let mut memory = ContentMemory::new();
    let mut delivered = String::new();
    for expected in content.as_bytes().chunks(100) {
        let actual = observed_feed(&mut forager, &mut cortex, &mut memory).text;
        assert_eq!(actual.as_bytes(), expected);
        delivered.push_str(&actual);
    }
    assert_eq!(delivered, content);
    // Completion must be visible immediately after the last successful feed,
    // without depending on a later exhaustion/rescan call.
    assert_completed_once(&memory, &content);
    assert_eq!(memory.total_duplicates_skipped, 0);
    assert!(forager.is_corpus_exhausted());
    let mut restarted = KnowledgeForager::new(&path, 100);
    assert!(observed_feed(&mut restarted, &mut cortex, &mut memory).text.is_empty());
    assert_completed_once(&memory, &content);
    assert_eq!(memory.total_duplicates_skipped, 1);
}

#[test]
fn control_completed_duplicate_content_at_another_path_is_skipped() {
    let content = five_batches();
    let path = corpus("completed-duplicate", &[("a.txt", &content), ("b.txt", &content)]);
    let mut forager = KnowledgeForager::new(&path, 500);
    let mut cortex = cortex();
    let mut memory = ContentMemory::new();
    let deliveries = drain(&mut forager, &mut cortex, &mut memory, 4);
    assert_eq!(joined(&deliveries), content);
    assert_eq!(deliveries.len(), 1);
    assert_eq!(deliveries[0].file.as_deref(), Some("a.txt"));
    assert_completed_once(&memory, &content);
    assert_eq!(memory.total_duplicates_skipped, 1);
}

#[test]
fn control_utf8_sensible_batches_deliver_exact_content() {
    let content = "Жa🦀βz中\n".repeat(9);
    let path = corpus("utf8", &[("story.txt", &content)]);
    let mut forager = KnowledgeForager::new(&path, 7);
    let mut cortex = cortex();
    let mut memory = ContentMemory::new();
    let deliveries = drain(&mut forager, &mut cortex, &mut memory, content.len() + 1);
    assert!(deliveries.len() > 1);
    assert!(deliveries.iter().all(|d| !d.text.is_empty() && d.text.len() <= 7));
    assert_eq!(joined(&deliveries), content, "UTF-8 bytes must survive batch boundaries");
    assert_eq!(forager.stats().total_chars_fed, content.len());
    assert_completed_once(&memory, &content);
}

#[test]
fn control_empty_file_feeds_nothing_and_has_no_completion_receipt() {
    let path = corpus("empty", &[("empty.txt", "")]);
    let mut forager = KnowledgeForager::new(&path, 100);
    let mut cortex = cortex();
    let mut memory = ContentMemory::new();
    for _ in 0..2 {
        assert!(observed_feed(&mut forager, &mut cortex, &mut memory).text.is_empty());
    }
    assert!(memory.file_content_hashes.is_empty());
    assert_eq!(memory.total_files_seen, 0);
    assert_eq!(memory.total_duplicates_skipped, 0);
    assert_eq!(forager.stats().total_chars_fed, 0);
}

#[test]
fn control_legacy_file_and_url_api_stays_eager_and_independent() {
    let identifier = "https://example.invalid/cmm05/synthetic";
    let mut memory = ContentMemory::new();
    assert!(!memory.has_seen_url(identifier));
    assert_eq!(memory.total_urls_seen, 1);
    assert_eq!(memory.url_hashes, HashSet::from([legacy_hash(identifier)]));
    assert!(memory.has_seen_url(identifier));
    assert_eq!(memory.total_duplicates_skipped, 1);
    assert!(memory.file_content_hashes.is_empty());
    // Legacy check-and-record remains supported for callers other than the
    // corrected forager path. This is a data-only URL string, never fetched.
    assert!(!memory.has_seen_file(identifier));
    assert_completed_once(&memory, identifier);
    assert!(memory.has_seen_file(identifier));
    assert_eq!(memory.total_duplicates_skipped, 2);
    assert_eq!(memory.total_urls_seen, 1);
}

#[test]
fn control_frozen_content_memory_json_and_bincode_schema_compatible() {
    let old = wire_v1::ContentMemory {
        file_content_hashes: HashSet::from([11, 22, 33]),
        url_hashes: HashSet::from([44, 55]),
        total_files_seen: 17,
        total_urls_seen: 19,
        total_duplicates_skipped: 23,
        max_size: 97,
    };
    let json_current: ContentMemory = serde_json::from_value(serde_json::to_value(&old).unwrap()).unwrap();
    let binary_current: ContentMemory = restore(&bytes(&old));
    for current in [json_current, binary_current] {
        assert_eq!(wire(&current), old);
        let old_binary: wire_v1::ContentMemory = restore(&bytes(&current));
        assert_eq!(old_binary, old);
        let value = serde_json::to_value(&current).unwrap();
        let fields: BTreeSet<&str> = value.as_object().unwrap().keys().map(String::as_str).collect();
        assert_eq!(fields, BTreeSet::from([
            "file_content_hashes", "url_hashes", "total_files_seen", "total_urls_seen",
            "total_duplicates_skipped", "max_size",
        ]), "no new or renamed checkpoint fields");
    }
    let old_defaults: wire_v1::ContentMemory = serde_json::from_str("{}").unwrap();
    let current_defaults: ContentMemory = serde_json::from_str("{}").unwrap();
    assert_eq!(wire(&current_defaults), old_defaults);
    assert_eq!(current_defaults.max_size, 50_000);
    // HashSet iteration order is intentionally not a wire-order assertion.
    // Decode full positional streams and compare sets, counters and defaults.
}

#[test]
fn control_existing_legacy_hashes_remain_honored_without_reinterpretation() {
    let content = five_batches();
    let path = corpus("legacy-hash", &[("story.txt", &content)]);
    let old = wire_v1::ContentMemory {
        file_content_hashes: HashSet::from([legacy_hash(&content)]),
        url_hashes: HashSet::from([legacy_hash("https://example.invalid/prior")]),
        total_files_seen: 7,
        total_urls_seen: 11,
        total_duplicates_skipped: 13,
        max_size: 50_000,
    };
    let from_json: ContentMemory = serde_json::from_value(serde_json::to_value(&old).unwrap()).unwrap();
    let from_binary: ContentMemory = restore(&bytes(&old));
    for mut inherited in [from_json.clone(), from_json, from_binary] {
        let mut forager = KnowledgeForager::new(&path, 100);
        let mut cortex = cortex();
        assert!(observed_feed(&mut forager, &mut cortex, &mut inherited).text.is_empty());
        let mut expected = old.clone();
        expected.total_duplicates_skipped += 1;
        assert_eq!(wire(&inherited), expected);
    }
    // The old layout cannot reveal whether this hash meant full delivery or an
    // interrupted first batch. This repair deliberately preserves both alike;
    // it cannot recover unread suffixes already hidden by historical records.
}
