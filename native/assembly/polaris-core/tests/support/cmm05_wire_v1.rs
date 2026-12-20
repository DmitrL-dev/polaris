//! Frozen data-only ContentMemory layout at 0ed3f717229625ba0a23f6ddd4974b4c3e580544.
//! Existing field order, types and JSON defaults only; no content-memory behavior.

use serde::{Deserialize, Serialize};
use std::collections::HashSet;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContentMemory {
    #[serde(default)]
    pub file_content_hashes: HashSet<u64>,
    #[serde(default)]
    pub url_hashes: HashSet<u64>,
    #[serde(default)]
    pub total_files_seen: usize,
    #[serde(default)]
    pub total_urls_seen: usize,
    #[serde(default)]
    pub total_duplicates_skipped: usize,
    #[serde(default = "default_max_size")]
    pub max_size: usize,
}

// A serialization default is part of the frozen schema, not a dedup implementation.
fn default_max_size() -> usize {
    50_000
}
