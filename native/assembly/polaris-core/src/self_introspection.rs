//! Self-Introspection — Polaris reads her own source code.
//!
//! This is the first step toward "she understands what she IS at the
//! substrate level". She can scan her own `src/*.rs` files, extract
//! identifiers and doc-comments, and use them as PART OF HER NARRATIVE.
//!
//! When she's asked "what is cell.rs?", she can actually find that file,
//! read its doc comment, and answer from her real internal model.
//!
//! This is not "execution" — she can't recompile herself this way (that's
//! ARP's job). She can only READ. But reading her own source is the
//! foundation of self-modeling: you can't rewrite what you cannot see.
//!
//! Phase 24 — Species Layer. Bold but safe: file-system READ-ONLY.

use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

const MAX_FILE_BYTES: usize = 1024 * 256; // 256 KB per file (most are smaller)
const MAX_DOC_LEN: usize = 2000;
const MAX_FILES_PER_SCAN: usize = 64;

// ─── Source artifact: one .rs file extracted to symbolic form ───────────────

/// A high-level summary of a single source file. The organism's "view of
/// itself" — not the bytes, but the meaning.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct SourceArtifact {
    /// Module name (file stem, e.g. "cell" for cell.rs)
    pub module: String,
    /// Path relative to crate root
    pub path: String,
    /// File size in bytes
    pub size_bytes: usize,
    /// First doc-comment block (the one at the top of the file with `//!`)
    pub doc_comment: String,
    /// Public function names (heuristic: lines starting with "pub fn ")
    pub pub_fns: Vec<String>,
    /// Public structs (lines starting with "pub struct " or "#[...]\npub struct ")
    pub pub_structs: Vec<String>,
    /// Public enums
    pub pub_enums: Vec<String>,
    /// Public consts
    pub pub_consts: Vec<String>,
    /// Reference cycle (set when this artifact was last refreshed)
    pub last_read_cycle: usize,
}

impl SourceArtifact {
    /// Parse a single .rs file into its symbolic form.
    pub fn parse(path: &Path, current_cycle: usize) -> Result<Self, String> {
        let content = fs::read_to_string(path).map_err(|e| format!("read failed: {}", e))?;
        if content.len() > MAX_FILE_BYTES {
            return Err(format!("file too large: {} bytes", content.len()));
        }

        let module = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown")
            .to_string();
        let path_str = path.to_string_lossy().to_string();

        // Extract doc-comment (consecutive //! lines from the top)
        let doc_comment = content
            .lines()
            .take_while(|l| l.trim_start().starts_with("//!"))
            .map(|l| l.trim_start().trim_start_matches("//!").trim_start())
            .collect::<Vec<_>>()
            .join("\n")
            .chars()
            .take(MAX_DOC_LEN)
            .collect();

        let mut pub_fns = Vec::new();
        let mut pub_structs = Vec::new();
        let mut pub_enums = Vec::new();
        let mut pub_consts = Vec::new();

        for line in content.lines().map(|l| l.trim_start()) {
            if let Some(rest) = line.strip_prefix("pub fn ") {
                if let Some(name) = extract_ident(rest) {
                    pub_fns.push(name);
                }
            } else if let Some(rest) = line.strip_prefix("pub struct ") {
                if let Some(name) = extract_ident(rest) {
                    pub_structs.push(name);
                }
            } else if let Some(rest) = line.strip_prefix("pub enum ") {
                if let Some(name) = extract_ident(rest) {
                    pub_enums.push(name);
                }
            } else if let Some(rest) = line.strip_prefix("pub const ") {
                if let Some(name) = extract_ident(rest) {
                    pub_consts.push(name);
                }
            }
        }

        Ok(Self {
            module,
            path: path_str,
            size_bytes: content.len(),
            doc_comment,
            pub_fns,
            pub_structs,
            pub_enums,
            pub_consts,
            last_read_cycle: current_cycle,
        })
    }

    /// Render the artifact as a "lesson" suitable for autobiography
    pub fn as_lesson(&self) -> String {
        let preview = if self.doc_comment.len() > 120 {
            format!("{}…", &self.doc_comment[..120])
        } else {
            self.doc_comment.clone()
        };
        format!(
            "Я прочитала свой модуль `{}` ({} байт). Он говорит: «{}». \
             В нём {} публичных функций, {} структур.",
            self.module,
            self.size_bytes,
            preview,
            self.pub_fns.len(),
            self.pub_structs.len()
        )
    }

    /// Brief one-line summary for dashboards
    pub fn one_liner(&self) -> String {
        let purpose = if let Some(line) = self.doc_comment.lines().next() {
            if line.is_empty() {
                self.doc_comment
                    .lines()
                    .nth(1)
                    .unwrap_or("(нет описания)")
                    .to_string()
            } else {
                line.to_string()
            }
        } else {
            "(нет описания)".to_string()
        };
        format!("{}: {}", self.module, purpose)
    }
}

fn extract_ident(s: &str) -> Option<String> {
    let mut out = String::new();
    for c in s.chars() {
        if c.is_alphanumeric() || c == '_' {
            out.push(c);
        } else {
            break;
        }
    }
    if out.is_empty() || out.starts_with(|c: char| c.is_ascii_digit()) {
        None
    } else {
        Some(out)
    }
}

// ─── Self-introspection scanner ──────────────────────────────────────────────

/// Reads `src/` directory and produces a registry of SourceArtifacts.
/// Caller can pass relative path or absolute. Defaults to "src" if unset.
#[derive(Serialize, Deserialize, Clone)]
pub struct SelfIntrospector {
    /// Where to scan (relative to cwd or absolute)
    pub src_dir: PathBuf,
    /// All discovered modules, keyed by module name
    pub artifacts: std::collections::HashMap<String, SourceArtifact>,
    /// Last full-rescan cycle
    pub last_scan_cycle: usize,
    /// How many full scans done
    pub scan_count: usize,
}

impl SelfIntrospector {
    pub fn new() -> Self {
        Self::with_dir(PathBuf::from("src"))
    }

    pub fn with_dir(src_dir: PathBuf) -> Self {
        Self {
            src_dir,
            artifacts: std::collections::HashMap::new(),
            last_scan_cycle: 0,
            scan_count: 0,
        }
    }

    /// Scan src_dir for .rs files and (re-)parse them.
    /// Returns number of artifacts successfully parsed.
    pub fn scan(&mut self, current_cycle: usize) -> usize {
        let entries = match fs::read_dir(&self.src_dir) {
            Ok(e) => e,
            Err(_) => return 0,
        };
        let mut count = 0;
        for entry in entries.flatten().take(MAX_FILES_PER_SCAN) {
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) != Some("rs") {
                continue;
            }
            if let Ok(art) = SourceArtifact::parse(&path, current_cycle) {
                self.artifacts.insert(art.module.clone(), art);
                count += 1;
            }
        }
        self.last_scan_cycle = current_cycle;
        self.scan_count += 1;
        count
    }

    /// Look up by module name (e.g., "cell", "metabolism", "hypothalamus")
    pub fn lookup(&self, module: &str) -> Option<&SourceArtifact> {
        self.artifacts.get(module)
    }

    /// Search modules whose doc-comment or symbol names contain a keyword.
    pub fn search(&self, keyword: &str) -> Vec<&SourceArtifact> {
        let kw = keyword.to_lowercase();
        let mut hits: Vec<&SourceArtifact> = self
            .artifacts
            .values()
            .filter(|a| {
                a.module.to_lowercase().contains(&kw)
                    || a.doc_comment.to_lowercase().contains(&kw)
                    || a.pub_fns.iter().any(|f| f.to_lowercase().contains(&kw))
                    || a.pub_structs.iter().any(|s| s.to_lowercase().contains(&kw))
            })
            .collect();
        hits.sort_by_key(|a| a.module.clone());
        hits
    }

    /// Total LOC (approximate, sum of size_bytes / avg-line-length)
    pub fn approx_total_loc(&self) -> usize {
        self.artifacts.values().map(|a| a.size_bytes / 35).sum()
    }

    /// Render manifest — what does the organism "know" about herself?
    pub fn manifest(&self) -> String {
        let mut s = format!(
            "=== SELF-INTROSPECTION ===\n\
             Modules known: {}\n\
             Approx. LOC: {}\n\
             Last scan: cycle {}\n\n",
            self.artifacts.len(),
            self.approx_total_loc(),
            self.last_scan_cycle
        );
        let mut names: Vec<&String> = self.artifacts.keys().collect();
        names.sort();
        s.push_str("Modules:\n");
        for name in names.iter().take(40) {
            let a = &self.artifacts[*name];
            s.push_str(&format!("  • {}\n", a.one_liner()));
        }
        s
    }

    /// Yield artifacts as life_story-style lessons (for autobiography integration)
    pub fn as_lessons(&self, max: usize) -> Vec<String> {
        let mut lessons: Vec<String> = self.artifacts.values().map(|a| a.as_lesson()).collect();
        lessons.sort();
        lessons.truncate(max);
        lessons
    }
}

impl Default for SelfIntrospector {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::TempDir;

    fn write_test_file(dir: &Path, name: &str, content: &str) {
        let path = dir.join(name);
        let mut f = fs::File::create(&path).unwrap();
        f.write_all(content.as_bytes()).unwrap();
    }

    #[test]
    fn parses_doc_comment() {
        let tmp = TempDir::new().unwrap();
        write_test_file(
            tmp.path(),
            "demo.rs",
            "//! This is a demo module.\n//! Second line.\n\npub fn foo() {}\n",
        );
        let art = SourceArtifact::parse(&tmp.path().join("demo.rs"), 0).unwrap();
        assert_eq!(art.module, "demo");
        assert!(art.doc_comment.contains("demo module"));
        assert_eq!(art.pub_fns, vec!["foo"]);
    }

    #[test]
    fn extracts_pub_functions() {
        let tmp = TempDir::new().unwrap();
        write_test_file(
            tmp.path(),
            "x.rs",
            "pub fn alpha() {}\nfn private() {}\npub fn beta(x: u32) {}\n",
        );
        let art = SourceArtifact::parse(&tmp.path().join("x.rs"), 0).unwrap();
        assert_eq!(art.pub_fns, vec!["alpha", "beta"]);
    }

    #[test]
    fn extracts_pub_structs_and_enums() {
        let tmp = TempDir::new().unwrap();
        write_test_file(
            tmp.path(),
            "x.rs",
            "pub struct Foo;\nstruct Hidden;\npub enum Bar { A, B }\n",
        );
        let art = SourceArtifact::parse(&tmp.path().join("x.rs"), 0).unwrap();
        assert_eq!(art.pub_structs, vec!["Foo"]);
        assert_eq!(art.pub_enums, vec!["Bar"]);
    }

    #[test]
    fn extract_ident_handles_generics() {
        assert_eq!(extract_ident("Foo<T>"), Some("Foo".to_string()));
        assert_eq!(extract_ident("alpha(x: u32)"), Some("alpha".to_string()));
        assert_eq!(extract_ident(""), None);
    }

    #[test]
    fn scanner_finds_multiple_files() {
        let tmp = TempDir::new().unwrap();
        write_test_file(tmp.path(), "alpha.rs", "//! Alpha doc.\npub fn a() {}");
        write_test_file(tmp.path(), "beta.rs", "//! Beta doc.\npub fn b() {}");
        write_test_file(tmp.path(), "ignore.txt", "not rust");
        let mut s = SelfIntrospector::with_dir(tmp.path().to_path_buf());
        let n = s.scan(100);
        assert_eq!(n, 2);
        assert!(s.lookup("alpha").is_some());
        assert!(s.lookup("beta").is_some());
        assert_eq!(s.last_scan_cycle, 100);
    }

    #[test]
    fn search_finds_keyword_in_doc() {
        let tmp = TempDir::new().unwrap();
        write_test_file(
            tmp.path(),
            "metabolism.rs",
            "//! ATP energy pump.\npub fn drain() {}",
        );
        write_test_file(
            tmp.path(),
            "memory.rs",
            "//! Episodic memory.\npub fn recall() {}",
        );
        let mut s = SelfIntrospector::with_dir(tmp.path().to_path_buf());
        s.scan(0);
        let hits = s.search("ATP");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].module, "metabolism");
    }

    #[test]
    fn search_finds_keyword_in_function_name() {
        let tmp = TempDir::new().unwrap();
        write_test_file(
            tmp.path(),
            "x.rs",
            "//! mod\npub fn predictive_coding_step() {}",
        );
        let mut s = SelfIntrospector::with_dir(tmp.path().to_path_buf());
        s.scan(0);
        let hits = s.search("predictive");
        assert_eq!(hits.len(), 1);
    }

    #[test]
    fn artifact_renders_as_lesson() {
        let tmp = TempDir::new().unwrap();
        write_test_file(
            tmp.path(),
            "cell.rs",
            "//! PolarRecurrentCell — cognitive core.\npub fn forward() {}",
        );
        let art = SourceArtifact::parse(&tmp.path().join("cell.rs"), 0).unwrap();
        let lesson = art.as_lesson();
        assert!(lesson.contains("cell"));
        assert!(lesson.contains("PolarRecurrentCell"));
    }

    #[test]
    fn manifest_lists_all_modules() {
        let tmp = TempDir::new().unwrap();
        write_test_file(tmp.path(), "alpha.rs", "//! A");
        write_test_file(tmp.path(), "beta.rs", "//! B");
        let mut s = SelfIntrospector::with_dir(tmp.path().to_path_buf());
        s.scan(0);
        let m = s.manifest();
        assert!(m.contains("alpha"));
        assert!(m.contains("beta"));
        assert!(m.contains("Modules known: 2"));
    }

    #[test]
    fn as_lessons_returns_bounded_count() {
        let tmp = TempDir::new().unwrap();
        for i in 0..5 {
            write_test_file(
                tmp.path(),
                &format!("m{}.rs", i),
                &format!("//! Module {}\npub fn f() {{}}", i),
            );
        }
        let mut s = SelfIntrospector::with_dir(tmp.path().to_path_buf());
        s.scan(0);
        let lessons = s.as_lessons(3);
        assert_eq!(lessons.len(), 3);
    }

    #[test]
    fn nonexistent_dir_returns_zero() {
        let mut s = SelfIntrospector::with_dir(PathBuf::from("/no/such/path/exists"));
        let n = s.scan(0);
        assert_eq!(n, 0);
    }

    #[test]
    fn one_liner_is_short() {
        let tmp = TempDir::new().unwrap();
        write_test_file(tmp.path(), "x.rs",
            "//! First line of doc.\n//! Many more lines that are longer than the first one and really verbose and lengthy and so on.\npub fn f() {}");
        let art = SourceArtifact::parse(&tmp.path().join("x.rs"), 0).unwrap();
        let one = art.one_liner();
        assert!(one.contains("First line"));
    }
}
