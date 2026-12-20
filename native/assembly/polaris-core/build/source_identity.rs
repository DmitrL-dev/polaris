use std::collections::BTreeSet;
use std::fmt;
use std::fs::{File, Metadata, OpenOptions};
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

use sha2::{Digest, Sha256};

/// Domain of the source-receipts digest. v2 (CREF1): the receipt set is the core's own build inputs — Cargo.toml,
/// Cargo.lock, build.rs, this file, src/ and cuda/ — without the G0R study's binaries and frozen specs of v1.
const SOURCE_RECEIPT_DOMAIN: &[u8] = b"polaris:core:source-receipts:v2\0";
/// Build inputs that must exist as regular tracked files besides the src/ and cuda/ trees.
const REQUIRED_SOURCES: [&str; 4] = ["Cargo.toml", "Cargo.lock", "build.rs", "build/source_identity.rs"];

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SourceReceipt {
    pub source_path: String,
    pub content_sha256: String,
    pub content_length: u64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SourceAttestation {
    pub repository_head: String,
    pub source_tree_status: String,
    pub source_receipts_sha256: String,
    pub source_count: u64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SourceSnapshot {
    pub attestation: SourceAttestation,
    pub receipts: Vec<SourceReceipt>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SourceIdentityError(String);

impl fmt::Display for SourceIdentityError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for SourceIdentityError {}

#[derive(Clone, Debug, Eq, PartialEq)]
enum StableFileIdentity {
    #[cfg(unix)]
    Unix { device: u64, inode: u64 },
    #[cfg(not(unix))]
    Portable {
        length: u64,
        created_nanos: u128,
        modified_nanos: u128,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum StableMetadataIdentity {
    #[cfg(unix)]
    Unix {
        length: u64,
        mode: u32,
        uid: u32,
        gid: u32,
        links: u64,
        modified_seconds: i64,
        modified_nanos: i64,
        changed_seconds: i64,
        changed_nanos: i64,
    },
    #[cfg(not(unix))]
    Portable {
        length: u64,
        created_nanos: u128,
        modified_nanos: u128,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct SourceFileSeal {
    source_path: String,
    file_identity: StableFileIdentity,
    metadata_identity: StableMetadataIdentity,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct CapturedSourceSnapshot {
    snapshot: SourceSnapshot,
    file_seals: Vec<SourceFileSeal>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct CapturedBuildWiringSources {
    repository_head: String,
    source_tree_status: String,
    sources: Vec<(String, Vec<u8>)>,
    file_seals: Vec<SourceFileSeal>,
}

/// Keeps a non-portable file-identity/metadata baseline across all work done by
/// `build.rs`. The portable artifact identity remains `SourceSnapshot`; this
/// guard only rejects transient A -> B -> A mutations inside one build.
#[allow(dead_code)]
pub(crate) struct BuildSourceGuard {
    repository_root: PathBuf,
    captured: CapturedSourceSnapshot,
}

fn stable_open_options() -> OpenOptions {
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;

        #[cfg(any(target_os = "linux", target_os = "android"))]
        options.custom_flags(0o400000);
        #[cfg(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "freebsd",
            target_os = "dragonfly",
            target_os = "netbsd",
            target_os = "openbsd"
        ))]
        options.custom_flags(0x100);
    }
    options
}

#[cfg(unix)]
fn stable_file_identity(file: &File) -> Result<StableFileIdentity, SourceIdentityError> {
    use std::os::unix::fs::MetadataExt;

    let metadata = file
        .metadata()
        .map_err(|error| SourceIdentityError(format!("read opened file identity: {error}")))?;
    Ok(StableFileIdentity::Unix {
        device: metadata.dev(),
        inode: metadata.ino(),
    })
}

#[cfg(not(unix))]
fn stable_file_identity(file: &File) -> Result<StableFileIdentity, SourceIdentityError> {
    use std::time::UNIX_EPOCH;

    let metadata = file
        .metadata()
        .map_err(|error| SourceIdentityError(format!("read opened file identity: {error}")))?;
    let nanos = |value: std::io::Result<std::time::SystemTime>| {
        value
            .ok()
            .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
            .map_or(0, |duration| duration.as_nanos())
    };
    Ok(StableFileIdentity::Portable {
        length: metadata.len(),
        created_nanos: nanos(metadata.created()),
        modified_nanos: nanos(metadata.modified()),
    })
}

#[cfg(unix)]
fn stable_metadata_identity(metadata: &Metadata) -> StableMetadataIdentity {
    use std::os::unix::fs::MetadataExt;

    StableMetadataIdentity::Unix {
        length: metadata.len(),
        mode: metadata.mode(),
        uid: metadata.uid(),
        gid: metadata.gid(),
        links: metadata.nlink(),
        modified_seconds: metadata.mtime(),
        modified_nanos: metadata.mtime_nsec(),
        changed_seconds: metadata.ctime(),
        changed_nanos: metadata.ctime_nsec(),
    }
}

#[cfg(not(unix))]
fn stable_metadata_identity(metadata: &Metadata) -> StableMetadataIdentity {
    use std::time::UNIX_EPOCH;

    let nanos = |value: std::io::Result<std::time::SystemTime>| {
        value
            .ok()
            .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
            .map_or(0, |duration| duration.as_nanos())
    };
    StableMetadataIdentity::Portable {
        length: metadata.len(),
        created_nanos: nanos(metadata.created()),
        modified_nanos: nanos(metadata.modified()),
    }
}

pub fn discover_source_paths(repository_root: &Path) -> Result<Vec<String>, SourceIdentityError> {
    require_nested_git_context(repository_root)?;

    let tracked_output = git_output(repository_root, &["ls-files", "-z", "--", "."])?;
    let tracked_paths = parse_nul_paths(&tracked_output)?
        .into_iter()
        .filter(|path| is_identity_policy_path(path))
        .collect::<BTreeSet<_>>();
    let mut filesystem_paths = BTreeSet::new();
    for required in REQUIRED_SOURCES {
        require_regular_path(repository_root, required)?;
        filesystem_paths.insert(required.to_owned());
    }
    collect_regular_tree(
        repository_root,
        "src",
        TreePolicy::LibrarySource,
        &tracked_paths,
        &mut filesystem_paths,
    )?;
    collect_regular_tree(
        repository_root,
        "cuda",
        TreePolicy::TrackedCuda,
        &tracked_paths,
        &mut filesystem_paths,
    )?;
    if filesystem_paths != tracked_paths {
        let detail = filesystem_paths
            .difference(&tracked_paths)
            .next()
            .map(|path| format!("untracked inclusion {path}"))
            .or_else(|| {
                tracked_paths
                    .difference(&filesystem_paths)
                    .next()
                    .map(|path| format!("tracked path is missing or non-regular {path}"))
            })
            .unwrap_or_else(|| "unknown set difference".to_owned());
        return Err(SourceIdentityError(format!(
            "filesystem and Git tracked source sets differ: {detail}"
        )));
    }

    validate_git_index_flags(repository_root, &filesystem_paths)?;
    Ok(filesystem_paths.into_iter().collect())
}

fn discover_build_wiring_paths(repository_root: &Path) -> Result<Vec<String>, SourceIdentityError> {
    require_nested_git_context(repository_root)?;
    let tracked_output = git_output(repository_root, &["ls-files", "-z", "--", "src", "tests"])?;
    let tracked_paths = parse_nul_paths(&tracked_output)?
        .into_iter()
        .filter(|path| {
            (path.starts_with("src/") || path.starts_with("tests/")) && path.ends_with(".rs")
        })
        .collect::<BTreeSet<_>>();
    if tracked_paths.is_empty() {
        return Err(SourceIdentityError(
            "build wiring scanner has no tracked Rust inputs".to_owned(),
        ));
    }
    validate_git_index_flags(repository_root, &tracked_paths)?;
    Ok(tracked_paths.into_iter().collect())
}

fn capture_stable_source_state_with_hook<Hook>(
    repository_root: &Path,
    after_first_capture: Hook,
) -> Result<CapturedSourceSnapshot, SourceIdentityError>
where
    Hook: FnOnce(),
{
    let repository_root = repository_root.canonicalize().map_err(|error| {
        SourceIdentityError(format!(
            "cannot canonicalize repository root {}: {error}",
            repository_root.display()
        ))
    })?;
    let first = capture_source_snapshot_once(&repository_root)?;
    after_first_capture();
    let second = capture_source_snapshot_once(&repository_root)?;
    if first != second {
        return Err(SourceIdentityError(
            "source identity changed while capturing the stable build/runtime snapshot".to_owned(),
        ));
    }
    Ok(first)
}

fn capture_source_snapshot_once(
    repository_root: &Path,
) -> Result<CapturedSourceSnapshot, SourceIdentityError> {
    let paths_before = discover_source_paths(repository_root)?;
    let head_before = current_git_head(repository_root)?;
    let status_before = scoped_source_status(repository_root, &paths_before)?;
    let receipts = paths_before
        .iter()
        .map(|path| source_receipt(repository_root, path))
        .collect::<Result<Vec<_>, _>>()?;
    let file_seals = paths_before
        .iter()
        .map(|path| source_file_seal(repository_root, path))
        .collect::<Result<Vec<_>, _>>()?;
    let paths_after = discover_source_paths(repository_root)?;
    let head_after = current_git_head(repository_root)?;
    let status_after = scoped_source_status(repository_root, &paths_after)?;
    if paths_after != paths_before || head_after != head_before || status_after != status_before {
        return Err(SourceIdentityError(
            "Git HEAD, source set, or scoped status changed while capturing source identity"
                .to_owned(),
        ));
    }
    let source_receipts_sha256 = source_receipts_sha256(&receipts)?;
    let source_count = u64::try_from(receipts.len())
        .map_err(|_| SourceIdentityError("source receipt count overflows u64".to_owned()))?;
    Ok(CapturedSourceSnapshot {
        snapshot: SourceSnapshot {
            attestation: SourceAttestation {
                repository_head: head_before,
                source_tree_status: status_before,
                source_receipts_sha256,
                source_count,
            },
            receipts,
        },
        file_seals,
    })
}

#[allow(dead_code)]
impl BuildSourceGuard {
    pub(crate) fn acquire(repository_root: &Path) -> Result<Self, SourceIdentityError> {
        let repository_root = repository_root.canonicalize().map_err(|error| {
            SourceIdentityError(format!(
                "cannot canonicalize repository root {}: {error}",
                repository_root.display()
            ))
        })?;
        let captured = capture_stable_source_state_with_hook(&repository_root, || {})?;
        Ok(Self {
            repository_root,
            captured,
        })
    }

    pub(crate) fn repository_root(&self) -> &Path {
        &self.repository_root
    }

    pub(crate) fn snapshot(&self) -> &SourceSnapshot {
        &self.captured.snapshot
    }

    pub(crate) fn verify_unchanged(&self) -> Result<(), SourceIdentityError> {
        let current = capture_stable_source_state_with_hook(&self.repository_root, || {})?;
        if current != self.captured {
            return Err(SourceIdentityError(
                "source identity or transient file seal changed while build.rs held the build guard"
                    .to_owned(),
            ));
        }
        Ok(())
    }
}

fn current_git_head(repository_root: &Path) -> Result<String, SourceIdentityError> {
    let head = git_output(repository_root, &["rev-parse", "HEAD"])?;
    let head = String::from_utf8(head)
        .map_err(|error| SourceIdentityError(format!("Git HEAD is not UTF-8: {error}")))?;
    let head = head.trim_end_matches(['\r', '\n']).to_owned();
    if !matches!(head.len(), 40 | 64)
        || !head
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(SourceIdentityError(
            "Git HEAD is not a canonical object identifier".to_owned(),
        ));
    }
    Ok(head)
}

fn canonical_git_directory(
    repository_root: &Path,
    argument: &str,
) -> Result<PathBuf, SourceIdentityError> {
    let raw = git_output(repository_root, &["rev-parse", argument])?;
    let text = String::from_utf8(raw)
        .map_err(|error| SourceIdentityError(format!("Git directory is not UTF-8: {error}")))?;
    let text = text.trim_end_matches(['\r', '\n']);
    if text.is_empty() || text.contains(['\0', '\r', '\n']) {
        return Err(SourceIdentityError(
            "Git directory output is empty or noncanonical".to_owned(),
        ));
    }
    let path = PathBuf::from(text);
    let path = if path.is_absolute() {
        path
    } else {
        repository_root.join(path)
    };
    path.canonicalize().map_err(|error| {
        SourceIdentityError(format!(
            "cannot canonicalize Git directory {}: {error}",
            path.display()
        ))
    })
}

/// Returns the concrete Git files whose mutation can change the embedded
/// repository HEAD without changing any tracked source byte. Build scripts
/// must emit these as `rerun-if-changed` dependencies before caching source
/// identity in an executable.
pub fn git_identity_watch_paths(
    repository_root: &Path,
) -> Result<Vec<PathBuf>, SourceIdentityError> {
    require_nested_git_context(repository_root)?;
    let git_directory = canonical_git_directory(repository_root, "--absolute-git-dir")?;
    let common_directory = canonical_git_directory(repository_root, "--git-common-dir")?;
    let head = git_directory.join("HEAD");
    if !head.is_file() {
        return Err(SourceIdentityError(format!(
            "Git HEAD is not a regular file: {}",
            head.display()
        )));
    }
    let head = head
        .canonicalize()
        .map_err(|error| SourceIdentityError(format!("cannot canonicalize Git HEAD: {error}")))?;
    let head_text = std::fs::read_to_string(&head)
        .map_err(|error| SourceIdentityError(format!("cannot read Git HEAD: {error}")))?;
    let head_text = head_text.trim_end_matches(['\r', '\n']);
    if head_text.is_empty() || head_text.contains(['\0', '\r', '\n']) {
        return Err(SourceIdentityError(
            "Git HEAD content is empty or noncanonical".to_owned(),
        ));
    }

    let mut paths = BTreeSet::from([head]);
    let packed_refs = common_directory.join("packed-refs");
    if packed_refs.is_file() {
        paths.insert(packed_refs.canonicalize().map_err(|error| {
            SourceIdentityError(format!("cannot canonicalize packed-refs: {error}"))
        })?);
    }
    if let Some(reference) = head_text.strip_prefix("ref: ") {
        let reference_path = Path::new(reference);
        if !reference.starts_with("refs/")
            || reference_path.is_absolute()
            || !reference_path
                .components()
                .all(|component| matches!(component, Component::Normal(_)))
        {
            return Err(SourceIdentityError(
                "Git HEAD symbolic reference is noncanonical".to_owned(),
            ));
        }
        let loose_reference = common_directory.join(reference_path);
        if loose_reference.is_file() {
            paths.insert(loose_reference.canonicalize().map_err(|error| {
                SourceIdentityError(format!("cannot canonicalize active Git ref: {error}"))
            })?);
        } else if !packed_refs.is_file() {
            return Err(SourceIdentityError(
                "active Git ref has neither a loose file nor packed-refs".to_owned(),
            ));
        }
    } else if !matches!(head_text.len(), 40 | 64)
        || !head_text
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(SourceIdentityError(
            "detached Git HEAD is not a canonical object identifier".to_owned(),
        ));
    }
    Ok(paths.into_iter().collect())
}

fn scoped_source_status(
    repository_root: &Path,
    source_paths: &[String],
) -> Result<String, SourceIdentityError> {
    let mut command = Command::new("git");
    command
        .current_dir(repository_root)
        .args([
            "status",
            "--porcelain=v1",
            "-z",
            "--untracked-files=all",
            "--",
        ])
        .args(source_paths);
    let output = command
        .output()
        .map_err(|error| SourceIdentityError(format!("execute Git: {error}")))?;
    if !output.status.success() {
        return Err(SourceIdentityError(format!(
            "Git identity command failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        )));
    }
    if output.stdout.is_empty() {
        Ok("clean".to_owned())
    } else {
        Ok(format!("dirty:{:x}", Sha256::digest(&output.stdout)))
    }
}

fn source_receipt(
    repository_root: &Path,
    relative_path: &str,
) -> Result<SourceReceipt, SourceIdentityError> {
    source_receipt_and_bytes(repository_root, relative_path, false).map(|(receipt, _)| receipt)
}

fn source_file_seal(
    repository_root: &Path,
    relative_path: &str,
) -> Result<SourceFileSeal, SourceIdentityError> {
    require_no_symlink_components(repository_root, relative_path)?;
    let path = repository_root.join(relative_path);
    let initial_metadata = std::fs::symlink_metadata(&path)
        .map_err(|error| SourceIdentityError(format!("metadata {}: {error}", path.display())))?;
    if initial_metadata.file_type().is_symlink() || !initial_metadata.file_type().is_file() {
        return Err(SourceIdentityError(format!(
            "source seal target is not a regular non-symlink file: {relative_path}"
        )));
    }
    source_file_seal_from_open(repository_root, relative_path, &path, &initial_metadata)
}

fn source_file_seal_from_open(
    repository_root: &Path,
    relative_path: &str,
    path: &Path,
    initial_metadata: &Metadata,
) -> Result<SourceFileSeal, SourceIdentityError> {
    let file = stable_open_options().open(path).map_err(|error| {
        SourceIdentityError(format!("seal no-follow open {}: {error}", path.display()))
    })?;
    let opened_metadata = file.metadata().map_err(|error| {
        SourceIdentityError(format!("metadata seal-opened {}: {error}", path.display()))
    })?;
    let opened_identity = stable_file_identity(&file)?;
    if !opened_metadata.file_type().is_file()
        || !same_file_identity(initial_metadata, &opened_metadata)
    {
        return Err(SourceIdentityError(format!(
            "source changed before its transient seal was opened: {relative_path}"
        )));
    }
    canonical_source_file_seal(
        repository_root,
        relative_path,
        path,
        opened_identity,
        opened_metadata,
    )
}

fn canonical_source_file_seal(
    repository_root: &Path,
    relative_path: &str,
    path: &Path,
    opened_identity: StableFileIdentity,
    opened_metadata: Metadata,
) -> Result<SourceFileSeal, SourceIdentityError> {
    let canonical_path = path.canonicalize().map_err(|error| {
        SourceIdentityError(format!("canonicalize sealed {}: {error}", path.display()))
    })?;
    let canonical_relative = canonical_path
        .strip_prefix(repository_root)
        .map_err(|_| {
            SourceIdentityError(format!(
                "sealed source path escapes the canonical repository: {relative_path}"
            ))
        })
        .and_then(slash_relative_file_path)?;
    if canonical_relative != relative_path {
        return Err(SourceIdentityError(format!(
            "sealed source path changes identity after canonicalization: {relative_path}"
        )));
    }
    finish_source_file_seal(
        relative_path,
        &canonical_path,
        opened_identity,
        opened_metadata,
    )
}

fn finish_source_file_seal(
    relative_path: &str,
    canonical_path: &Path,
    opened_identity: StableFileIdentity,
    opened_metadata: Metadata,
) -> Result<SourceFileSeal, SourceIdentityError> {
    let canonical_file = stable_open_options()
        .open(canonical_path)
        .map_err(|error| {
            SourceIdentityError(format!(
                "reopen sealed {}: {error}",
                canonical_path.display()
            ))
        })?;
    let canonical_metadata = canonical_file.metadata().map_err(|error| {
        SourceIdentityError(format!(
            "metadata sealed {}: {error}",
            canonical_path.display()
        ))
    })?;
    finish_source_file_seal_metadata(
        relative_path,
        canonical_file,
        canonical_metadata,
        opened_identity,
        opened_metadata,
    )
}

fn finish_source_file_seal_metadata(
    relative_path: &str,
    canonical_file: File,
    canonical_metadata: Metadata,
    opened_identity: StableFileIdentity,
    opened_metadata: Metadata,
) -> Result<SourceFileSeal, SourceIdentityError> {
    if stable_file_identity(&canonical_file)? != opened_identity
        || stable_metadata_identity(&canonical_metadata)
            != stable_metadata_identity(&opened_metadata)
    {
        return Err(SourceIdentityError(format!(
            "source changed while its transient seal was captured: {relative_path}"
        )));
    }
    Ok(SourceFileSeal {
        source_path: relative_path.to_owned(),
        file_identity: opened_identity,
        metadata_identity: stable_metadata_identity(&opened_metadata),
    })
}

pub fn read_verified_source_bytes(
    repository_root: &Path,
    expected: &SourceReceipt,
) -> Result<Vec<u8>, SourceIdentityError> {
    let repository_root = repository_root.canonicalize().map_err(|error| {
        SourceIdentityError(format!(
            "cannot canonicalize repository root {}: {error}",
            repository_root.display()
        ))
    })?;
    let (actual, bytes) = source_receipt_and_bytes(&repository_root, &expected.source_path, true)?;
    if actual != *expected {
        return Err(SourceIdentityError(format!(
            "source bytes differ from the captured receipt: {}",
            expected.source_path
        )));
    }
    Ok(bytes)
}

/// Returns the exact Rust read-set already present in an attested snapshot.
///
/// Build-time scanners must consume this list instead of walking `src/` or
/// `tests/`, otherwise an excluded or untracked file could affect the build
/// without changing the embedded source identity.
#[allow(dead_code)]
pub(crate) fn read_verified_rust_sources(
    repository_root: &Path,
    snapshot: &SourceSnapshot,
) -> Result<Vec<(String, Vec<u8>)>, SourceIdentityError> {
    snapshot
        .receipts
        .iter()
        .filter(|receipt| {
            receipt.source_path.starts_with("src/") && receipt.source_path.ends_with(".rs")
        })
        .map(|receipt| {
            read_verified_source_bytes(repository_root, receipt)
                .map(|bytes| (receipt.source_path.clone(), bytes))
        })
        .collect()
}

/// Captures the legacy build-time wiring scanner inputs separately from the
/// Stage-A scientific source identity. Only Git-tracked Rust files are read;
/// the two-pass file seals reject transient mutation while the bytes are
/// collected, and untracked files cannot influence the build.
pub(crate) fn read_stable_build_wiring_sources(
    repository_root: &Path,
) -> Result<Vec<(String, Vec<u8>)>, SourceIdentityError> {
    let repository_root = repository_root.canonicalize().map_err(|error| {
        SourceIdentityError(format!(
            "cannot canonicalize repository root {}: {error}",
            repository_root.display()
        ))
    })?;
    let first = capture_build_wiring_sources_once(&repository_root)?;
    let second = capture_build_wiring_sources_once(&repository_root)?;
    if first != second {
        return Err(SourceIdentityError(
            "build wiring source identity changed during stable capture".to_owned(),
        ));
    }
    Ok(first.sources)
}

fn capture_build_wiring_sources_once(
    repository_root: &Path,
) -> Result<CapturedBuildWiringSources, SourceIdentityError> {
    let paths_before = discover_build_wiring_paths(repository_root)?;
    let head_before = current_git_head(repository_root)?;
    let status_before = scoped_source_status(repository_root, &paths_before)?;
    let sources = paths_before
        .iter()
        .map(|path| {
            source_receipt_and_bytes(repository_root, path, true)
                .map(|(_, bytes)| (path.clone(), bytes))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let file_seals = paths_before
        .iter()
        .map(|path| source_file_seal(repository_root, path))
        .collect::<Result<Vec<_>, _>>()?;
    finish_build_wiring_capture(
        repository_root,
        paths_before,
        head_before,
        status_before,
        sources,
        file_seals,
    )
}

fn finish_build_wiring_capture(
    repository_root: &Path,
    paths_before: Vec<String>,
    head_before: String,
    status_before: String,
    sources: Vec<(String, Vec<u8>)>,
    file_seals: Vec<SourceFileSeal>,
) -> Result<CapturedBuildWiringSources, SourceIdentityError> {
    let paths_after = discover_build_wiring_paths(repository_root)?;
    let head_after = current_git_head(repository_root)?;
    let status_after = scoped_source_status(repository_root, &paths_after)?;
    if paths_after != paths_before || head_after != head_before || status_after != status_before {
        return Err(SourceIdentityError(
            "Git HEAD, wiring source set, or scoped status changed during build scanner capture"
                .to_owned(),
        ));
    }
    Ok(CapturedBuildWiringSources {
        repository_head: head_before,
        source_tree_status: status_before,
        sources,
        file_seals,
    })
}

fn source_receipt_and_bytes(
    repository_root: &Path,
    relative_path: &str,
    retain_bytes: bool,
) -> Result<(SourceReceipt, Vec<u8>), SourceIdentityError> {
    source_receipt_and_bytes_with_hook(repository_root, relative_path, retain_bytes, || Ok(()))
}

fn source_receipt_and_bytes_with_hook<Hook>(
    repository_root: &Path,
    relative_path: &str,
    retain_bytes: bool,
    before_open: Hook,
) -> Result<(SourceReceipt, Vec<u8>), SourceIdentityError>
where
    Hook: FnOnce() -> std::io::Result<()>,
{
    source_receipt_and_bytes_with_options(
        repository_root,
        relative_path,
        retain_bytes,
        None,
        before_open,
    )
}

fn read_source_chunk_retrying<Reader: Read>(
    reader: &mut Reader,
    buffer: &mut [u8],
    path: &Path,
) -> Result<usize, SourceIdentityError> {
    loop {
        match reader.read(buffer) {
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Ok(count) => return Ok(count),
            Err(error) => {
                return Err(SourceIdentityError(format!(
                    "read {}: {error}",
                    path.display()
                )))
            }
        }
    }
}
fn source_receipt_and_bytes_with_options<Hook>(
    repository_root: &Path,
    relative_path: &str,
    retain_bytes: bool,
    maximum_length: Option<u64>,
    before_open: Hook,
) -> Result<(SourceReceipt, Vec<u8>), SourceIdentityError>
where
    Hook: FnOnce() -> std::io::Result<()>,
{
    require_no_symlink_components(repository_root, relative_path)?;
    let path = repository_root.join(relative_path);
    let initial_metadata = std::fs::symlink_metadata(&path)
        .map_err(|error| SourceIdentityError(format!("metadata {}: {error}", path.display())))?;
    if initial_metadata.file_type().is_symlink() || !initial_metadata.file_type().is_file() {
        return Err(SourceIdentityError(format!(
            "source is not a regular non-symlink file: {relative_path}"
        )));
    }
    let preflight_file = stable_open_options().open(&path).map_err(|error| {
        SourceIdentityError(format!(
            "preflight no-follow open {}: {error}",
            path.display()
        ))
    })?;
    let preflight_metadata = preflight_file.metadata().map_err(|error| {
        SourceIdentityError(format!(
            "metadata preflight-opened {}: {error}",
            path.display()
        ))
    })?;
    if !preflight_metadata.file_type().is_file()
        || !same_file_identity(&initial_metadata, &preflight_metadata)
    {
        return Err(SourceIdentityError(format!(
            "source identity changed between inspection and preflight open: {relative_path}"
        )));
    }
    let initial_identity = stable_file_identity(&preflight_file)?;
    drop(preflight_file);
    before_open().map_err(|error| {
        SourceIdentityError(format!(
            "source pre-open mutation hook failed for {relative_path}: {error}"
        ))
    })?;

    let mut file = stable_open_options().open(&path).map_err(|error| {
        SourceIdentityError(format!("stable no-follow open {}: {error}", path.display()))
    })?;
    let opened_metadata = file.metadata().map_err(|error| {
        SourceIdentityError(format!("metadata opened {}: {error}", path.display()))
    })?;
    if let Some(maximum) = maximum_length {
        if opened_metadata.len() > maximum {
            return Err(SourceIdentityError(format!(
                "stable file length {} exceeds the {maximum} byte maximum",
                opened_metadata.len()
            )));
        }
    }
    let opened_identity = stable_file_identity(&file)?;
    if !opened_metadata.file_type().is_file()
        || !same_file_identity(&initial_metadata, &opened_metadata)
        || opened_identity != initial_identity
    {
        return Err(SourceIdentityError(format!(
            "source file identity changed before stable open: {relative_path}"
        )));
    }

    let canonical_path = path.canonicalize().map_err(|error| {
        SourceIdentityError(format!("canonicalize opened {}: {error}", path.display()))
    })?;
    let canonical_relative = canonical_path
        .strip_prefix(repository_root)
        .map_err(|_| {
            SourceIdentityError(format!(
                "source path escapes the canonical repository: {relative_path}"
            ))
        })
        .and_then(slash_relative_file_path)?;
    if canonical_relative != relative_path {
        return Err(SourceIdentityError(format!(
            "source path changes identity after canonicalization: {relative_path}"
        )));
    }
    let canonical_metadata = std::fs::symlink_metadata(&canonical_path).map_err(|error| {
        SourceIdentityError(format!(
            "metadata canonical source {}: {error}",
            canonical_path.display()
        ))
    })?;
    if canonical_metadata.file_type().is_symlink()
        || !canonical_metadata.file_type().is_file()
        || !same_file_identity(&opened_metadata, &canonical_metadata)
    {
        return Err(SourceIdentityError(format!(
            "source identity changed before canonical verification: {relative_path}"
        )));
    }
    let canonical_file = stable_open_options()
        .open(&canonical_path)
        .map_err(|error| {
            SourceIdentityError(format!(
                "reopen canonical source {}: {error}",
                canonical_path.display()
            ))
        })?;
    if stable_file_identity(&canonical_file)? != opened_identity {
        return Err(SourceIdentityError(format!(
            "opened source identity differs from its canonical path: {relative_path}"
        )));
    }

    let mut digest = Sha256::new();
    let mut content_length = 0_u64;
    let mut retained = Vec::new();
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        let count = read_source_chunk_retrying(&mut file, &mut buffer, &canonical_path)?;
        if count == 0 {
            break;
        }
        content_length = content_length
            .checked_add(
                u64::try_from(count)
                    .map_err(|_| SourceIdentityError("source length overflows u64".to_owned()))?,
            )
            .ok_or_else(|| SourceIdentityError("source length overflows u64".to_owned()))?;
        if maximum_length.is_some_and(|maximum| content_length > maximum) {
            return Err(SourceIdentityError(format!(
                "stable file length exceeds the {} byte maximum",
                maximum_length.expect("checked Some")
            )));
        }
        digest.update(&buffer[..count]);
        if retain_bytes {
            retained.extend_from_slice(&buffer[..count]);
        }
    }
    let final_opened_metadata = file.metadata().map_err(|error| {
        SourceIdentityError(format!("metadata {}: {error}", canonical_path.display()))
    })?;
    require_no_symlink_components(repository_root, relative_path)?;
    let final_path_metadata = std::fs::symlink_metadata(&canonical_path).map_err(|error| {
        SourceIdentityError(format!("metadata {}: {error}", canonical_path.display()))
    })?;
    let final_canonical = canonical_path.canonicalize().map_err(|error| {
        SourceIdentityError(format!(
            "canonicalize {} after hashing: {error}",
            canonical_path.display()
        ))
    })?;
    let final_path_file = stable_open_options()
        .open(&canonical_path)
        .map_err(|error| {
            SourceIdentityError(format!(
                "final reopen source {}: {error}",
                canonical_path.display()
            ))
        })?;
    if final_path_metadata.file_type().is_symlink()
        || !final_path_metadata.file_type().is_file()
        || !same_file_identity(&opened_metadata, &final_opened_metadata)
        || stable_file_identity(&file)? != opened_identity
        || !same_file_identity(&opened_metadata, &final_path_metadata)
        || stable_file_identity(&final_path_file)? != opened_identity
        || content_length != opened_metadata.len()
        || final_canonical != canonical_path
    {
        return Err(SourceIdentityError(format!(
            "source changed while its exact receipt was streamed: {relative_path}"
        )));
    }
    Ok((
        SourceReceipt {
            source_path: relative_path.to_owned(),
            content_sha256: format!("{:x}", digest.finalize()),
            content_length,
        },
        retained,
    ))
}

fn require_no_symlink_components(
    repository_root: &Path,
    relative_path: &str,
) -> Result<(), SourceIdentityError> {
    validate_relative_source_path(relative_path)?;
    let components = relative_path.split('/').collect::<Vec<_>>();
    let mut current = repository_root.to_path_buf();
    for (index, component) in components.iter().enumerate() {
        current.push(component);
        let metadata = std::fs::symlink_metadata(&current).map_err(|error| {
            SourceIdentityError(format!("metadata {}: {error}", current.display()))
        })?;
        if metadata.file_type().is_symlink() {
            return Err(SourceIdentityError(format!(
                "source path contains a symlink component: {relative_path}"
            )));
        }
        let is_final = index + 1 == components.len();
        if (is_final && !metadata.file_type().is_file())
            || (!is_final && !metadata.file_type().is_dir())
        {
            return Err(SourceIdentityError(format!(
                "source path contains a non-regular component: {relative_path}"
            )));
        }
    }
    Ok(())
}

fn slash_relative_file_path(path: &Path) -> Result<String, SourceIdentityError> {
    let value = path
        .components()
        .map(|component| match component {
            Component::Normal(part) => part
                .to_str()
                .map(str::to_owned)
                .ok_or_else(|| SourceIdentityError("source path is not UTF-8".to_owned())),
            _ => Err(SourceIdentityError(
                "source path is not canonical repository-relative".to_owned(),
            )),
        })
        .collect::<Result<Vec<_>, _>>()?
        .join("/");
    validate_relative_source_path(&value)?;
    Ok(value)
}

#[cfg(unix)]
fn same_file_identity(left: &Metadata, right: &Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;

    left.dev() == right.dev()
        && left.ino() == right.ino()
        && left.len() == right.len()
        && left.mtime() == right.mtime()
        && left.mtime_nsec() == right.mtime_nsec()
        && left.ctime() == right.ctime()
        && left.ctime_nsec() == right.ctime_nsec()
}

#[cfg(not(unix))]
fn same_file_identity(left: &Metadata, right: &Metadata) -> bool {
    left.len() == right.len()
        && left.modified().ok() == right.modified().ok()
        && left.created().ok() == right.created().ok()
}

fn require_nested_git_context(repository_root: &Path) -> Result<(), SourceIdentityError> {
    let repository_root = repository_root.canonicalize().map_err(|error| {
        SourceIdentityError(format!(
            "cannot canonicalize repository root {}: {error}",
            repository_root.display()
        ))
    })?;
    match std::fs::symlink_metadata(repository_root.join(".git")) {
        Ok(_) => {
            return Err(SourceIdentityError(
                "Stage-A crate root contains a nested Git control path".to_owned(),
            ))
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => {
            return Err(SourceIdentityError(format!(
                "cannot inspect Stage-A crate Git boundary: {error}"
            )))
        }
    }
    let worktree = git_output(&repository_root, &["rev-parse", "--show-toplevel"])?;
    let worktree = String::from_utf8(worktree)
        .map_err(|error| SourceIdentityError(format!("Git worktree is not UTF-8: {error}")))?;
    let worktree = worktree.trim_end_matches(['\r', '\n']);
    let worktree = Path::new(worktree).canonicalize().map_err(|error| {
        SourceIdentityError(format!(
            "cannot canonicalize Git worktree {worktree}: {error}"
        ))
    })?;
    let relative = repository_root.strip_prefix(&worktree).map_err(|_| {
        SourceIdentityError("Stage-A crate is outside the resolved Git worktree".to_owned())
    })?;
    let expected_prefix = slash_relative_path(relative)?;
    let actual_prefix = git_output(&repository_root, &["rev-parse", "--show-prefix"])?;
    let actual_prefix = String::from_utf8(actual_prefix)
        .map_err(|error| SourceIdentityError(format!("Git prefix is not UTF-8: {error}")))?;
    if actual_prefix.trim_end_matches(['\r', '\n']) != expected_prefix {
        return Err(SourceIdentityError(
            "Git crate prefix disagrees with the canonical nested repository path".to_owned(),
        ));
    }
    Ok(())
}

fn slash_relative_path(path: &Path) -> Result<String, SourceIdentityError> {
    let mut parts = Vec::new();
    for component in path.components() {
        match component {
            Component::Normal(part) => {
                let part = part.to_str().ok_or_else(|| {
                    SourceIdentityError("repository path is not UTF-8".to_owned())
                })?;
                parts.push(part);
            }
            _ => {
                return Err(SourceIdentityError(
                    "repository path is not canonical".to_owned(),
                ))
            }
        }
    }
    if parts.is_empty() {
        Ok(String::new())
    } else {
        Ok(format!("{}/", parts.join("/")))
    }
}

fn require_regular_path(
    repository_root: &Path,
    relative_path: &str,
) -> Result<(), SourceIdentityError> {
    validate_relative_source_path(relative_path)?;
    let path = repository_root.join(relative_path);
    let metadata = std::fs::symlink_metadata(&path).map_err(|error| {
        SourceIdentityError(format!(
            "required source {} is unavailable: {error}",
            path.display()
        ))
    })?;
    if metadata.file_type().is_symlink() || !metadata.file_type().is_file() {
        return Err(SourceIdentityError(format!(
            "required source is not a regular non-symlink file: {relative_path}"
        )));
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum TreePolicy {
    LibrarySource,
    TrackedCuda,
}

fn collect_regular_tree(
    repository_root: &Path,
    relative_directory: &str,
    policy: TreePolicy,
    tracked_paths: &BTreeSet<String>,
    sink: &mut BTreeSet<String>,
) -> Result<(), SourceIdentityError> {
    let directory = repository_root.join(relative_directory);
    let metadata = std::fs::symlink_metadata(&directory).map_err(|error| {
        SourceIdentityError(format!(
            "identity source directory {} is unavailable: {error}",
            directory.display()
        ))
    })?;
    if metadata.file_type().is_symlink() || !metadata.file_type().is_dir() {
        return Err(SourceIdentityError(format!(
            "identity source directory is not a regular directory: {relative_directory}"
        )));
    }
    let mut entries = std::fs::read_dir(&directory)
        .map_err(|error| SourceIdentityError(format!("read {}: {error}", directory.display())))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| SourceIdentityError(format!("read {}: {error}", directory.display())))?;
    entries.sort_by_key(|entry| entry.file_name());
    for entry in entries {
        let file_name = entry.file_name().into_string().map_err(|_| {
            SourceIdentityError(format!(
                "identity source path below {relative_directory} is not UTF-8"
            ))
        })?;
        let relative_path = format!("{relative_directory}/{file_name}");
        if matches!(policy, TreePolicy::LibrarySource) && relative_path == "src/bin" {
            continue;
        }
        let metadata = std::fs::symlink_metadata(entry.path()).map_err(|error| {
            SourceIdentityError(format!("metadata {}: {error}", entry.path().display()))
        })?;
        let tracked_or_candidate = match policy {
            TreePolicy::LibrarySource => true,
            TreePolicy::TrackedCuda => {
                tracked_paths.contains(&relative_path)
                    || tracked_paths
                        .iter()
                        .any(|path| path.starts_with(&format!("{relative_path}/")))
                    || is_untracked_cuda_build_input(&relative_path)
            }
        };
        if metadata.file_type().is_symlink() {
            if !tracked_or_candidate {
                continue;
            }
            return Err(SourceIdentityError(format!(
                "identity source tree contains a symlink: {relative_path}"
            )));
        }
        if metadata.file_type().is_dir() {
            collect_regular_tree(repository_root, &relative_path, policy, tracked_paths, sink)?;
        } else if metadata.file_type().is_file() {
            if tracked_or_candidate {
                validate_relative_source_path(&relative_path)?;
                sink.insert(relative_path);
            }
        } else {
            if !tracked_or_candidate {
                continue;
            }
            return Err(SourceIdentityError(format!(
                "identity source tree contains a non-regular entry: {relative_path}"
            )));
        }
    }
    Ok(())
}

fn is_untracked_cuda_build_input(path: &str) -> bool {
    let file_name = path.rsplit('/').next().unwrap_or(path);
    if matches!(
        file_name,
        "CMakeLists.txt" | "Makefile" | "makefile" | "GNUmakefile"
    ) {
        return true;
    }
    let Some((_, extension)) = file_name.rsplit_once('.') else {
        return false;
    };
    matches!(
        extension.to_ascii_lowercase().as_str(),
        "cu" | "cuh"
            | "c"
            | "cc"
            | "cpp"
            | "h"
            | "hpp"
            | "ptx"
            | "cmake"
            | "mk"
            | "sh"
            | "ps1"
            | "py"
    )
}

fn is_identity_policy_path(path: &str) -> bool {
    REQUIRED_SOURCES.contains(&path)
        || (path.starts_with("src/") && !path.starts_with("src/bin/"))
        || path.starts_with("cuda/")
}

fn git_output(repository_root: &Path, arguments: &[&str]) -> Result<Vec<u8>, SourceIdentityError> {
    let output = Command::new("git")
        .current_dir(repository_root)
        .args(arguments)
        .output()
        .map_err(|error| SourceIdentityError(format!("execute Git: {error}")))?;
    if !output.status.success() {
        return Err(SourceIdentityError(format!(
            "Git identity command failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        )));
    }
    Ok(output.stdout)
}

fn parse_nul_paths(output: &[u8]) -> Result<Vec<String>, SourceIdentityError> {
    if output.last().is_some_and(|byte| *byte != 0) {
        return Err(SourceIdentityError(
            "Git NUL-delimited path output is truncated".to_owned(),
        ));
    }
    output
        .split(|byte| *byte == 0)
        .filter(|bytes| !bytes.is_empty())
        .map(|bytes| {
            let path = String::from_utf8(bytes.to_vec()).map_err(|error| {
                SourceIdentityError(format!("Git source path is not UTF-8: {error}"))
            })?;
            validate_relative_source_path(&path)?;
            Ok(path)
        })
        .collect()
}

fn validate_git_index_flags(
    repository_root: &Path,
    expected_paths: &BTreeSet<String>,
) -> Result<(), SourceIdentityError> {
    let mut command = Command::new("git");
    command
        .current_dir(repository_root)
        .args(["ls-files", "-v", "-z", "--"])
        .args(expected_paths);
    let output = command
        .output()
        .map_err(|error| SourceIdentityError(format!("execute Git: {error}")))?;
    if !output.status.success() {
        return Err(SourceIdentityError(format!(
            "Git identity command failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        )));
    }
    let mut actual_paths = BTreeSet::new();
    for record in output
        .stdout
        .split(|byte| *byte == 0)
        .filter(|item| !item.is_empty())
    {
        if record.len() < 3 || record[1] != b' ' {
            return Err(SourceIdentityError(
                "Git index flag output is noncanonical".to_owned(),
            ));
        }
        let path = String::from_utf8(record[2..].to_vec()).map_err(|error| {
            SourceIdentityError(format!("Git source path is not UTF-8: {error}"))
        })?;
        if record[0].is_ascii_lowercase() {
            return Err(SourceIdentityError(format!(
                "tracked source has forbidden assume-unchanged state: {path}"
            )));
        }
        if record[0] == b'S' {
            return Err(SourceIdentityError(format!(
                "tracked source has forbidden skip-worktree state: {path}"
            )));
        }
        actual_paths.insert(path);
    }
    if &actual_paths != expected_paths {
        return Err(SourceIdentityError(
            "Git index flag inventory differs from the exact source set".to_owned(),
        ));
    }
    Ok(())
}

pub fn source_receipts_sha256(receipts: &[SourceReceipt]) -> Result<String, SourceIdentityError> {
    if receipts.is_empty() {
        return Err(SourceIdentityError(
            "source receipt inventory cannot be empty".to_owned(),
        ));
    }
    if !receipts
        .windows(2)
        .all(|pair| pair[0].source_path < pair[1].source_path)
    {
        return Err(SourceIdentityError(
            "source receipts are not an exact sorted path set".to_owned(),
        ));
    }

    let mut digest = Sha256::new();
    digest.update(SOURCE_RECEIPT_DOMAIN);
    update_length(
        &mut digest,
        u64::try_from(receipts.len())
            .map_err(|_| SourceIdentityError("source receipt count overflows u64".to_owned()))?,
    );
    for receipt in receipts {
        validate_relative_source_path(&receipt.source_path)?;
        let content_sha256 = decode_sha256(&receipt.content_sha256)?;
        update_bytes(&mut digest, receipt.source_path.as_bytes())?;
        update_length(&mut digest, receipt.content_length);
        digest.update(content_sha256);
    }
    Ok(format!("{:x}", digest.finalize()))
}

fn update_length(digest: &mut Sha256, value: u64) {
    digest.update(value.to_le_bytes());
}

fn update_bytes(digest: &mut Sha256, bytes: &[u8]) -> Result<(), SourceIdentityError> {
    let length = u64::try_from(bytes.len())
        .map_err(|_| SourceIdentityError("identity field length overflows u64".to_owned()))?;
    update_length(digest, length);
    digest.update(bytes);
    Ok(())
}

fn validate_relative_source_path(path: &str) -> Result<(), SourceIdentityError> {
    if path.is_empty()
        || path.contains(['\0', '\\'])
        || path.starts_with('/')
        || path.ends_with('/')
        || path
            .split('/')
            .any(|part| part.is_empty() || matches!(part, "." | ".."))
        || path.as_bytes().get(1) == Some(&b':')
    {
        return Err(SourceIdentityError(format!(
            "source path is not canonical repository-relative UTF-8: {path:?}"
        )));
    }
    Ok(())
}

fn decode_sha256(value: &str) -> Result<[u8; 32], SourceIdentityError> {
    if value.len() != 64
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(SourceIdentityError(
            "source SHA-256 is not canonical lowercase hex".to_owned(),
        ));
    }
    let mut decoded = [0_u8; 32];
    for (slot, digits) in decoded.iter_mut().zip(value.as_bytes().chunks_exact(2)) {
        let nibble = |digit: u8| {
            if digit.is_ascii_digit() {
                digit - b'0'
            } else {
                digit - b'a' + 10
            }
        };
        *slot = (nibble(digits[0]) << 4) | nibble(digits[1]);
    }
    Ok(decoded)
}

