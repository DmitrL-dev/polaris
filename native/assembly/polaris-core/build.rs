//! Build script for Polaris CUDA kernels.
//!
//! When the `cuda-kernels` feature is enabled, this compiles all `cuda/*.cu`
//! sources into a single static library linked via FFI declarations in
//! `src/cuda_bridge.rs`.
//!
//! Sprint #257 Omega Transition extension:
//!   - Multi-file `cuda/` compilation (separate .cu files per concern)
//!   - Future kernels (conscience_projector.cu, tt_decompose.cu, etc.)
//!     дrop into `cuda/` directory and are auto-picked up.
//!
//! Requirements:
//!   - CUDA Toolkit installed (nvcc in PATH or CUDA_PATH set)
//!   - SM architecture matching your GPU (default: sm_89 for RTX 4060 Ada)

#[path = "build/source_identity.rs"]
mod source_identity;

const BUILD_IDENTITY_ENVIRONMENT: &[&str] = &[
    "CARGO",
    "RUSTC",
    "RUSTC_WRAPPER",
    "RUSTC_WORKSPACE_WRAPPER",
    "RUSTFLAGS",
    "CARGO_ENCODED_RUSTFLAGS",
    "TARGET",
    "HOST",
    "PROFILE",
    "OPT_LEVEL",
    "DEBUG",
    "CARGO_INCREMENTAL",
    "CARGO_CFG_TARGET_ARCH",
    "CARGO_CFG_TARGET_OS",
    "CARGO_CFG_TARGET_ENV",
    "CARGO_CFG_TARGET_ABI",
    "CARGO_CFG_TARGET_FEATURE",
    "PATH",
    "CC",
    "CXX",
    "AR",
    "CFLAGS",
    "CXXFLAGS",
    "CUDA_PATH",
    "POLARIS_CUDA_ARCH",
    "CUDAHOSTCXX",
    "LIB",
    "INCLUDE",
];

fn manifest_key(line: &str) -> Result<Option<&str>, String> {
    let Some((key, _)) = line.split_once('=') else {
        return Ok(None);
    };
    let key = key.trim();
    if key.is_empty()
        || !key
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'+' | b'.'))
    {
        return Err(format!("unsupported Cargo manifest key syntax: {key:?}"));
    }
    Ok(Some(key))
}

fn parse_declared_feature_names(manifest: &str) -> Result<Vec<String>, String> {
    use std::collections::BTreeSet;

    let mut section = String::new();
    let mut explicit_features = BTreeSet::new();
    let mut optional_dependencies = BTreeSet::new();
    let mut feature_body = String::new();

    for raw_line in manifest.lines() {
        let line = raw_line.split('#').next().unwrap_or_default().trim();
        if line.starts_with('[') && line.ends_with(']') {
            section = line
                .trim_start_matches('[')
                .trim_end_matches(']')
                .trim()
                .to_owned();
            continue;
        }
        if line.is_empty() {
            continue;
        }

        if section == "features" {
            feature_body.push_str(line);
            feature_body.push('\n');
            if let Some(feature) = manifest_key(line)? {
                if !explicit_features.insert(feature.to_owned()) {
                    return Err(format!("duplicate Cargo feature declaration: {feature}"));
                }
            }
        } else if (section == "dependencies" || section.ends_with(".dependencies"))
            && line.contains("optional = true")
        {
            if let Some(dependency) = manifest_key(line)? {
                optional_dependencies.insert(dependency.to_owned());
            }
        }
    }

    if explicit_features.is_empty() {
        return Err("Cargo.toml has no [features] declarations".to_owned());
    }
    for dependency in optional_dependencies {
        let explicit_dependency_reference = format!("\"dep:{dependency}\"");
        let explicit_dependency_reference_single = format!("'dep:{dependency}'");
        if !feature_body.contains(&explicit_dependency_reference)
            && !feature_body.contains(&explicit_dependency_reference_single)
        {
            explicit_features.insert(dependency);
        }
    }
    Ok(explicit_features.into_iter().collect())
}

fn cargo_feature_environment_name(feature: &str) -> String {
    let mut name = String::from("CARGO_FEATURE_");
    for character in feature.chars() {
        if character == '-' {
            name.push('_');
        } else {
            name.extend(character.to_uppercase());
        }
    }
    name
}

fn resolve_enabled_feature_names<I>(
    declared_features: &[String],
    environment: I,
) -> Result<Vec<String>, String>
where
    I: IntoIterator<Item = (String, String)>,
{
    use std::collections::BTreeMap;

    let mut declared_by_environment = BTreeMap::new();
    for feature in declared_features {
        let environment_name = cargo_feature_environment_name(feature);
        if let Some(previous) =
            declared_by_environment.insert(environment_name.clone(), feature.clone())
        {
            return Err(format!(
                "Cargo features {previous:?} and {feature:?} map to the same Cargo environment name {environment_name}"
            ));
        }
    }

    let mut enabled = Vec::new();
    for (name, value) in environment {
        if !name.starts_with("CARGO_FEATURE_") {
            continue;
        }
        if value != "1" {
            return Err(format!(
                "enabled Cargo feature environment variable {name} has noncanonical value"
            ));
        }
        let feature = declared_by_environment
            .get(&name)
            .ok_or_else(|| format!("enabled Cargo feature {name} is not declared by Cargo.toml"))?;
        enabled.push(feature.clone());
    }
    enabled.sort();
    enabled.dedup();
    Ok(enabled)
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut encoded = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        encoded.push(char::from(HEX[usize::from(byte >> 4)]));
        encoded.push(char::from(HEX[usize::from(byte & 0x0f)]));
    }
    encoded
}

fn exact_tool_version(environment_name: &str, label: &str) -> Result<Vec<u8>, String> {
    let program = std::env::var_os(environment_name)
        .ok_or_else(|| format!("{environment_name} is absent while capturing {label} identity"))?;
    let output = std::process::Command::new(program)
        .args(["--version", "--verbose"])
        .output()
        .map_err(|error| format!("failed to execute build-time {label}: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "build-time {label} --version --verbose failed: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    if output.stdout.is_empty() {
        return Err(format!(
            "build-time {label} --version --verbose produced no stdout"
        ));
    }
    Ok(output.stdout)
}

fn emit_build_identity() -> Result<source_identity::BuildSourceGuard, String> {
    let manifest_path = std::env::var("CARGO_MANIFEST_PATH")
        .map_err(|error| format!("CARGO_MANIFEST_PATH is unavailable: {error}"))?;
    let manifest_path = std::path::Path::new(&manifest_path);
    let repository_root = manifest_path
        .parent()
        .ok_or_else(|| "CARGO_MANIFEST_PATH has no parent directory".to_owned())?;
    let source_guard = source_identity::BuildSourceGuard::acquire(repository_root)
        .map_err(|error| format!("cannot acquire exact build-time source guard: {error}"))?;
    let repository_root = source_guard.repository_root();
    let source_snapshot = source_guard.snapshot();
    let manifest_receipt = source_snapshot
        .receipts
        .iter()
        .find(|receipt| receipt.source_path == "Cargo.toml")
        .ok_or_else(|| "captured source identity has no Cargo.toml receipt".to_owned())?;
    let manifest = source_identity::read_verified_source_bytes(repository_root, manifest_receipt)
        .map_err(|error| format!("cannot read receipt-bound Cargo.toml: {error}"))?;
    let manifest =
        String::from_utf8(manifest).map_err(|error| format!("Cargo.toml is not UTF-8: {error}"))?;
    let declared_features = parse_declared_feature_names(&manifest)?;
    let enabled_features = resolve_enabled_feature_names(&declared_features, std::env::vars())?;
    let rustc_version = exact_tool_version("RUSTC", "rustc")?;
    let cargo_version = exact_tool_version("CARGO", "cargo")?;
    let target =
        std::env::var("TARGET").map_err(|error| format!("TARGET is unavailable: {error}"))?;
    if target.is_empty() || target.contains(['\0', '\n', '\r']) {
        return Err("TARGET is empty or noncanonical".to_owned());
    }
    let declared_payload = declared_features.join("\0");
    let enabled_payload = enabled_features.join("\0");
    let default_feature_active = enabled_features
        .binary_search(&"default".to_owned())
        .is_ok();

    println!(
        "cargo:rustc-env=POLARIS_BUILD_RUSTC_VERSION_VERBOSE_HEX={}",
        hex_encode(&rustc_version)
    );
    println!(
        "cargo:rustc-env=POLARIS_BUILD_CARGO_VERSION_VERBOSE_HEX={}",
        hex_encode(&cargo_version)
    );
    println!(
        "cargo:rustc-env=POLARIS_BUILD_TARGET_HEX={}",
        hex_encode(target.as_bytes())
    );
    println!(
        "cargo:rustc-env=POLARIS_BUILD_DECLARED_FEATURES_HEX={}",
        hex_encode(declared_payload.as_bytes())
    );
    println!(
        "cargo:rustc-env=POLARIS_BUILD_ENABLED_FEATURES_HEX={}",
        hex_encode(enabled_payload.as_bytes())
    );
    println!(
        "cargo:rustc-env=POLARIS_BUILD_DEFAULT_FEATURE_ACTIVE={}",
        if default_feature_active { "1" } else { "0" }
    );
    println!(
        "cargo:rustc-env=POLARIS_BUILD_SOURCE_HEAD={}",
        source_snapshot.attestation.repository_head
    );
    println!(
        "cargo:rustc-env=POLARIS_BUILD_SOURCE_TREE_STATUS={}",
        source_snapshot.attestation.source_tree_status
    );
    println!(
        "cargo:rustc-env=POLARIS_BUILD_SOURCE_RECEIPTS_SHA256={}",
        source_snapshot.attestation.source_receipts_sha256
    );
    println!(
        "cargo:rustc-env=POLARIS_BUILD_SOURCE_COUNT={}",
        source_snapshot.attestation.source_count
    );
    for environment_name in BUILD_IDENTITY_ENVIRONMENT {
        println!("cargo:rerun-if-env-changed={environment_name}");
    }
    let target_linker_environment = format!(
        "CARGO_TARGET_{}_LINKER",
        target.to_ascii_uppercase().replace('-', "_")
    );
    println!("cargo:rerun-if-env-changed={target_linker_environment}");
    for feature in &declared_features {
        println!(
            "cargo:rerun-if-env-changed={}",
            cargo_feature_environment_name(feature)
        );
    }
    for receipt in &source_snapshot.receipts {
        println!("cargo:rerun-if-changed={}", receipt.source_path);
    }
    for path in source_identity::git_identity_watch_paths(repository_root)
        .map_err(|error| format!("cannot resolve Git identity dependencies: {error}"))?
    {
        println!("cargo:rerun-if-changed={}", path.display());
    }
    Ok(source_guard)
}

fn main() {
    let source_guard = emit_build_identity()
        .unwrap_or_else(|error| panic!("build identity capture failed: {}", error));

    #[cfg(feature = "cuda-kernels")]
    {
        compile_cuda_kernels();
    }

    // Sprint #67 Task 2 — structural wiring verification prevents
    // anti-pattern #8 (orphan PolarisKernels declarations without call
    // sites). Runs unconditionally на каждом cargo build — fast (single
    // src/ walk), no external dependencies. Fails build с clear message
    // если orphan declaration found.
    verify_cuda_wiring(source_guard.repository_root());
    source_guard
        .verify_unchanged()
        .unwrap_or_else(|error| panic!("build source guard failed: {}", error));

    // Always rerun if any cuda source changes
    println!("cargo:rerun-if-changed=cuda/");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/");
    println!("cargo:rerun-if-changed=tests/");
}

/// Sprint #67 Task 2 — Wiring verification (grep v1).
///
/// Scans `src/cuda_bridge.rs` для `pub fn xxx(` declarations inside
/// `impl PolarisKernels` blocks. Then scans all `src/**/*.rs` plus
/// `tests/**/*.rs` для `PolarisKernels::xxx(` invocations. Reports any
/// declaration without at least one call site as ORPHAN. Allowlist
/// для legitimately-deferred declarations (FFI present для future use,
/// test-only helpers, runtime-feature-gated paths).
///
/// AST-based variant deferred к Tier-2 research (would need `syn`/`quote`
/// deps + maintenance burden). Grep v1 catches 90% of anti-pattern #8
/// cases с zero new dependencies.
///
/// On orphan detection: prints structured FAIL message, exits 1.
/// На success: prints summary line (compatible с cargo build output).
fn verify_cuda_wiring(repository_root: &std::path::Path) {
    use std::collections::HashSet;

    /// Allowlist — declarations known-deferred or legitimately call-site-less.
    /// Каждый entry MUST иметь comment justification. Adding entry без
    /// justification = future maintenance debt + risk of masking real
    /// regressions. Review periodically (e.g., per major sprint).
    const ALLOWLIST: &[&str] = &[
        // ═══════════════════════════════════════════════════════════════
        // CATEGORY 1: Safe wrappers awaiting caller migration.
        //
        // Substrate's gpu.rs currently uses `unsafe { launch_xxx(...) }`
        // direct FFI в many code paths. PolarisKernels::xxx safe wrappers
        // exist в cuda_bridge.rs to provide future-safe migration target,
        // но callers ещё не migrated. Legitimate API surface debt — to be
        // addressed в future "wrapper migration sprint" if substrate's
        // architecture standardises на safe wrapper layer.
        // ═══════════════════════════════════════════════════════════════
        "gated_activation",
        "gated_update",
        "grad_norm_squared",
        "grad_clip",
        "prediction_error",
        "masked_weight_update",
        "memcpy_async",
        "stream_synchronize_direct",
        "fused_gate_and_update",
        "fused_grow_step",
        "warp_reduce_sum",
        // ═══════════════════════════════════════════════════════════════
        // CATEGORY 2: Conscience kernel wrappers — tensor_cores path.
        //
        // BF16/TC variants declared для conscience pipeline acceleration.
        // Activation gated by feature `tensor_cores`. Callers использовать
        // launch_conscience_* extern напрямую. Wrapper migration deferred.
        // ═══════════════════════════════════════════════════════════════
        "conscience_newton_schulz",
        "conscience_projector_eval_bf16",
        "conscience_matrices_to_bf16",
        "conscience_projector_eval_tc",
        "conscience_states_to_bf16",
        // ═══════════════════════════════════════════════════════════════
        // CATEGORY 3: Korchagin persistent fused forward (Sprint #12.1).
        //
        // `polaris_full_forward_*` family — Phase 12 persistent grid
        // kernel. Activation gated на Rust side by `polaris_full_forward`
        // feature flag. Helpers (blocks/smem_bytes/max_active) used at
        // runtime для dynamic config — currently called только when
        // feature enabled. Default build не triggers callers.
        // ═══════════════════════════════════════════════════════════════
        "polaris_full_forward_bf16",
        "polaris_full_fwd_fp32_to_bf16",
        "polaris_full_forward_blocks",
        "polaris_full_forward_smem_bytes",
        "polaris_full_forward_max_active_blocks_per_sm",
        // ═══════════════════════════════════════════════════════════════
        // CATEGORY 4: FlashRNN helpers (TIER 2.A).
        //
        // FlashRNN kernel activated via `flashrnn_kernel` feature.
        // pad_dim helper used (wired), но blocks/smem_bytes helpers
        // called только under feature flag в config calculation paths.
        // ═══════════════════════════════════════════════════════════════
        "polaris_flashrnn_blocks",
        "polaris_flashrnn_smem_bytes",
        // ═══════════════════════════════════════════════════════════════
        // CATEGORY 5: Oja plasticity variant wrappers.
        //
        // Production Oja path использует базовый `oja_outer_product`.
        // BF16 + masked variants declared для future precision/mask paths,
        // not yet wired в plasticity_rules.rs. Sprint #12.1 PTX-rest work.
        // ═══════════════════════════════════════════════════════════════
        "oja_outer_product_bf16",
        "oja_outer_product_masked",
        // ═══════════════════════════════════════════════════════════════
        // CATEGORY 6: Sprint #60.3 honest deferrals.
        //
        // Polarization batch FFI present для future cooperative
        // implementation в polarization_filter.rs. Documented в treatise
        // §XI honest markers list. Awaiting Sprint #67+ wire-up.
        // ═══════════════════════════════════════════════════════════════
        "polarization_batch_admissibility",
        "polarization_batch_gac_mix",
        // ═══════════════════════════════════════════════════════════════
        // CATEGORY 7: Runtime capability probes.
        //
        // `available` — static probe of CUDA toolkit presence at runtime.
        // Called dynamically (not via static substring match) from
        // command_center HTTP handler / dashboard probes.
        // ═══════════════════════════════════════════════════════════════
        "available",
        // ═══════════════════════════════════════════════════════════════
        // CATEGORY 8: CUDA Graphs test/diagnostic entry points.
        //
        // Used external telemetry tools (command_center, dashboard),
        // not core cycle path. Legitimate keep-in-API.
        // ═══════════════════════════════════════════════════════════════
        "cuda_graph_test_record_inc",
        "cuda_graph_test_launch_inc_direct",
        // ═══════════════════════════════════════════════════════════════
        // CATEGORY 9: Pool allocator wrappers.
        //
        // Used в integration tests (cuda_oxide_pilot_*.rs) и future
        // memory safety paths. Currently no production hot-path usage.
        // ═══════════════════════════════════════════════════════════════
        "cuda_malloc_pooled",
        "cuda_free_pooled",
        // ═══════════════════════════════════════════════════════════════
        // CATEGORY 10: Profiler / capability probes (diagnostic).
        //
        // Used via Command Center HTTP API at runtime, not statically
        // matched.
        // ═══════════════════════════════════════════════════════════════
        "cuda_graph_supports_conditionals",
        "stream_k_matvec_blocks",
    ];

    let rust_sources = source_identity::read_stable_build_wiring_sources(repository_root)
        .unwrap_or_else(|error| panic!("cannot read stable tracked wiring inputs: {error}"));
    let bridge_path = "src/cuda_bridge.rs";
    let bridge_bytes = rust_sources
        .iter()
        .find_map(|(path, bytes)| (path == bridge_path).then_some(bytes))
        .unwrap_or_else(|| panic!("attested wiring inputs omit {bridge_path}"));
    let bridge_content = std::str::from_utf8(bridge_bytes)
        .unwrap_or_else(|error| panic!("{bridge_path} is not UTF-8: {error}"));

    // Step 1: collect all .rs files в src/ + tests/.
    // Step 2: extract PolarisKernels declarations only from cuda_bridge.rs.
    //         (Defensive — другие файлы не должны declarations иметь,
    //          но scan only the canonical location avoids false positives.)
    let declarations: Vec<(String, usize)> = extract_polariskernels_declarations(bridge_content);

    // Step 3: collect call sites across src/ + tests/.
    let mut call_sites: HashSet<String> = HashSet::new();
    for (source_path, source_bytes) in &rust_sources {
        // Skip cuda_bridge.rs itself — declarations are NOT call sites,
        // even when impl block uses `Self::xxx` (rare) — keep contract clean.
        if source_path == bridge_path {
            continue;
        }
        let content = std::str::from_utf8(source_bytes)
            .unwrap_or_else(|error| panic!("{source_path} is not UTF-8: {error}"));
        extract_polariskernels_callsites(content, &mut call_sites);
    }

    // Step 4: diff. Filter allowlist.
    let allowlist_set: HashSet<&str> = ALLOWLIST.iter().copied().collect();
    let mut orphans: Vec<(String, usize)> = Vec::new();
    for (name, line) in &declarations {
        if allowlist_set.contains(name.as_str()) {
            continue;
        }
        if !call_sites.contains(name) {
            orphans.push((name.clone(), *line));
        }
    }

    // Step 5: report.
    if !orphans.is_empty() {
        eprintln!();
        eprintln!("============================================================");
        eprintln!("❌ WIRING VERIFICATION FAILED (Sprint #67 Task 2)");
        eprintln!("============================================================");
        eprintln!();
        eprintln!(
            "Found {} orphan PolarisKernels declaration(s) без call sites:",
            orphans.len()
        );
        eprintln!();
        for (name, line) in &orphans {
            eprintln!(
                "  ❌ PolarisKernels::{} declared at src/cuda_bridge.rs:{}",
                name, line
            );
        }
        eprintln!();
        eprintln!("Resolution:");
        eprintln!("  1. Add a call-site в src/ or tests/ (preferred), OR");
        eprintln!("  2. Add к ALLOWLIST в build.rs::verify_cuda_wiring() с");
        eprintln!("     comment justification why deferred.");
        eprintln!();
        eprintln!("Background: this check prevents anti-pattern #8 — orphan GPU");
        eprintln!("dispatch declarations that compile, link, и appear ready,");
        eprintln!("but are never invoked from production code. Closes the");
        eprintln!("structural gap behind 7 iterations of 'declared ≠ delivered'.");
        eprintln!("============================================================");
        std::process::exit(1);
    }

    eprintln!(
        "[BUILD] ✓ Wiring verification (Sprint #67 Task 2): {} PolarisKernels declarations, \
         {} unique call sites, {} allowlist entries",
        declarations.len(),
        call_sites.len(),
        ALLOWLIST.len()
    );
}

/// Parse cuda_bridge.rs, extract `pub fn xxx(` declarations inside
/// `impl PolarisKernels` blocks. Returns Vec of (name, line_number).
///
/// Brace-depth tracking ensures we only count fns inside the impl block,
/// не nested helper modules или other impl blocks для different types.
fn extract_polariskernels_declarations(content: &str) -> Vec<(String, usize)> {
    let mut results = Vec::new();
    let mut in_block = false;
    let mut depth: i32 = 0;
    let mut saw_open_brace = false;

    for (line_no, line) in content.lines().enumerate() {
        // Detect impl block entry. Match both `impl PolarisKernels` и `impl
        // PolarisKernels {` patterns. Avoid `// impl PolarisKernels` comments.
        let trim = line.trim_start();
        if !in_block
            && !trim.starts_with("//")
            && (trim.starts_with("impl PolarisKernels")
                || trim.starts_with("unsafe impl PolarisKernels"))
        {
            in_block = true;
            depth = 0;
            saw_open_brace = false;
        }

        if in_block {
            // Count braces (ignoring string literals — simple approach,
            // good enough для cuda_bridge.rs which has minimal string content
            // in declarations area).
            let opens = line.matches('{').count() as i32;
            let closes = line.matches('}').count() as i32;
            depth += opens - closes;
            if opens > 0 {
                saw_open_brace = true;
            }

            // Inside active impl block: scan для pub fn declarations.
            if saw_open_brace && depth > 0 {
                if let Some(name) = extract_pub_fn_name(line) {
                    results.push((name, line_no + 1));
                }
            }

            // Block ended: depth back к zero после saw_open_brace.
            if saw_open_brace && depth <= 0 {
                in_block = false;
            }
        }
    }

    results
}

/// Extract `pub fn name(` или `pub unsafe fn name(` from a single line.
/// Returns the function name if matched, None otherwise.
fn extract_pub_fn_name(line: &str) -> Option<String> {
    let trimmed = line.trim_start();
    let after_pub = trimmed.strip_prefix("pub ")?;
    let after_fn = if let Some(rest) = after_pub.strip_prefix("unsafe fn ") {
        rest
    } else {
        after_pub.strip_prefix("fn ")?
    };
    let name: String = after_fn
        .chars()
        .take_while(|c| c.is_alphanumeric() || *c == '_')
        .collect();
    if name.is_empty() {
        return None;
    }
    // Must be followed by `(` или `<` (generic) или whitespace + `(`.
    // Avoid false-positives like `pub fn foo_helper` mentioned в a string.
    let after_name = &after_fn[name.len()..];
    let next = after_name.chars().next()?;
    if next == '(' || next == '<' || next == ' ' {
        Some(name)
    } else {
        None
    }
}

/// Scan file content, extract all `PolarisKernels::xxx(` call sites,
/// add to set. Also handles `crate::cuda_bridge::cuda_ffi::PolarisKernels::xxx`
/// fully-qualified paths (substring match on `PolarisKernels::` suffices).
fn extract_polariskernels_callsites(content: &str, sink: &mut std::collections::HashSet<String>) {
    const NEEDLE: &str = "PolarisKernels::";
    for line in content.lines() {
        // Skip comments — they may reference functions без actually calling them.
        let code = line.split("//").next().unwrap_or("");
        let mut search = code;
        while let Some(idx) = search.find(NEEDLE) {
            let after = &search[idx + NEEDLE.len()..];
            let name: String = after
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect();
            if !name.is_empty() {
                sink.insert(name);
            }
            // Advance past this match to avoid infinite loop on overlapping patterns.
            search = &search[idx + NEEDLE.len()..];
        }
    }
}

#[cfg(feature = "cuda-kernels")]
fn compile_cuda_kernels() {
    use std::env;
    use std::path::PathBuf;
    use std::process::Command;

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    // ─── CUDA Toolkit Detection ──────────────────────────────────────
    let cuda_path = env::var("CUDA_PATH").unwrap_or_else(|_| "/usr/local/cuda".into());
    let nvcc = format!("{}/bin/nvcc", cuda_path);

    // Target architecture (RTX 4060 Ada = sm_89, RTX 4090 = sm_89, A100 = sm_80)
    let sm_arch = env::var("POLARIS_CUDA_ARCH").unwrap_or_else(|_| "sm_89".into());

    // ─── Source File Selection ───────────────────────────────────────
    //
    // List of (source_file, required_feature) pairs. Each entry compiles
    // только if its feature is enabled. polaris_kernels.cu is always compiled
    // when `cuda-kernels` is on.
    //
    // Future kernel files (conscience_projector.cu, tt_decompose.cu, etc.)
    // append к this list during Phase 4 of Omega Transition.
    let sources: Vec<(&str, bool)> = vec![
        ("cuda/polaris_kernels.cu", true),     // always when cuda-kernels
        ("cuda/polaris_kernels_nca.cu", true), // Sprint #60 Item 7 — NCA step
        ("cuda/polaris_kernels_polarization.cu", true), // Sprint #60 Item 8 — polarization vMF
        // Phase 4 Omega kernels — written by Институт Полярной Звезды parallel scientists
        // All passive когда their Rust callers aren't wired, но always compiled with
        // cuda-kernels feature к минимизировать deploy variants
        ("cuda/conscience_projector.cu", true), // Phase 4.1 — chief scientist
        ("cuda/tt_decompose.cu", true),         // Phase 4.2 — Prof. Verdú
        ("cuda/sparse_spmm.cu", true),          // Phase 4.3 — Dr. Ramanujan
        ("cuda/mamba_ssm_scan.cu", true),       // Phase 4.4 — Dr. Yamamoto
        ("cuda/quantum_mamba.cu", true),        // Phase 4.5 — Dr. Lin Siqi
        ("cuda/n_cycle_unrolled.cu", true),     // Phase 4.6 — Dr. Korchagin
        // Phase 12 — CUDA Graphs wrap (Dr. Заречный). Always compiled with
        // cuda-kernels; functionality gated by `cuda_graphs` feature on the
        // Rust side. Conditional WHILE node code path activates only when
        // CUDART_VERSION ≥ 12040 (detected at nvcc compile time).
        ("cuda/cuda_graph_wrap.cu", cfg!(feature = "cuda_graphs")),
        // Phase 12 — Лефевр BF16 storage matvec for w_input/w_recurrent/dir_mix.
        // Always-compiled когда `cuda-kernels` is on; activation is gated at the
        // call site by Cargo feature `bf16_main_weights`.
        ("cuda/polaris_kernels_bf16.cu", true), // Phase 12 — Лефевр (BF16 main weights)
        // Phase 12 — Korchagin persistent fused forward kernel.
        // One-launch-per-N-cycles persistent grid kernel в стиле FlashRNN.
        // Always-compiled под cuda-kernels; activation gated at the Rust
        // call site by Cargo feature `polaris_full_forward`.
        ("cuda/polaris_full_forward.cu", true), // Phase 12 — Korchagin (persistent fused fwd)
        // Sprint #12.1 PTX-rest — Oja's rule outer-product GPU plasticity.
        // Tiled 16×16 element-wise rank-1 update; FP32, BF16, and myelin-masked
        // variants. Eliminates substrate's CPU↔GPU plasticity roundtrip on the
        // hot Oja's-rule path в `cell.rs::apply_plasticity` / `clapp_step`.
        // Always-compiled под cuda-kernels; activation gated at the Rust
        // call site by Cargo feature `oja_gpu_plasticity`.
        ("cuda/polaris_oja_plasticity.cu", true), // Sprint #12.1 — PTX-rest (Oja GPU plasticity)
        // Sprint #12.1 (Dr. Ada-Tuning) — Stream-K matvec для irregular d_model.
        ("cuda/polaris_stream_k_matvec.cu", true), // #12.1 — Ada-Tuning (Stream-K)
        // Sprint #12.1 (Dr. Ada-Tuning) — L2 persistence policy wrappers.
        ("cuda/l2_persistence.cu", true), // #12.1 — Ada-Tuning (L2 persistence)
        // TIER 2.A — FlashRNN port. Always-compiled under cuda-kernels;
        // Rust call site gated by `flashrnn_kernel` Cargo feature.
        ("cuda/polaris_flashrnn.cu", true),
        // Sprint #62.1 E1 — Sharp-Wave Ripple compressed-episode consolidation.
        // Parallel reduction across samples for time_compressed_dreaming.
        // Activation gated at Rust call site by feature `cuda_swr`.
        ("cuda/swr_consolidate.cu", true),
        // Sprint #62.1 E2 — Hebbian DNC GPU read/write.
        // 8K-slot × d_model softmax attention read + Hebbian outer-product write.
        ("cuda/dnc_attention.cu", true),
        // Sprint #62.1 E3 — Spectral entropy / mutual information GPU.
        // Eigenvalue-shaped Shannon entropy + parallel histogram MI.
        ("cuda/bmr_spectral_mi.cu", true),
    ];

    // ─── Compile each source к .o ──────────────────────────────────
    let mut obj_files: Vec<PathBuf> = Vec::new();
    for (src, enabled) in &sources {
        if !*enabled {
            continue;
        }
        let stem = std::path::Path::new(src)
            .file_stem()
            .and_then(|s| s.to_str())
            .expect("invalid source filename");
        let obj_file = out_dir.join(format!("{}.o", stem));

        let nvcc_args: Vec<String> = vec![
            "-c".into(),
            (*src).into(),
            "-o".into(),
            obj_file.to_str().unwrap().into(),
            format!("-arch={}", sm_arch),
            "-O3".into(),
            "--use_fast_math".into(),
            "--extended-lambda".into(), // Yamamoto's mamba_ssm_scan __device__ lambdas
            "-std=c++17".into(), // CUDA 13.1 libcu++ (cooperative_groups в Lin's quantum_mamba)
            "-allow-unsupported-compiler".into(),
            "-Xcompiler".into(),
            "-fPIC".into(),
            "-DNDEBUG".into(),
        ];

        let compile_status = Command::new(&nvcc).args(&nvcc_args).status().unwrap_or_else(|e| {
            panic!(
                "Failed to invoke nvcc for {}: {}. Is CUDA Toolkit installed at {}?",
                src, e, cuda_path
            )
        });
        if !compile_status.success() {
            panic!("nvcc compilation failed for {}", src);
        }

        obj_files.push(obj_file);
        eprintln!("[BUILD] ✓ Compiled {} (arch={})", src, sm_arch);
    }

    if obj_files.is_empty() {
        panic!("No CUDA sources compiled — check feature flags");
    }

    // ─── Combine all objects into a single static library ────────────
    let lib_file = out_dir.join("libpolaris_kernels.a");
    let mut lib_args: Vec<String> = vec!["crs".into(), lib_file.to_str().unwrap().into()];
    for obj in &obj_files {
        lib_args.push(obj.to_str().unwrap().into());
    }

    let lib_status = Command::new("ar")
        .args(&lib_args)
        .status()
        .expect("Failed to run ar. Are binutils installed?");

    if !lib_status.success() {
        panic!(
            "ar failed to create static library from {} object files",
            obj_files.len()
        );
    }

    // ─── Linkage ─────────────────────────────────────────────────────
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=polaris_kernels");

    // CUDA Runtime API (always)
    println!("cargo:rustc-link-search=native={}/lib64", cuda_path);
    println!("cargo:rustc-link-lib=dylib=cudart");

    // nvcc compiles host code with g++, and host code such as cuda_graph_wrap.cu uses the C++ runtime
    // (`operator new`). MSVC pulled its runtime in through default-library directives; on Linux it is named here.
    println!("cargo:rustc-link-lib=dylib=stdc++");

    eprintln!(
        "[BUILD] ✓ Linked {} → {} ({} object files)",
        sources
            .iter()
            .filter(|(_, e)| *e)
            .map(|(s, _)| *s)
            .collect::<Vec<_>>()
            .join(", "),
        lib_file.display(),
        obj_files.len()
    );
}

#[cfg(test)]
mod build_identity_tests {
    use super::*;

    #[test]
    fn manifest_feature_names_are_parsed_exactly_and_sorted() {
        let manifest = r#"
[package]
name = "fixture"

[dependencies]
implicit-dep = { version = "1", optional = true }
hidden-dep = { version = "1", optional = true }

[features]
zeta = []
default = ["dash-name"]
dash-name = []
under_score = []
uses-hidden = ["dep:hidden-dep"]

[profile.release]
opt-level = 3
"#;

        assert_eq!(
            parse_declared_feature_names(manifest).unwrap(),
            vec![
                "dash-name".to_owned(),
                "default".to_owned(),
                "implicit-dep".to_owned(),
                "under_score".to_owned(),
                "uses-hidden".to_owned(),
                "zeta".to_owned(),
            ]
        );
    }

    #[test]
    fn enabled_feature_names_are_manifest_exact_and_include_default() {
        let declared = vec![
            "dash-name".to_owned(),
            "default".to_owned(),
            "under_score".to_owned(),
        ];
        let environment = vec![
            ("CARGO_FEATURE_DEFAULT".to_owned(), "1".to_owned()),
            ("CARGO_FEATURE_DASH_NAME".to_owned(), "1".to_owned()),
        ];

        assert_eq!(
            resolve_enabled_feature_names(&declared, environment).unwrap(),
            vec!["dash-name".to_owned(), "default".to_owned()]
        );
    }

    #[test]
    fn generated_features_missing_from_manifest_are_rejected() {
        let declared = vec!["default".to_owned()];
        let environment = vec![("CARGO_FEATURE_GHOST".to_owned(), "1".to_owned())];

        assert!(resolve_enabled_feature_names(&declared, environment)
            .unwrap_err()
            .contains("not declared"));
    }

    #[test]
    fn cargo_environment_name_collisions_are_rejected() {
        let declared = vec!["dash-name".to_owned(), "dash_name".to_owned()];

        assert!(
            resolve_enabled_feature_names(&declared, Vec::<(String, String)>::new())
                .unwrap_err()
                .contains("same Cargo environment name")
        );
    }

    #[test]
    fn rustc_environment_payload_hex_preserves_exact_bytes() {
        assert_eq!(
            hex_encode(b"rustc 1.2.3\r\nhost: exact-target\r\n"),
            "727573746320312e322e330d0a686f73743a2065786163742d7461726765740d0a"
        );
    }

    #[test]
    fn build_invalidation_covers_rust_native_cuda_and_profile_knobs() {
        for required in [
            "RUSTC_WRAPPER",
            "RUSTC_WORKSPACE_WRAPPER",
            "RUSTFLAGS",
            "CARGO_ENCODED_RUSTFLAGS",
            "PROFILE",
            "OPT_LEVEL",
            "DEBUG",
            "CARGO_INCREMENTAL",
            "PATH",
            "CUDA_PATH",
            "POLARIS_CUDA_ARCH",
        ] {
            assert!(
                BUILD_IDENTITY_ENVIRONMENT.contains(&required),
                "missing build identity environment knob: {required}"
            );
        }
    }
}
