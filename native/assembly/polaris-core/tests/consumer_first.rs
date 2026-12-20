//! Consumer-first CI (Sprint #261, 3 June 2026).
//!
//! The revision (Part IV) found "infrastructure ahead of consumer" 5+ times and
//! adopted consumer-first as law — but it was a *principle without enforcement*,
//! so it eroded (Opus' own admission to Qwen). This test enforces the weakest,
//! cheapest, most robust half of it that a lint cannot catch: every `Option<…>`
//! field declared on the `Organism` struct must be **consumed** — referenced as
//! `self.<field>` somewhere in `src/` — not merely declared and initialized.
//!
//! The compiler's `dead_code` lint catches truly-unused items, but NOT the
//! "constructed-but-inert" scaffold (the klaws bundle that was loaded, cloned,
//! and never read). A field that is `Some(...)`-initialized but whose value is
//! never `self.<field>`-accessed is exactly that scaffold, and the lint is blind
//! to it. This test is not blind.
//!
//! Failure mode is a precise list: "these N organ fields are scaffold — wire them
//! into run_cycle or purge them." That is the consumer-PULL discipline, mechanized.

use std::fs;

#[test]
fn every_organism_option_field_has_a_consumer() {
    let lifecycle = fs::read_to_string("src/lifecycle.rs").expect("read src/lifecycle.rs");

    // ── Extract `Option<…>` field names from `pub struct Organism { … }`. ──
    let start = lifecycle
        .find("pub struct Organism {")
        .expect("could not locate `pub struct Organism {`");
    let after = &lifecycle[start..];
    let end = after
        .find("\n}")
        .expect("could not locate the close of the Organism struct");
    let struct_body = &after[..end];

    let mut option_fields: Vec<String> = Vec::new();
    for line in struct_body.lines() {
        let l = line.trim();
        if l.starts_with("//") || l.starts_with("#[") {
            continue;
        }
        if let Some(colon) = l.find(": Option<") {
            let lhs = l[..colon].trim();
            let lhs = lhs.strip_prefix("pub(crate) ")
                .or_else(|| lhs.strip_prefix("pub(super) "))
                .or_else(|| lhs.strip_prefix("pub ")).unwrap_or(lhs).trim();
            if !lhs.is_empty() && lhs.chars().all(|c| c.is_alphanumeric() || c == '_') {
                option_fields.push(lhs.to_string());
            }
        }
    }
    assert!(
        !option_fields.is_empty(),
        "parsed zero Option fields from the Organism struct — the parser broke, \
         not the invariant (fix this test before trusting it)"
    );

    assert!(option_fields.iter().any(|name| name == "field_action_session"),
        "the private action slot must be included in consumer coverage");

    // ── Concatenate all of src/ as the consumer-search corpus. ──
    let mut corpus = String::new();
    for entry in fs::read_dir("src").expect("read src/ dir") {
        let p = entry.expect("dir entry").path();
        if p.extension().and_then(|e| e.to_str()) == Some("rs") {
            if let Ok(s) = fs::read_to_string(&p) {
                corpus.push_str(&s);
                corpus.push('\n');
            }
        }
    }

    // ── Baseline of KNOWN scaffold fields (3 June 2026). ──
    // Standard ratchet for adopting a lint on a codebase with pre-existing
    // violations: document the existing debt, fail only on NEW debt. Each entry
    // here is owed a wire-into-run_cycle (genuine PULL) or a purge. Visible, not
    // hidden — shrinking this list to empty is the consumer-first task.
    const KNOWN_INERT: &[&str] = &[
        "genotype",                          // organ: built, not wired
        "fractal_topology",                  // organ: built, not wired
        "plasticity_assignment",             // organ: built, not wired
        "language_organism",                 // organ: built, not wired
        "markov_last_architect_voice_cycle", // tracker: declared, never read/written
        "markov_last_outgoing_write_cycle",  // tracker: declared, never read/written
    ];

    // ── Each field must be consumed (`self.<field>` access) somewhere. ──
    let mut new_inert: Vec<String> = Vec::new();
    for f in &option_fields {
        if !corpus.contains(&format!("self.{}", f)) && !KNOWN_INERT.contains(&f.as_str()) {
            new_inert.push(f.clone());
        }
    }

    assert!(
        new_inert.is_empty(),
        "consumer-first violation: {} NEW Option field(s) declared on Organism but \
         never consumed via `self.<field>` anywhere in src/ — wire into run_cycle \
         or purge (do NOT add to KNOWN_INERT to silence this): {:?}\n\
         (checked {} Option fields; {} known-debt baseline entries)",
        new_inert.len(),
        new_inert,
        option_fields.len(),
        KNOWN_INERT.len(),
    );

    // Retirement removes two runtime slots, but the archive is covered below.
    assert_eq!(option_fields.len(), 115, "review changed runtime Option coverage");
    eprintln!("consumer coverage: 115 runtime Option slots + 1 archival Option slot");
}

fn compact_code(source: &str) -> String {
    source.lines().filter(|line| !line.trim_start().starts_with("//"))
        .flat_map(str::chars).filter(|c| !c.is_whitespace()).collect()
}

fn archive_retirement_holds(source: &str) -> bool {
    let code = compact_code(source);
    let payload = "structLegacyStdpPayloadV1{d_model:usize,spike_threshold:f32,window_cycles:usize,a_plus:f32,a_minus:f32,tau_plus:f32,tau_minus:f32,recent_spikes:VecDeque<LegacySpikeEventV1>,pending_delta:Vec<((usize,usize),f32)>,events_processed:u64,}";
    let spike = "structLegacySpikeEventV1{cycle:usize,neuron_idx:usize,magnitude:f32,}";
    code.contains("pub(crate)structLegacyStdpArchive{payload:Option<LegacyStdpPayloadV1>,}")
        && code.contains(payload) && code.contains(spike)
        && code.contains("#[serde(rename=\"StdpEngine\")]")
        && code.contains("#[serde(rename=\"SpikeEvent\")]")
        && code.contains("self.payload.serialize(serializer)")
        && code.contains("letpayload=Option::<LegacyStdpPayloadV1>::deserialize(deserializer)?;Ok(Self{payload})")
        && code.matches("Option<").count() == 1
        && code.matches("struct").count() == 3
        && code.matches("impl").count() == 2
        && code.matches("fn").count() == 2
        && !code.contains("::stdp")
        && !code.contains("pubfn") && !code.contains("pub(crate)fn")
        && !code.contains("Deref") && !code.contains("AsRef")
        && !code.contains("observe(") && !code.contains("take_pending(")
        && !code.contains("serde(skip") && !code.contains("serde(default")
}

#[test]
fn archival_option_has_real_serde_consumers_and_no_engine_api() {
    let lifecycle = fs::read_to_string("src/lifecycle.rs").unwrap();
    let source = fs::read_to_string("src/legacy_stdp_archive.rs").unwrap();
    let lib = fs::read_to_string("src/lib.rs").unwrap();
    assert!(archive_retirement_holds(&source), "archive must remain sealed, data-only and Option-transparent");
    let code = compact_code(&lifecycle);
    assert!(code.contains("#[serde(default,rename=\"stdp_engine\")]legacy_stdp_archive:crate::legacy_stdp_archive::LegacyStdpArchive,"));
    assert!(!code.contains("previous_input:"));
    assert!(!code.contains("pubstdp_engine:"));
    assert_eq!(code.matches("legacy_stdp_archive:").count(), 4,
        "only declaration/initializer paths may refer to the archive");
    assert!(lib.contains("\nmod legacy_stdp_archive;"));
    assert!(!lib.contains("pub mod legacy_stdp_archive"));
    // Semantic consumption is independently exercised by
    // legacy_state_retirement_contract; this source gate alone is not acceptance.
}

#[test]
fn archival_retirement_gate_rejects_live_engine_wrapper() {
    let source = fs::read_to_string("src/legacy_stdp_archive.rs").unwrap();
    assert!(archive_retirement_holds(&source));
    let wrapper = source.replace("Option<LegacyStdpPayloadV1>", "Option<crate::stdp::StdpEngine>");
    assert_ne!(source, wrapper);
    assert!(!archive_retirement_holds(&wrapper));
    let getter = format!("{source}\nimpl LegacyStdpArchive {{ pub fn observe(&mut self) {{}} }}");
    assert!(!archive_retirement_holds(&getter));
}
