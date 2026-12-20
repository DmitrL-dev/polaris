// Offline fixture loader. Not a live invocation reader or production recovery.
#[cfg(test)]
mod cenv_saved_pair_fixture {
    use super::{cenv_saved_pair_probe, digest, hex, require, Invocation};
    use native_restart_authority_v1::Head;
    use serde_json::{json, Value};
    use std::collections::{BTreeMap, BTreeSet};
    use std::fs::{self, File, OpenOptions};
    use std::io::{Read, Write};
    use std::path::{Path, PathBuf};
    use std::time::{SystemTime, UNIX_EPOCH};

    const INPUTS: [(&str, usize, &str); 7] = [
        (
            "PREDECESSOR.payload",
            1024 * 1024,
            "4d50881401c9a1d5647f59d316b35d7005cd47b217a78af933c22990656f25f1",
        ),
        (
            "EVENT436.json",
            1024 * 1024,
            "b4974f42327eb658a9c5c7434e60115076546e3a11a14b793b4b2eae34f5db7b",
        ),
        (
            "GRAPH436.raw",
            131072,
            "a2b9669052f44b6d11b15b4dabce0c044623d176492d572b866167af4e49c3d4",
        ),
        (
            "BODY437.raw",
            128 * 1024 * 1024,
            "8226bcda5c6e40990e270f957442e2e0f18b03e7e53c3402f94de71c96b5b85d",
        ),
        (
            "GRAPH437.raw",
            131072,
            "90b52c55654fc0154d1405fa7bb775da74343e78a79405256f0e7865b12b33df",
        ),
        (
            "INVOCATION.intent",
            65753,
            "1e7bc3222f7a7efa91a666a78b1747ba1f8cd488a87b0fb56ed7dc4bca6587eb",
        ),
        (
            "HEAD_BEFORE.raw",
            109,
            "5c7c806237ea2e615042bb2ca7dab134341cc11231ae07f5dc0875f30cff04e2",
        ),
    ];

    fn now_us() -> Result<u128, String> {
        Ok(SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|e| e.to_string())?
            .as_micros())
    }

    fn read_regular(path: &Path, cap: usize) -> Result<Vec<u8>, String> {
        let metadata = fs::symlink_metadata(path).map_err(|e| e.to_string())?;
        require(
            metadata.is_file()
                && !metadata.file_type().is_symlink()
                && metadata.len() <= cap as u64,
            "PAIR_FIXTURE regular bounded input",
        )?;
        let mut bytes = Vec::new();
        File::open(path)
            .map_err(|e| e.to_string())?
            .take(cap as u64 + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| e.to_string())?;
        require(
            bytes.len() <= cap && bytes.len() as u64 == metadata.len(),
            "PAIR_FIXTURE input changed length",
        )?;
        Ok(bytes)
    }

    fn write_new(name: &str, bytes: &[u8]) -> Result<(), String> {
        let path = Path::new("/output").join(name);
        let mut f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .map_err(|e| e.to_string())?;
        f.write_all(bytes)
            .and_then(|_| f.sync_all())
            .map_err(|e| e.to_string())?;
        File::open("/output")
            .and_then(|f| f.sync_all())
            .map_err(|e| e.to_string())
    }

    fn write_json(name: &str, value: &Value) -> Result<(), String> {
        write_new(
            name,
            &serde_json::to_vec_pretty(value).map_err(|e| e.to_string())?,
        )
    }

    fn names(path: &str) -> Result<BTreeSet<String>, String> {
        fs::read_dir(path)
            .map_err(|e| e.to_string())?
            .map(|entry| {
                entry
                    .map_err(|e| e.to_string())?
                    .file_name()
                    .into_string()
                    .map_err(|_| "PAIR_FIXTURE non-UTF8 entry".into())
            })
            .collect()
    }

    fn status_field<'a>(status: &'a str, name: &str) -> Result<Vec<&'a str>, String> {
        status
            .lines()
            .find_map(|line| line.strip_prefix(name))
            .map(|line| line.split_whitespace().collect())
            .ok_or_else(|| format!("missing {name}"))
    }

    // These are tripwires, not proof that the external namespace runner is sound.
    fn check_namespace() -> Result<(), String> {
        for directory in ["/input", "/output"] {
            require(
                fs::canonicalize(directory).map_err(|e| e.to_string())? == PathBuf::from(directory),
                "PAIR_FIXTURE canonical directory",
            )?;
        }
        for forbidden in ["/Users", "/nonexistent/polaris-fixtures", "/oracle", "/reference"] {
            require(
                !Path::new(forbidden).exists(),
                "PAIR_FIXTURE private filesystem required",
            )?;
        }
        let status = fs::read_to_string("/proc/self/status").map_err(|e| e.to_string())?;
        require(
            status_field(&status, "Uid:")? == ["65534", "65534", "65534", "65534"],
            "PAIR_FIXTURE unprivileged uid",
        )?;
        require(
            status_field(&status, "NoNewPrivs:")? == ["1"],
            "PAIR_FIXTURE no-new-privileges",
        )?;
        for key in ["CapEff:", "CapPrm:", "CapBnd:"] {
            require(
                status_field(&status, key)? == ["0000000000000000"],
                "PAIR_FIXTURE capabilities",
            )?;
        }
        let expected: BTreeSet<String> =
            INPUTS.iter().map(|(name, _, _)| name.to_string()).collect();
        require(
            names("/input")? == expected && names("/output")?.is_empty(),
            "PAIR_FIXTURE exact input/output entries",
        )
    }

    fn u64_at(bytes: &[u8], at: usize) -> Result<u64, String> {
        let raw = bytes
            .get(at..at + 8)
            .ok_or("PAIR_FIXTURE truncated integer")?;
        Ok(u64::from_le_bytes(
            raw.try_into().map_err(|_| "PAIR_FIXTURE integer width")?,
        ))
    }

    // The namespace in the archived record is checked as historical data, not
    // replaced with /input and not opened with the live authority implementation.
    fn decode_historical_invocation(raw: &[u8], head: &[u8]) -> Result<Invocation, String> {
        require(
            raw.len() >= 217 && raw.len() <= 65753 && head.len() == 109,
            "PAIR_FIXTURE invocation bounds",
        )?;
        require(
            &raw[..8] == b"NINTN001"
                && raw[8..12] == 1u32.to_le_bytes()
                && &head[..8] == b"NRSTR001"
                && head[8..12] == 1u32.to_le_bytes(),
            "PAIR_FIXTURE invocation/head schema",
        )?;
        let old_root = b"/work/owners/astra1/store";
        let mut namespace = b"POLARIS-INVOCATION-NAMESPACE-V1\0".to_vec();
        namespace.extend_from_slice(&(old_root.len() as u64).to_le_bytes());
        namespace.extend_from_slice(old_root);
        require(
            raw[12..44] == digest(&namespace) && &raw[44..153] == head,
            "PAIR_FIXTURE historical namespace/predecessor",
        )?;
        let request_size = usize::try_from(u64_at(raw, 177)?).map_err(|e| e.to_string())?;
        require(
            request_size > 0
                && request_size <= 65536
                && request_size + 217 == raw.len()
                && raw[raw.len() - 32..] == digest(&raw[..raw.len() - 32]),
            "PAIR_FIXTURE length/checksum",
        )?;
        require(
            head[60] == 0 && u64_at(head, 61)? == 0,
            "PAIR_FIXTURE predecessor must be clean",
        )?;
        let before = Head {
            world: head[12..44]
                .try_into()
                .map_err(|_| "PAIR_FIXTURE world width")?,
            revision: u64_at(head, 44)?,
            last_operation: u64_at(head, 52)?,
            pending_operation: None,
            payload_size: u64_at(head, 69)?,
            payload_sha256: head[77..109]
                .try_into()
                .map_err(|_| "PAIR_FIXTURE payload hash width")?,
        };
        Ok(Invocation {
            before,
            transaction: u64_at(raw, 153)?,
            native_operation: u64_at(raw, 161)?,
            origin_epoch: u64_at(raw, 169)?,
            request: raw[185..185 + request_size].to_vec(),
        })
    }

    fn pinned_inputs() -> Result<(BTreeMap<String, Vec<u8>>, Value), String> {
        let expected: BTreeSet<String> =
            INPUTS.iter().map(|(name, _, _)| name.to_string()).collect();
        require(
            names("/input")? == expected,
            "PAIR_FIXTURE input entries changed",
        )?;
        let mut inputs = BTreeMap::new();
        let mut manifest = Vec::new();
        for (name, cap, expected) in INPUTS {
            let bytes = read_regular(&Path::new("/input").join(name), cap)?;
            require(hex(&digest(&bytes)) == expected, "PAIR_FIXTURE input hash")?;
            manifest.push(json!({"name": name, "bytes": bytes.len(), "sha256": expected}));
            inputs.insert(name.into(), bytes);
        }
        Ok((inputs, json!(manifest)))
    }

    #[test]
    #[ignore = "explicit isolated saved-data fixture only; never a native life"]
    fn reconstruct_saved_437() -> Result<(), String> {
        check_namespace()?;
        let started = now_us()?;
        let (inputs, manifest) = pinned_inputs()?;
        let invocation =
            decode_historical_invocation(&inputs["INVOCATION.intent"], &inputs["HEAD_BEFORE.raw"])?;
        write_json(
            "ATTEMPT.json",
            &json!({"schema":"cenv1-pair-offline-attempt-v1", "started_unix_us":started,
            "input_manifest":manifest, "scope":"cross-version saved-data reconstruction; no live capability"}),
        )?;
        let mut trace = cenv_saved_pair_probe::Trace::default();
        let result = cenv_saved_pair_probe::reconstruct_437(
            cenv_saved_pair_probe::Input {
                predecessor: &inputs["PREDECESSOR.payload"],
                source_event: &inputs["EVENT436.json"],
                source_graph: &inputs["GRAPH436.raw"],
                saved_body: &inputs["BODY437.raw"],
                saved_graph: &inputs["GRAPH437.raw"],
                invocation: &invocation,
            },
            &mut trace,
        );
        // Preserve computed graph bytes even when equality failed. Never replace
        // them with the reference graph. Event437 is not available to this process.
        if let Some(graph) = &trace.graph_candidate {
            write_new("graph.raw", graph)?;
        }
        let mut report = json!({"schema":"cenv1-pair-offline-report-v1", "started_unix_us":started,
            "reconstruction_returned_unix_us":now_us()?, "graph_entries":trace.graph_entries,
            "repair_callback_entries":trace.repair_callback_entries, "graph_bytes_equal":trace.graph_bytes_equal,
            "graph_sha256":trace.graph_candidate.as_ref().map(|b| hex(&digest(b))),
            "graph_bytes":trace.graph_candidate.as_ref().map(Vec::len),
            "trace_scope":"local entry counts only, not transitive updates or durable accounting",
            "runtime_acceptance":"NOT_EVALUATED", "inputs_rechecked":false});
        let success = result.is_ok();
        match result {
            Ok(candidate) => {
                require(
                    trace.graph_candidate.as_ref() == Some(&candidate.graph),
                    "PAIR_FIXTURE returned graph conflict",
                )?;
                write_new("event.json", &candidate.event)?;
                report["status"] = json!("CANDIDATE_GENERATED");
                report["event_sha256"] = json!(hex(&digest(&candidate.event)));
                report["hm_before"] = json!(candidate.hm_before);
                report["hm_after"] = json!(candidate.hm_after);
            }
            Err(error) => {
                report["status"] = json!("RECONSTRUCTION_REFUSED");
                report["error"] = json!(error);
            }
        }
        let recheck = pinned_inputs();
        match recheck {
            Ok((_, after)) => {
                report["inputs_rechecked"] = json!(after == manifest);
            }
            Err(error) => {
                report["input_recheck_error"] = json!(error);
            }
        }
        report["report_prepared_unix_us"] = json!(now_us()?);
        write_json("REPORT.json", &report)?;
        println!("CENV_PAIR_OFFLINE_RESULT {}", report);
        require(
            success && report["inputs_rechecked"] == true,
            "PAIR_FIXTURE candidate or input integrity failed",
        )
    }
}
