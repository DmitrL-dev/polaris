// Diagnostic code only. Included under cfg(test), with no production call site.
// This is not recovery: it returns candidate bytes and cannot publish them.
#[cfg(test)]
mod cenv_saved_pair_probe {
    use super::{
        cenv_decode_entropy_record, cenv_require_retained_think, checkpoint_body, digest,
        execution_request_for, graph, graph_view, hex, intent_executor, port, profile_summary,
        require, unhex, wire, Image, Invocation, LINEAGE_INDEX, MAX_PAYLOAD_BYTES, SCHEMA,
        START_ATP, TERRITORY,
    };
    use serde_json::{json, Value};

    const PREDECESSOR: &str = "4d50881401c9a1d5647f59d316b35d7005cd47b217a78af933c22990656f25f1";
    const HISTORICAL_IDENTITY: &str =
        "87ec074838ea5c29059e2733e8c6ad0f51742900c067bab737ab9e8bd4e868cd";
    const HISTORICAL_AUTHORITY: &str =
        "0cdd55003914094ee95d37929503bb5bf2eb839e96edc691bd5380667de684c6";
    const SOURCE_EVENT: &str = "b4974f42327eb658a9c5c7434e60115076546e3a11a14b793b4b2eae34f5db7b";
    const SOURCE_GRAPH: &str = "a2b9669052f44b6d11b15b4dabce0c044623d176492d572b866167af4e49c3d4";
    const SAVED_BODY: &str = "8226bcda5c6e40990e270f957442e2e0f18b03e7e53c3402f94de71c96b5b85d";
    const SAVED_GRAPH: &str = "90b52c55654fc0154d1405fa7bb775da74343e78a79405256f0e7865b12b33df";
    const HISTORICAL_CONTEXT: &str =
        "6304a8ceae76878985c5590d7dda396bde349ebaf5474769a69aac343fe5fd01";

    // No Ctx, Lease, directory, event437, capsule or final Image is accepted.
    // The future fixture loader must validate the retained invocation read-only;
    // accepting this Rust value does not authenticate a live pending operation.
    pub(super) struct Input<'a> {
        pub(super) predecessor: &'a [u8],
        pub(super) source_event: &'a [u8],
        pub(super) source_graph: &'a [u8],
        pub(super) saved_body: &'a [u8],
        pub(super) saved_graph: &'a [u8],
        pub(super) invocation: &'a Invocation,
    }

    // Caller retains entry counts and computed graph bytes even on Err.
    // This trace is not a count of transitive learner updates or durable expenses.
    #[derive(Default)]
    pub(super) struct Trace {
        pub(super) graph_entries: u32,
        pub(super) repair_callback_entries: u32,
        pub(super) graph_candidate: Option<Vec<u8>>,
        pub(super) graph_bytes_equal: Option<bool>,
    }

    pub(super) struct Candidate {
        pub(super) event: Vec<u8>,
        pub(super) graph: Vec<u8>,
        pub(super) hm_before: Option<String>,
        pub(super) hm_after: Option<String>,
    }

    fn bounded_pin(bytes: &[u8], limit: usize, expected: &str) -> Result<(), String> {
        require(
            !bytes.is_empty() && bytes.len() <= limit,
            "PAIR_PROBE input bound",
        )?;
        require(
            hex(&digest(bytes)) == expected,
            "PAIR_PROBE immutable input pin",
        )
    }

    /// One historical qualification case, never a generic adoption API.
    /// Every call starts from supplied predecessor bytes. No original object is
    /// mutated. Same-artifact production qualification is a separate requirement.
    pub(super) fn reconstruct_437(
        input: Input<'_>,
        trace: &mut Trace,
    ) -> Result<Candidate, String> {
        require(
            trace.graph_entries == 0
                && trace.repair_callback_entries == 0
                && trace.graph_candidate.is_none()
                && trace.graph_bytes_equal.is_none(),
            "PAIR_PROBE trace already used",
        )?;
        bounded_pin(input.predecessor, MAX_PAYLOAD_BYTES, PREDECESSOR)?;
        bounded_pin(input.source_event, 1024 * 1024, SOURCE_EVENT)?;
        bounded_pin(input.source_graph, graph::GRAPH_CK_MAX, SOURCE_GRAPH)?;
        bounded_pin(input.saved_body, 128 * 1024 * 1024, SAVED_BODY)?;
        bounded_pin(input.saved_graph, graph::GRAPH_CK_MAX, SAVED_GRAPH)?;

        wire::bounded_cbor(input.predecessor)?;
        let before: Image = ciborium::from_reader(input.predecessor).map_err(|e| e.to_string())?;
        require(
            before.encode()? == input.predecessor
                && before.schema == SCHEMA
                && hex(&before.identity) == HISTORICAL_IDENTITY
                && before.cycle == 436
                && before.generation == 17
                && hex(&before.history_sha256) == SOURCE_EVENT
                && before.executor_profile_v1.as_deref() == Some(intent_executor::TIMED_PROFILE),
            "PAIR_PROBE historical Image",
        )?;
        cenv_require_retained_think(&before)?;
        let context = before
            .cenv_v1
            .as_ref()
            .ok_or("PAIR_PROBE missing CENV context")?;
        require(
            context.hash()? == HISTORICAL_CONTEXT,
            "PAIR_PROBE historical context",
        )?;
        cenv_decode_entropy_record(
            &context.entropy_record_bytes,
            &context.environment,
            graph::EnvironmentPurpose::Qualification,
        )?;

        let intent = input.invocation;
        require(
            intent.transaction == 456
                && intent.native_operation == 437
                && intent.origin_epoch == 17
                && intent.before.world == unhex(HISTORICAL_AUTHORITY)?
                && intent.before.revision == 2
                && intent.before.last_operation == 455
                && intent.before.pending_operation.is_none()
                && intent.before.payload_size == input.predecessor.len() as u64
                && intent.before.payload_sha256 == digest(input.predecessor)
                && intent.request
                    == execution_request_for(&before, intent_executor::TIMED_PROFILE)?,
            "PAIR_PROBE retained invocation binding",
        )?;
        // The old executable hash is retained in context. Deliberately do not
        // call Image::check_executable or retag it: this helper grants no authority.
        let prior_event: Value =
            serde_json::from_slice(input.source_event).map_err(|e| e.to_string())?;
        require(
            prior_event["identity"] == HISTORICAL_IDENTITY
                && prior_event["cycle"] == 436
                && prior_event["epoch"] == 16
                && prior_event["body_sha256"] == hex(&before.body_sha256)
                && prior_event["graph_checkpoint"]["sha256"] == SOURCE_GRAPH
                && prior_event["graph_checkpoint"]["bytes"] == input.source_graph.len()
                && prior_event["execution_v1"]["profile"] == intent_executor::TIMED_PROFILE,
            "PAIR_PROBE source event binding",
        )?;
        let prior_binding = graph::GraphBinding {
            identity: HISTORICAL_IDENTITY.into(),
            cycle: 436,
            previous_history_sha256: prior_event["previous_sha256"]
                .as_str()
                .ok_or("PAIR_PROBE source previous history")?
                .into(),
            body_sha256: hex(&before.body_sha256),
        };
        let mut life = graph::GraphLife::checkpoint_decode_timed(
            input.source_graph,
            &prior_binding,
            SOURCE_GRAPH,
            true,
        )?;
        before.check_graph_context(&life)?;
        require(
            graph_view(&life.now()) == prior_event["graph"] && !life.dead(),
            "PAIR_PROBE predecessor graph summary",
        )?;
        let anchor = graph::ReceiptAnchor {
            identity: HISTORICAL_IDENTITY.into(),
            lineage: TERRITORY.into(),
            territory_index: LINEAGE_INDEX,
            cycle: 436,
            current_epoch: 17,
            history_sha256: SOURCE_EVENT.into(),
            body_sha256: hex(&before.body_sha256),
        };
        let receipt = life.receipt_from_committed(&anchor, input.source_event)?;
        let mut endpoint: port::Endpoint = serde_json::from_value(
            serde_json::to_value(&before.endpoint).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        endpoint
            .validate(before.identity, 17)
            .map_err(|e| format!("PAIR_PROBE endpoint {e:?}"))?;
        let atp_before = START_ATP - before.base_cost + before.graph_net;
        require(
            atp_before == 194.0 && life.atp() == 194.0,
            "PAIR_PROBE predecessor ATP",
        )?;
        let atp_native = (atp_before - 1.0).max(0.0);
        let active_policy = life.lineage_flags();
        let hm_before = life.receipt_hm_hash()?;

        trace.graph_entries += 1;
        let (step, consumption, execution) = intent_executor::cycle_cenv(
            &mut life,
            &mut endpoint,
            intent_executor::Authority {
                identity: before.identity,
                epoch: 17,
                operation: 456,
            },
            Some((&anchor, input.source_event, &receipt)),
            &mut |_, _, _| {
                trace.repair_callback_entries += 1;
                Err("PAIR_PROBE repair reconstruction is not qualified".into())
            },
            before.clock(),
            &context.environment,
        )?;
        require(
            step.action == "Idle"
                && execution.fee == 0.0
                && execution.repair.is_none()
                && execution.think_v1.is_none()
                && execution.endpoint_before == execution.endpoint_after
                && life.t() == 437
                && !step.dead
                && life.lineage_flags() == active_policy,
            "PAIR_PROBE diagnostic Idle scope exceeded",
        )?;
        endpoint
            .validate(before.identity, 17)
            .map_err(|e| format!("PAIR_PROBE after endpoint {e:?}"))?;
        let target = step.atp.max(0.0) as f32;
        require(
            target as f64 == step.atp.max(0.0) && target == 193.0,
            "PAIR_PROBE target ATP",
        )?;
        let base_cost = atp_before - atp_native;
        let net = target - atp_native;
        let binding = graph::GraphBinding {
            identity: HISTORICAL_IDENTITY.into(),
            cycle: 437,
            previous_history_sha256: SOURCE_EVENT.into(),
            body_sha256: SAVED_BODY.into(),
        };
        let graph_bytes = life.checkpoint_encode_timed(&binding, true)?;
        trace.graph_candidate = Some(graph_bytes.clone());
        trace.graph_bytes_equal = Some(graph_bytes == input.saved_graph);
        require(
            trace.graph_bytes_equal == Some(true),
            "PAIR_PROBE full graph bytes differ",
        )?;

        // Decode the retained result only after the private graph transition.
        // Its features and timestamps never enter the action choice above.
        let (owner, _world, _controller, body_cycle, dead) =
            checkpoint_body::restore_parts(input.saved_body)?;
        require(
            body_cycle == 437
                && dead == step.dead
                && owner.is_alive() != dead
                && owner.metabolism.atp == target
                && target == START_ATP - (before.base_cost + base_cost) + (before.graph_net + net),
            "PAIR_PROBE retained body boundary/ledger",
        )?;
        let hm_after = life.receipt_hm_hash()?;
        let mut event = json!({
            "cycle": 437, "identity": HISTORICAL_IDENTITY, "epoch": 17, "operation": 456,
            "previous_sha256": SOURCE_EVENT, "action": step.action,
            "atp_before_native": atp_before, "atp_after_native": atp_native,
            "atp_after_effect": owner.metabolism.atp, "base_cost": base_cost, "graph_net": net,
            "graph": graph_view(&step), "dead": dead,
            "endpoint_after": endpoint, "execution_v1": execution,
            "native_rng_words": owner.stakes_native_rng.as_ref().ok_or("PAIR_PROBE saved RNG")?.get_word_pos().to_string(),
            "d_model": owner.cell.d_model, "profile": profile_summary(&owner),
            "body_sha256": SAVED_BODY, "body_bytes": input.saved_body.len(),
            "graph_checkpoint": {"schema":"polaris-graph-checkpoint-v1", "sha256": SAVED_GRAPH, "bytes": graph_bytes.len()},
            "receipt_consumption": consumption, "deliberation": [],
            "active_policy": active_policy, "next_policy": life.lineage_flags()
        });
        before.continuation_event(&mut event)?;
        event["environment_v1"] = serde_json::to_value(
            life.environment_transition()
                .ok_or("PAIR_PROBE environment transition")?,
        )
        .map_err(|e| e.to_string())?;
        before.check_event_context(&event)?;
        let event_bytes = serde_json::to_vec_pretty(&event).map_err(|e| e.to_string())?;
        Ok(Candidate {
            event: event_bytes,
            graph: graph_bytes,
            hm_before,
            hm_after,
        })
    }
}
