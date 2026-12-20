// NRCPT1: a binding to a committed outcome, not an endpoint capability.
// The caller supplies the anchor from its accepted owner image, never from the receipt.
#[derive(Clone, Debug)]
pub(super) struct ReceiptAnchor {
    pub(super) identity: String,
    pub(super) lineage: String,
    pub(super) territory_index: usize,
    pub(super) cycle: usize,
    pub(super) current_epoch: u64,
    pub(super) history_sha256: String,
    pub(super) body_sha256: String,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct PendingSignal {
    pub(super) harvested_bits: Option<u64>,
    pub(super) pending_harvest_kind: Option<usize>,
    pub(super) inspected: Option<(usize, bool)>,
    pub(super) pending_inspect: Option<(usize, usize)>,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct OutcomeReceipt {
    pub(super) schema: String,
    pub(super) identity: String,
    pub(super) lineage: String,
    pub(super) territory_index: usize,
    pub(super) source_cycle: usize,
    pub(super) source_epoch: u64,
    pub(super) source_operation: u64,
    pub(super) source_event_sha256: String,
    pub(super) source_body_sha256: String,
    pub(super) source_graph_sha256: String,
    pub(super) action: String,
    // Exact financial values and the agent's signal have different meanings.
    pub(super) atp_before_native_bits: u64,
    pub(super) atp_after_native_bits: u64,
    pub(super) atp_after_effect_bits: u64,
    pub(super) native_base_bits: u64,
    pub(super) graph_net_bits: u64,
    pub(super) signal: PendingSignal,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ReceiptConsumption {
    pub(super) schema: String,
    pub(super) receipt: OutcomeReceipt,
    pub(super) consumer_cycle: usize,
    pub(super) consumer_epoch: u64,
    pub(super) observation_delivered: bool,
    pub(super) hm_before_sha256: Option<String>,
    pub(super) hm_after_sha256: Option<String>,
}

fn rc_need(ok: bool, why: &str) -> Result<(), String> {
    if ok {
        Ok(())
    } else {
        Err(format!("OUTCOME_RECEIPT: {why}"))
    }
}
fn rc_float(v: &serde_json::Value, key: &str) -> Result<f64, String> {
    let x = v[key]
        .as_f64()
        .ok_or_else(|| format!("OUTCOME_RECEIPT: missing {key}"))?;
    rc_need(x.is_finite(), "nonfinite financial value")?;
    Ok(x)
}

impl GraphLife {
    fn receipt_signal(&self) -> PendingSignal {
        let (s, a) = match &self.life {
            GenMind::Parent(p) => (&p.sim, &p.agent),
            GenMind::Child(c) => (&c.sim, &c.agent),
        };
        PendingSignal {
            harvested_bits: s.harvested.map(f64::to_bits),
            pending_harvest_kind: a.pending_harvest,
            inspected: s.inspected,
            pending_inspect: a.pending_inspect,
        }
    }

    pub(super) fn receipt_hm_hash(&self) -> Result<Option<String>, String> {
        if let GenMind::Child(c) = &self.life {
            let mut b = Vec::new();
            ciborium::ser::into_writer(&c.hm, &mut b).map_err(|e| e.to_string())?;
            Ok(Some(Self::checkpoint_hash(&b)))
        } else {
            Ok(None)
        }
    }

    /// Reads only. A source epoch may precede the current process epoch; historical
    /// evidence survives token revocation. No lease or action capability is created.
    pub(super) fn receipt_from_committed(
        &self,
        anchor: &ReceiptAnchor,
        event: &[u8],
    ) -> Result<OutcomeReceipt, String> {
        self.validate_checkpoint_state()?;
        rc_need(
            anchor.cycle > 0 && anchor.cycle == self.t(),
            "source cycle/phase",
        )?;
        rc_need(
            ck_hex(&anchor.identity)
                && ck_hex(&anchor.history_sha256)
                && ck_hex(&anchor.body_sha256)
                && !anchor.lineage.is_empty(),
            "anchor",
        )?;
        rc_need(
            Self::checkpoint_hash(event) == anchor.history_sha256,
            "committed event hash",
        )?;
        let v: serde_json::Value = serde_json::from_slice(event).map_err(|e| e.to_string())?;
        let epoch = v["epoch"].as_u64().ok_or("OUTCOME_RECEIPT: epoch")?;
        let operation = v["operation"]
            .as_u64()
            .ok_or("OUTCOME_RECEIPT: operation")?;
        rc_need(
            v["identity"] == anchor.identity
                && v["cycle"] == anchor.cycle
                && v["body_sha256"] == anchor.body_sha256
                && epoch > 0
                && epoch <= anchor.current_epoch
                && operation > 0,
            "owner/body/cycle/epoch",
        )?;
        let binding = GraphBinding {
            identity: anchor.identity.clone(),
            cycle: anchor.cycle,
            previous_history_sha256: v["previous_sha256"]
                .as_str()
                .ok_or("OUTCOME_RECEIPT: previous history")?
                .into(),
            body_sha256: anchor.body_sha256.clone(),
        };
        let ck = &v["graph_checkpoint"];
        rc_need(
            ck["schema"] == GRAPH_CK_SCHEMA,
            "requires full graph checkpoint",
        )?;
        let bytes = self.checkpoint_encode_timed(&binding,v["execution_v1"]["profile"]==TIMED_PROFILE)?;
        let gh = ck["sha256"].as_str().ok_or("OUTCOME_RECEIPT: graph hash")?;
        rc_need(
            Self::checkpoint_hash(&bytes) == gh && ck["bytes"] == bytes.len(),
            "full pending state binding",
        )?;
        let before = rc_float(&v, "atp_before_native")?;
        let native = rc_float(&v, "atp_after_native")?;
        let after = rc_float(&v, "atp_after_effect")?;
        let base = rc_float(&v, "base_cost")?;
        let net = rc_float(&v, "graph_net")?;
        rc_need(
            base >= 0.0
                && (before - native).to_bits() == base.to_bits()
                && (after - native).to_bits() == net.to_bits()
                && after.to_bits() == self.atp().max(0.0).to_bits(),
            "financial ledger",
        )?;
        let action = v["action"]
            .as_str()
            .ok_or("OUTCOME_RECEIPT: action")?
            .to_string();
        let signal = self.receipt_signal();
        // A terminal base death can retain the preceding, never-delivered signal.
        if action != "DeadAtBase" {
            rc_need(
                signal.harvested_bits.is_none() || action == "Harvest",
                "harvest action binding",
            )?;
            rc_need(
                signal.inspected.is_none() || action == "Inspect",
                "inspection action binding",
            )?;
        }
        Ok(OutcomeReceipt {
            schema: "polaris-outcome-receipt-v1".into(),
            identity: anchor.identity.clone(),
            lineage: anchor.lineage.clone(),
            territory_index: anchor.territory_index,
            source_cycle: anchor.cycle,
            source_epoch: epoch,
            source_operation: operation,
            source_event_sha256: anchor.history_sha256.clone(),
            source_body_sha256: anchor.body_sha256.clone(),
            source_graph_sha256: gh.into(),
            action,
            atp_before_native_bits: before.to_bits(),
            atp_after_native_bits: native.to_bits(),
            atp_after_effect_bits: after.to_bits(),
            native_base_bits: base.to_bits(),
            graph_net_bits: net.to_bits(),
            signal,
        })
    }

    /// All fallible receipt validation precedes mutation. The unchanged legacy cycle
    /// consumes its own pending values, which the receipt has just bound exactly.
    pub(super) fn cycle_from_receipt(
        &mut self,
        anchor: &ReceiptAnchor,
        event: &[u8],
        receipt: &OutcomeReceipt,
    ) -> Result<(GraphStep, ReceiptConsumption), String> {
        let expected = self.receipt_from_committed(anchor, event)?;
        rc_need(*receipt == expected, "receipt conflict/owner/world")?;
        rc_need(!self.dead() && self.t() < H, "terminal life")?;
        let hm_before = self.receipt_hm_hash()?;
        let delivered = self.sim().atp > BASE;
        let step = self.cycle();
        let hm_after = self.receipt_hm_hash()?;
        let record = ReceiptConsumption {
            schema: "polaris-receipt-consumption-v1".into(),
            receipt: expected,
            consumer_cycle: self.t(),
            consumer_epoch: anchor.current_epoch,
            observation_delivered: delivered,
            hm_before_sha256: hm_before,
            hm_after_sha256: hm_after,
        };
        Ok((step, record))
    }

    /// Validate a saved consumption record against the actual predecessor and this
    /// successor. This does not run a cycle, draw noise or update either learner.
    pub(super) fn validate_consumption(
        &self,
        prior: &GraphLife,
        anchor: &ReceiptAnchor,
        prior_event: &[u8],
        record: &ReceiptConsumption,
    ) -> Result<(), String> {
        rc_need(
            record.schema == "polaris-receipt-consumption-v1",
            "consumption schema",
        )?;
        rc_need(
            record.receipt == prior.receipt_from_committed(anchor, prior_event)?,
            "saved receipt binding",
        )?;
        rc_need(
            !prior.dead()
                && prior.t() < prior.horizon_for(self.clock_profile())?
                && self.t() == prior.t() + 1
                && record.consumer_cycle == self.t()
                && record.consumer_epoch == anchor.current_epoch,
            "consumption cycle/epoch",
        )?;
        rc_need(
            record.observation_delivered == (prior.sim().atp > BASE)
                && record.hm_before_sha256 == prior.receipt_hm_hash()?
                && record.hm_after_sha256 == self.receipt_hm_hash()?,
            "consumption phase/learner",
        )?;
        if !record.observation_delivered {
            rc_need(
                self.receipt_signal() == prior.receipt_signal()
                    && record.hm_before_sha256 == record.hm_after_sha256
                    && self.dead(),
                "terminal pending retained",
            )?;
        }
        Ok(())
    }
}
