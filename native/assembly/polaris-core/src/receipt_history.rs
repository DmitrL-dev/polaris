// Structural continuity of the receipt journal. Full state binding is checked by GraphLife.
use serde_json::Value;
pub(crate) fn check_link(
    event: &Value,
    identity: &str,
    cycle: usize,
    previous_sha256: &str,
    required: bool,
) -> Result<bool, String> {
    let r = &event["receipt_consumption"];
    if r.is_null() {
        return if required {
            Err("RECEIPT_HISTORY_DOWNGRADE".into())
        } else {
            Ok(false)
        };
    }
    let source = cycle.checked_sub(1).ok_or("RECEIPT_HISTORY_ZERO_CYCLE")?;
    let q = &r["receipt"];
    if source == 0
        || r["schema"] != "polaris-receipt-consumption-v1"
        || q["schema"] != "polaris-outcome-receipt-v1"
        || q["identity"] != identity
        || q["source_cycle"] != source
        || q["source_event_sha256"] != previous_sha256
        || r["consumer_cycle"] != cycle
        || r["consumer_epoch"] != event["epoch"]
        || r["consumer_epoch"].as_u64().is_none()
        || r["observation_delivered"].as_bool().is_none()
    {
        return Err("RECEIPT_HISTORY_BINDING".into());
    }
    Ok(true)
}
