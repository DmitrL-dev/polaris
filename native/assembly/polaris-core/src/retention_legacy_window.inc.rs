// Exact c8dbd19f ThinkingWindow data schema, for reverse-schema qualification only.
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct LegacyRetentionWindow {
    schema:String,identity:[u8;32],source_cycle:usize,source_epoch:u64,source_revision:u64,source_operation:u64,
    source_payload:[u8;32],source_body:[u8;32],source_history:[u8;32],source_graph:String,prior_continuation:String,
    through:usize,fee_half:u32,atoms:u64,external_atp:u32,new_births:u32,
    executable:[u8;32],decision_id:String,approved:bool,
}
