#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct Continuation {
    schema:String,identity:[u8;32],source_cycle:usize,source_epoch:u64,
    source_revision:u64,source_operation:u64,source_payload_sha256:[u8;32],
    source_body_sha256:[u8;32],source_history_sha256:[u8;32],
    through:usize,clock:temporal::ClockPolicy,external_atp:u32,new_births:u32,
    executable_sha256:[u8;32],decision_id:String,approved:bool,
}
