#[derive(Clone,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct InitialGraph {sha256:[u8;32],bytes:usize,binding:graph::GraphBinding}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct Image {
    schema:String,identity:[u8;32],generation:u64,cycle:usize,
    body_sha256:[u8;32],body_bytes:usize,history_sha256:[u8;32],
    endpoint:port::Endpoint,base_cost:f32,graph_net:f32,
    #[serde(default,skip_serializing_if="Option::is_none")]
    committed_event_v1:Option<event_capture::Capture>,
    #[serde(default,skip_serializing_if="Option::is_none")]
    executor_profile_v1:Option<String>,
    #[serde(default,skip_serializing_if="Option::is_none")]
    birth_graph_checkpoint_v1:Option<InitialGraph>,
    #[serde(default,skip_serializing_if="Option::is_none")]
    continuation_v1:Option<Continuation>,
    #[serde(default,skip_serializing_if="Option::is_none")]
    thinking_v1:Option<native_think::State>,
    #[serde(default,skip_serializing_if="Option::is_none")]
    thinking_window_v1:Option<ThinkingWindow>,
    #[serde(default,skip_serializing_if="Option::is_none")]
    cenv_v1:Option<CenvContext>,
}
