# Export only decision fields and equality checks from one native report.
def row: {arm, action, atp, graph_sha256, choice_agent_before_sha256,
  choice_agent_after_sha256, choice_agent_reconstituted_sha256};
{schema:"polaris-node9-excerpt-v1", snapshot, action_tick, verdict,
 untouched:(.untouched|row), sham:(.sham|row), ablation:(.ablation|row),
 controls:{
   sham_equal: ((.untouched|del(.arm)) == (.sham|del(.arm))),
   environment_equal: (.untouched.physical != null and
                       .untouched.physical == .ablation.physical)
 }}
