def row($arm; $action):
  .arm == $arm and .action == $action and .atp == 185.5 and
  all([.graph_sha256, .choice_agent_before_sha256, .choice_agent_after_sha256,
       .choice_agent_reconstituted_sha256][]; type == "string" and test("^[0-9a-f]{64}$")) and
  .choice_agent_before_sha256 == .choice_agent_reconstituted_sha256;
.schema == "polaris-node9-excerpt-v1" and .snapshot == 653 and .action_tick == 654 and
.verdict == "MEMORY_NECESSARY_IN_THIS_STATE" and
.controls == {environment_equal:true, sham_equal:true} and
(.untouched | row("untouched"; "Move(9)")) and
(.sham | row("sham"; "Move(9)")) and
(.ablation | row("remove"; "Move(14)")) and
((.untouched | del(.arm)) == (.sham | del(.arm))) and
.untouched.choice_agent_before_sha256 == .untouched.choice_agent_after_sha256 and
.ablation.choice_agent_before_sha256 == .untouched.choice_agent_before_sha256 and
.ablation.choice_agent_before_sha256 != .ablation.choice_agent_after_sha256
