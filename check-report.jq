# Compare a single historical report with the published observation.
# An unexpected result needs review. This check never runs the model.
def digest: type == "string" and test("^[0-9a-f]{64}$");
def branch($name; $move):
  .arm == $name and .action == $move and .atp == 185.5 and
  (.graph_sha256 | digest) and (.choice_agent_before_sha256 | digest) and
  (.choice_agent_after_sha256 | digest) and
  .choice_agent_before_sha256 == .choice_agent_reconstituted_sha256 and
  (.physical != null) and (.graph != null) and (.execution != null) and
  has("proposal") and has("endpoint") and has("receipt_consumption");
if length != 1 then error("expected one JSON document") else .[0] end |
.schema == "dot-node9-graph-necessity-v1" and .snapshot == 653 and .action_tick == 654 and
.verdict == "MEMORY_NECESSARY_IN_THIS_STATE" and
(.untouched | branch("untouched"; "Move(9)")) and
(.sham | branch("sham"; "Move(9)")) and
(.ablation | branch("remove"; "Move(14)")) and
((.untouched | del(.arm)) == (.sham | del(.arm))) and
.untouched.choice_agent_before_sha256 == .untouched.choice_agent_after_sha256 and
.ablation.choice_agent_before_sha256 == .untouched.choice_agent_before_sha256 and
.ablation.choice_agent_before_sha256 != .ablation.choice_agent_after_sha256 and
.ablation.physical == .untouched.physical
