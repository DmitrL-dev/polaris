# Verify the exported observations and summary flags, without private bodies.
def score:
  .leader=="Hunger" and .bias==1 and
  ([.low,.high,.leader_score,.margin,.measured]|all(.[]; type=="number" and .>=0 and .<=1)) and
  .low <= .measured and .measured <= .high and .high < .leader_score and
  (((.leader_score - .high) - .margin)|fabs) < 1e-12;
def pair:
  .graph_same==true and .proposal_same==true and .energy_same==true and
  (.action|type=="string") and .action == .replay_action;
.schema=="polaris-decision-window-v1" and
([.historical[].tick]==[range(634;656)]) and
([.cpu_quota[].tick]==[range(634;640)]) and
([.cpu_quota[].action]==["Move(5)","Move(8)","Idle","Harvest","Move(5)","Move(16)"]) and
all(.historical[]; pair and (.replay|score) and (.archive|score) and
    ((.archive.measured==.replay.measured)==(.tick==634))) and
all(.cpu_quota[]; pair and (.limited|score) and (.normal|score) and
    .limited.elapsed_ns > .normal.elapsed_ns and .normal.elapsed_ns>0 and
    ((.normal.measured==.limited.measured)==(.tick==634)))
