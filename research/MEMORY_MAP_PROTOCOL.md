# Memory map and inquiry check: protocol

Written on 21 December 2026, before the first run. Baseline: commit `9d30397`.

## What we had already seen

This is not a blind study. Before writing it we had read the selection code,
the published trajectory and the end of that trajectory. After tick 3,027 the
agent never harvests again. In the last window (3,029–3,092) its energy falls
from 191.5 to 119.5. No counterfactual run had been made.

## Study A. How often is one record necessary?

At every tick of the published trajectory except the two paid Think steps, fork
the state and repeat the tick with one food record changed. The hook sits where
the Node 9 hook sits, immediately before the choice. One arm changes one record.

| Arm | Change to `srcs[v]` |
|---|---|
| sham | Take out, put back |
| remove | Set to `None`, as in Node 9 |
| blocked | Keep the record, forbid `v` as a food target |
| timeless | Keep the place and kind, erase harvest and unripe times |

**Why `blocked` matters.** The policy knows that six sources exist. Removing a
record takes away an option and also makes a source look missing, which makes
exploration attractive. `blocked` takes away only the option.

**Trivial hypothesis.** A record is necessary exactly when it is the current
target. If this explains at least 95% of the outcomes of `remove`, the Node 9
result says little beyond "the policy reads its table".

Report changed actions and changed targets for all cases. Report separately the
cases where `v` is the node the agent stands on, because observation rewrites
that record inside the choice.

## Study B. Does a lost record cost anything?

For each start tick 437–2,636 and each `remove` that changes the action, continue
for 200 ticks under the original environment draws. Compare with the unchanged
trajectory: energy, harvests, poisoned harvests, and the first time both occupy
the same nodes for 20 ticks in a row. The start range avoids the scheduled
policy evaluations and all inquiry windows.

Prediction to be tested: if records matter beyond one tick, the mean loss of
harvests is above zero and most branches do not rejoin within 200 ticks.
Starts overlap and come from one trajectory. No p-values will be given.

## Study C. Does the inquiry mechanism help the agent?

Repeat the last 256 ticks with the same state and environment draws. Switch the
inquiry mechanism off from tick 2,837, 2,901, 2,965 or 3,029, or never.

Hypothesis: with inquiry off in the last window, the agent resumes harvesting.
If it does not, the starvation has another cause and this must be said.

## Controls

- The main pass must give the published digest `d82a6818…`. Otherwise stop.
- Every sham fork must equal the published step in action, target, energy, node
  and trace. Otherwise stop.
- The Node 9 case must reproduce: tick 654, `remove` 9, Move(14).

## Rules

All cases are reported. No decision rule, constant or input is changed. Test
code only. A dull or embarrassing result is published in the same way.
