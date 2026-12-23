# Architecture

This guide follows one tick through the code used by the two public experiments. Paths are relative to [`native/assembly/polaris-core/src`](../native/assembly/polaris-core/src). The crate contains much more than these paths; see [what is outside this guide](#outside-this-guide).

<p>
<picture>
  <source media="(max-width: 640px)" srcset="../assets/architecture-en-narrow.svg">
  <img src="../assets/architecture-en.svg" width="100%" alt="Schematic of one tick: world, agent graph with memory, belief and choice, executor, body and physical time.">
</picture>
</p>

## The parts

| Part | What it holds | Where |
|---|---|---|
| World | Map, food sources, poison, energy ledger | `World`, `GraphSim` in [nrgraph10_core_x.rs](../native/assembly/polaris-core/src/nrgraph10_core_x.rs) |
| Public observation | The only view of the world the policy receives | [public_observation.inc.rs](../native/assembly/polaris-core/src/public_observation.inc.rs) |
| Agent | Roads, food records, inherited knowledge, saved random stream | `Agent`, `Known` in [nrgraph10_core_x.rs](../native/assembly/polaris-core/src/nrgraph10_core_x.rs) |
| Belief | Joint probability of which food is poisonous and how often that changes | `HMix` in [nrgraph10_a1base.rs](../native/assembly/polaris-core/src/nrgraph10_a1base.rs) |
| Tick | Order of observation, belief update and choice | `A1Life` in [nrgraph10_a1life.rs](../native/assembly/polaris-core/src/nrgraph10_a1life.rs) |
| Proposal and pricing | Checks that a plan can be paid for | [intent_policy.inc.rs](../native/assembly/polaris-core/src/intent_policy.inc.rs) |
| Executor | Performs the proposal, charges service and repairs | [intent_executor.rs](../native/assembly/polaris-core/src/intent_executor.rs), [resident_endpoint.rs](../native/assembly/polaris-core/src/resident_endpoint.rs) |
| Environment stream | Seeded poison swaps after tick 436 | [cenv_state.inc.rs](../native/assembly/polaris-core/src/cenv_state.inc.rs) |
| Checkpoints | Graph state bound to identity, tick, history and body hash | [graph_checkpoint.inc.rs](../native/assembly/polaris-core/src/graph_checkpoint.inc.rs) |
| Body | The large native state and its cycle | [lifecycle.rs](../native/assembly/polaris-core/src/lifecycle.rs), [stakes_checkpoint_body.rs](../native/assembly/polaris-core/src/stakes_checkpoint_body.rs) |

## The world

The map has 32 nodes and 39 roads. Six nodes carry food, three of each kind. The birth checkpoint places kind A at nodes 2, 7 and 9, and kind B at nodes 3, 8 and 18. Exactly one kind is poisonous at a time.

| Event | Energy, ATP |
|---|---:|
| Each tick | −1 |
| Move along a road | −0.5 |
| Inspect a source | −0.5 |
| Cultivate a source, which halves its regrowth time | −4 |
| Harvest safe food | +10, up to a cap of 200 |
| Harvest poisoned food | −6 |
| Repair, due after every four uses of the executor | −2 |

The agent is born with 40 ATP. The poison swaps at ticks 226 and 326. From tick 437 on it swaps with probability 1/200 per tick, drawn from a seeded stream.

## Memory

For every node, the agent may hold a `Known` record in `srcs[node]`. It stores the kind of food, the tick of the last harvest, when the source was last seen unripe, and whether it was cultivated. The agent also keeps the roads it has seen and which nodes it has visited.

Records are written by observation at the node itself. An inspection report about poison can be wrong: each kind of error has probability 0.05.

## Choice

The policy is written by hand. It has no neural network and calls no language model.

At a ripe source that it believes to be safe, the agent harvests if it can pay for the action. Otherwise it scores two kinds of plan.

- **Return to known food.** The expected yield minus the full cost of the trip, divided by the ticks it takes, including the wait for the food to regrow.
- **Explore.** The value of finding a missing source, multiplied by the chance that an unvisited node holds one, less costs, per tick.

The best score wins. If several unvisited nodes are equally near, the agent's own saved random stream picks one. See `choose_observed_until`.

At scheduled points the program also compares policy settings with simulated rollouts. In this trajectory the selected settings never changed.

### Why node 14

The code and the public fixture together explain the result at [tick 654](REPRODUCIBILITY.md#one-record-one-decision).

- With the record in place, node 9 is one step away. Its food was last harvested at tick 326 and has long regrown. That plan wins.
- The world has six sources. Without the record, the agent knows of five, so a source appears to be missing and exploration becomes worth pricing.
- Two unvisited nodes lie one step from node 2: 14 and 28. The agent proposes 14, and the exported report names node 14 as the target.
- Node 9 itself is marked as visited, so it is not a place to explore.

This is our reading of the mechanism. The experiment tested whether the record was necessary, and did not test each step of this explanation separately. The later [memory map](../research/MEMORY_MAP_RESULT.md) supports it: when the record is hidden but still counted, the agent goes to node 0 and not to 14.

## The body

The body is a separate, larger state that advances once per tick. In these experiments it receives a zero input vector and a constant evaluation score. After the graph acts, the body's energy is set to match the graph's. With this input and this energy scale the body falls asleep on the first tick and does not wake. A later [study](../research/BODY_RESULT.md) wakes it and maps its links.

The body times its own phases in [substrate_sensor.rs](../native/assembly/polaris-core/src/substrate_sensor.rs). [hypothalamus.rs](../native/assembly/polaris-core/src/hypothalamus.rs) turns the slowdown relative to the best cycle so far into the `Substrate` drive. This is how host speed enters the state.

The graph executor receives graph state, the endpoint, authority, the prior receipt, a clock policy and the environment. It is not given the drive ranking. See [the CPU experiment](../timing/DECISIONS.md#separate-historical-check).

## Where determinism ends

| Source of variation | Effect on the body | How replay handles it |
|---|---|---|
| Cycle and phase durations | Timing sensor, then `Substrate` | Recorded or virtual clock |
| Wall-clock seconds | Memory timestamps | Recorded or virtual clock |
| Process ID at tick 200 | A serialized sensor reading | Recorded or fixed value |
| Hash map iteration order | Byte order, and which of several tied topics is evicted | Recorded order and outcomes, or a fixed rule |
| Platform `tanh` | One float32 step in 1,024 entries on ARM64 | Portable implementation in test mode |

The replay hooks live in [body_replay.rs](../native/assembly/polaris-core/src/body_replay.rs) and exist only in test builds. [BODY_AUDIT.md](../BODY_AUDIT.md) reports how each source was found.

## How the experiments enter the code

| Script | Test | Source |
|---|---|---|
| [run-forecast.sh](../run-forecast.sh) | `birth_forecast` in `graph` mode | [body_trajectory.rs](../native/assembly/polaris-core/src/body_trajectory.rs) |
| [run-node9.sh](../run-node9.sh) | `dot_node9_archived_graph_necessity` | [node9_resident_test.inc.rs](../native/assembly/polaris-core/src/node9_resident_test.inc.rs), [node9_graph_test.inc.rs](../native/assembly/polaris-core/src/node9_graph_test.inc.rs) |

The later inquiry policy, active from tick 2,837 in the forecast, is in [motor_inquiry.rs](../native/assembly/polaris-core/src/motor_inquiry.rs) and is confined to the test build.

## Outside this guide

The crate preserves a long research history. It includes optional GPU, audio, vision and network modules, and modules that connect to external language models. Neither public experiment uses them. Some names, such as `qualia_channels` or `soul_bound_signature`, reflect the vocabulary of that history. They are identifiers and make no scientific claim.
