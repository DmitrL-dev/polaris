# Memory map and inquiry check: result

21 December 2026, macOS ARM64, Rust 1.98.1. [Protocol](MEMORY_MAP_PROTOCOL.md)
committed first, as `1ce5e60`. All controls passed: the main pass gave the
published digest, 18,277 sham forks matched, Node 9 gave Move(14), and a second
run gave identical files.

## 1. The inquiry layer stops the agent from eating

| Inquiry layer | Harvests, ticks 3,029–3,092 | Energy at 3,092 |
|---|---:|---:|
| On, as in the published history | **0** | **119.5** |
| Off from 3,029 | 14 | 200 |
| Off from 2,965 | 15 | 200 |
| Off from 2,901 | 15 | 200 |
| Off from 2,837 | 15 | 200 |

On 60 of these 64 ticks the layer replaced the ordinary choice. The ordinary
choice was usually to travel towards food. The replacement was usually to wait.

The layer recalls a closed lesson and prefers an action for which the lesson
predicts "yes". The most frequent lesson here is about `Ready`, which means that
the executor needs no service. It does not mean that food is ripe. Waiting uses
no executor, so waiting keeps the prediction true. The prediction comes true and
the same choice is made again. Nothing compares the value of a recall with the
food given up, and nothing limits repeats.

During all 64 ticks the failure inquiry reported `NoQuestion`.

In the three earlier windows the layer neither raised nor lowered the number of
harvests (15, 14 and 14 with or without it). We found no benefit to feeding in
any window. The archive has the same ending, so this happened to the recorded
agent and not only to the model. We have not tested what follows tick 3,092.
[A later study](INQUIRY_FIX_RESULT.md) continued it: the agent dies at tick 3,208.

## 2. Necessary records are common

There were 18,277 cases: one record, one tick.

| Arm | Action changed | Ticks with at least one change |
|---|---:|---:|
| Remove | 2,086 (11.4%) | 1,656 of 3,090 |
| Blocked | 1,590 (8.7%) | 1,590 |
| Timeless | 1,645 (9.0%) | 1,084 |

Node 9 was not an exception. On about half of all ticks some record was
necessary for the action.

## 3. Most of this is the policy reading its table

The trivial hypothesis agreed with 90.0% of `remove` outcomes for actions and
93.3% for targets. That is below our 95% threshold, so it is rejected as stated.
The remainder has a dull explanation:

- 450 actions changed after removing a record that was *not* the target;
- 445 of those sent the agent to an unvisited node;
- with `blocked`, which hides the option but keeps the count of known sources,
  only 4 such changes remain.

The removal itself makes the agent believe that a source is missing. The Node 9
experiment contains this artefact. With `blocked`, the agent leaves node 2 for
node 0 on its way to food at node 7. So the need for the record stands, and the
destination 14 is a product of the way we removed it. Erasing only the dates of
that record left Move(9) unchanged.

Agreement is a weak measure here, because most removals change nothing. We
should have chosen a better one in the protocol.

## 4. A lost record rarely costs much

We continued 1,609 branches for 200 ticks.

| Difference from the original | Mean | Median |
|---|---:|---:|
| Harvests | −2.9 | −1 |
| Energy | −0.8 | 0 |

Only 126 branches occupied the same nodes for 20 ticks in a row. None died.
The Node 9 branch ended with 2 fewer harvests and 2.5 less energy.

Starts overlap and come from one trajectory. Energy is a poor score in this
world: the agent held at least 190 of 200 units on 84% of all ticks.

## What this means for earlier claims

| Claim | After this study |
|---|---|
| A record was necessary for one decision | Stands |
| The agent then "takes a different road" to 14 | True, but 14 depends on the removal method |
| 61,840 comparisons | Correct count, not independent evidence. They check one deterministic run |
| The agent evaluates its own policy | 17 evaluations, 164,645 simulated steps, no change of settings |
| Inquiry tests its own predictions | It does, and in the last window that starved the agent |
| The body and behaviour are linked | Still only from graph to body. The body receives a zero input |

**Later correction.** On [new graphs](HUNGRY_WORLD_RESULT.md) memory and
self-evaluation both matter a great deal. The small effects in sections 2–4 and in
the table describe this one well-fed life.

## Limits

One agent, one world, one environment stream. The choice code is unchanged. The
native tree on this branch has extra test code, so `NATIVE.sha256` no longer
matches and the public launchers will refuse to run here.
