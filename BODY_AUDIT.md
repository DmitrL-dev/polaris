# Body replay audit

The historical reports are preserved verbatim. This follow-up uses the
original and baseline replay snapshots for ticks 634–655. Neither branch
was extended. It is separate from removal of the food record at tick 654.

## Observations

| Difference in decoded bodies | Count over 22 pairs | Interpretation |
|---|---:|---|
| Timing sensor entries | 4,752 | Samples appear in multiple queues and aggregates |
| Working memory timestamps | 253 | Each new timestamp persists in later frames |
| Map order | 132 | Six maps per pair contain the same entries in different orders |
| Substrate intensity | 21 | First unequal value at 635, after the first differing time sample |
| Digest of serialized owner | 22 | Derived from the serialized bytes |

Counts include retained values. They are not independent events. The map
paths cover curiosity topics, hypothalamus baseline, deficit and dominance
counts, meta-reflection statistics and parallel cognition assignments.
The comparator reports changed order separately and recurses into matching
keys. These groups exhaust its reported differences for this window.

The **state inside the graph checkpoint** matched on all ticks. Checkpoint
envelopes also bind body and event hashes. Their bytes can diverge while the
contained state stays identical. No difference in executed move or energy
was observed on this route.

## Source and test

Source revision `f263a3bbb7a48b5e7518a008d913a4915415834e`, feature
`astra-continuity-proof`, default features disabled. File locations below
refer to polaris-core/src in that revision.

- `lifecycle.rs:17010–17030` writes wall-clock seconds into memory in this
  build. `substrate_sensor.rs:492–563` stores measured phase and wall times.
- `substrate_sensor.rs:581–590` computes pressure. `lifecycle.rs:15027–15029`
  supplies it to drive integration before the current sensor is closed.
- `hypothalamus.rs:624–638` calculates Substrate. Integration applies the
  bias and deficit bonus and sorts drives. The fourth entry was checked by
  name on both sides for all 22 pairs.

The private diagnostic checked the recorded body digests before decoding.
Using the original tick 633 as the shared starting point, both predicted
values matched at every tick. Swapping the timing traces left only the common
first tick matched. The [portable calculation](timing/README.md) covers the
remaining 21 pairs with exact f32 comparisons. Summary extraction used jq
outside Rust and the recorder. The initial debug comparison timed out at
360 seconds. The same optimized source completed in 102.15 seconds.

## Reconstructing tick 654

A private test restored body 653, advanced the native cycle and applied the
energy change from the unmodified graph branch. The serialized result matched
the pinned event for tick 654 at 60,612,392 bytes with SHA-256
`c5695d5866cac61b32a95d2927ae40a9b4ba16da9155c070a62264138f8aefd7`.

A separate reader extracted the memory timestamp, wall duration, phase samples
and key permutations from the archived target. The test orders computed
entries by ranks of encoded keys. It imports no map values. With only the six
maps from the earlier comparison, the decoded differences were the order of
two entries in `global_workspace.winners_by_source` and the derived owner
digest. Recording the seventh permutation resolved both.

Three negative controls failed as expected. Adding one second changed the
digest at constant length. Swapping the final two-key map order reproduced
the 60,612,393-byte mismatch. Removing phase 2 stopped the replay at the
first unexpected call.

The hooks are test-only. This retrospective check covers one CPU cycle with
at most one sample per phase and no kernel samples. It cannot establish
reproducibility from the predecessor alone or a complete process restart.
The live snapshot format is unchanged.

| Private evidence | SHA-256 |
|---|---|
| Starting body | `e170bbde081e90bff4fedc446053a84d15a060619a60e3e81001c26135d8abb9` |
| Replay inputs | `7f39b967dc18569cdc4e06ca587a5bdff11de2838d62628ed7967126ee32cd64` |
| Reconstruction receipt | `623fe73166c0fdaba59ac05d2138018445495c26bfea0bb69f860ae9b2733290` |

## Cross-host reconstruction

Starting from the birth snapshot, the test ran 3,092 consecutive native
cycles on Linux x86-64 and macOS ARM64. After every cycle the serialized
body matched the length and SHA-256 in the archived event. The next cycle
used the in-memory result. No intermediate body was loaded. Both complete
lists of per-tick digests matched. The last digest was
`1d839f5fc6e8bd1aaeb225bff456c83ec05fd1c3ebe1adbd1f025bf6dafc7540`.

This was **retrospective reconstruction with archived inputs**. In particular,
the full run supplied each graph energy effect and used later snapshots to
resolve ties. It cannot show what decisions would emerge from birth alone.
A separate 22-step run started at 633 and advanced the graph, endpoint and
body together through 655. It checked each action, execution, receipt,
environment transition, graph checkpoint and body. That window precedes
the first eviction. The public package contains graph inputs for both
the Node 9 intervention and the separate birth forecast.

### Where the unassisted comparisons diverged

- On ARM64 the native activation differed at tick 634. A separate comparison
  at 654 isolated one float32 step in each of 1,024 self-state entries.
  The portable test mode uses `libm::expm1f` to evaluate tanh for small inputs.
  Linux used its native tanh. Ordinary runs retain the original activation.
- At 200, the body recorded its process ID. We recovered the historical
  reading from the archived snapshot at 633. Replay only uses this number
  as serialized telemetry. Host queries use the actual process ID.
- At 1,000, the identity reference read the system clock independently.
  Replay used the recorded working-memory second for that cycle.
- At 1,025, the topic map exceeded its 1,024-entry capacity. The original
  maximum selection keeps the last equal candidate in hash iteration order.
  A different tied topic disappeared even with the serialization order fixed.
  The unassisted choice therefore changed the contents of memory.

For the 2,068 evictions, the private reader compared consecutive archived
key sets and recorded the removed key's rank in the sorted prior keys,
or 1,024 for the newly inserted candidate. In 1,550 cases the previous
iteration tail disappeared. In six cases the new candidate disappeared.
The test checks that each selected candidate has maximal familiarity.
These ranks encode historical outcomes. They do not predict them.

### Verification boundaries

The ignored Rust test `archived_body_trajectory` requires private data.
Its `window` mode replays the graph segment. The `life` mode supplies graph
effects without eviction ranks. Of these three modes, only `retrospective`
uses those ranks. A later [continuous replay](FORECAST.md#continuous-replay-on-two-machines)
uses the same ranks in a separate test, `birth_forecast`, and computes
graph effects on every tick from birth.
The Mac used `DOT_BODY_MATH=portable`. The x86-64 run left it unset.
Source builds used Rust 1.98.1 on both machines. All replay hooks are
test-only.

The following digests identify private records. The list digest covers
one ASCII line per tick with decimal tick, a space, lowercase SHA-256 and LF.
The list comparison used awk and cmp outside Rust and the recorders.

| Record | SHA-256 |
|---|---|
| Archive extraction | `b930c35ca75171c102e3e834a9e67ccbed3db350c921c59803e60031b6e9a0d9` |
| Eviction extraction | `1285ce1a70d6566646af8f6ad2294b4a446eadc4de49e1711f5f7505acf2cfae` |
| Linux trajectory receipt | `8d5c587b2d4aa8fe0a7f0e6881bb3f59b0bafb8d3bba0df0fdbb9d190afe0557` |
| Mac trajectory receipt | `1bd0ba43e7d8b58280bade539008a907b33623de19db63691c0fac77595b26e2` |
| Matched digest list | `d59eaf7782898a1f895f6c9a6e6f00acfaa49586ef75b7effad30a65916e972b` |

## What remains before independent full replay

Record external inputs at their point of use and version a deterministic
tie rule for new trajectories. Preserve legacy readers for older snapshots.

1. Retain per-cycle UTC seconds, phase timings, kernel timings and the whole
   cycle duration at the points where the original run consumed them.
   In replay mode reject missing, duplicated or out-of-order inputs.
   Keep real replay performance measurements in a separate log.
2. Preserve historical map order for legacy snapshot comparisons. For a new
   format specify stable key ordering and version the format. Check iteration
   dependencies before changing any live map representation.
3. Compare unmodified serialized bodies, full events, graph envelopes and
   executed decisions against sealed originals. Retain negative controls
   with altered time and map order. Never drop fields or rewrite prior hashes
   to turn a mismatch into a pass.

The separate [forward model](FORECAST.md) reproduced the actions under a
specified operator schedule and environment. Exact historical body bytes
still require external observations. Timing effects outside the controlled
window remain unmeasured.

## Evidence digests (SHA-256)

| Private artifact | Digest |
|---|---|
| Original baseline diagnostics | `f14d7151ccf08d4900599e831b46ff69470e4823de8864e5b69abfc6edad804c` |
| Paired body diagnostics | `b419af1a38471a201257a4d05174d2ba03d9144f3151868ff104631a0301c5d6` |
| Optimized build receipt | `d5f121dd34e9f2dc83ba37ed0ec934788a9483cbc5c1e0192b8d7af2f71b7a5c` |
| Paired comparison receipt | `f434ee1f53cfa71b75a65e6de1c373aa7fbdd5c0988669287408a2671776c875` |
| Portable check receipt | `28f528ba4d09d1d4adfd263bb09e5bc9e3419f59d5706833a32467ff3b731a06` |

Digests provide identifiers for authorized review. The private artifacts
cannot be reconstructed or independently authenticated from this export.
