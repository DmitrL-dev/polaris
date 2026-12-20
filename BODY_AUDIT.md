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

## What remains before full-body replay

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

This audit explains observed differences. Full replay remains unverified.
The effect of timing on later decisions outside the window is unknown.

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
