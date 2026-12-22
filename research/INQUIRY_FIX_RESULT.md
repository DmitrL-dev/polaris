# Pricing the inquiry layer: result

21 December 2026, macOS ARM64, Rust 1.98.1. [Protocol](INQUIRY_FIX_PROTOCOL.md)
committed first, as `ce5dab4`. A second run gave identical files, and the
published digest did not change.

## The historical version starves

Ticks 2,837–3,492. The last window was continued past tick 3,092 by our choice.

| Set | Arm | Runs | Deaths | Mean harvests |
|---|---|---:|---:|---:|
| Published world | history | 1 | **1**, tick 3,208 | 44 |
| | v2 | 1 | 0 | 147 |
| | off | 1 | 0 | 147 |
| 64 new worlds | history | 64 | **63** | 41.9 |
| | v2 | 64 | 0 | 145.3 |
| | off | 64 | 0 | 145.4 |
| 64 new worlds, start at 30 ATP | history | 64 | **63** | 41.8 |
| | v2 | 64 | 0 | 145.3 |
| | off | 64 | 0 | 145.4 |

The published history stops 116 ticks before the death we found by continuing it.

**Correction, 22 December 2026.** "Starves" is not exact for the published world.
Waiting ran the energy down from 119.5 at tick 3,092 to 2 at tick 3,207. The
agent then ate at node 3. The food was poisonous and took the energy to −5. A
safe meal would have kept it alive at that tick. The numbers in the table are
unchanged. See [fix_trace.tsv](data/fix_trace.tsv).

## Verdict

**Safety: passed.** v2 had no deaths, and its harvests were 99.92% of `off` in
both sets of 64.

**Usefulness: none found.** v2 never gathered more food than `off`. It was equal
in 59 worlds and worse in 5. In the 64 new worlds it opened 399 questions,
answered 395 and used 368 answers, and none of this improved feeding.

So the layer is now safe and still useless for feeding. Its questions concern
executor service and unvisited exits, and the ordinary policy handles both.

## What changed

Version 2 is a switch, off by default. A closed answer no longer replaces the
ordinary action. A test or a use replaces it only when the food plan stays
funded, the meal is not delayed and the reserve is not reduced. This is the rule
the layer already used for unknown probes. The ordinary policy is unchanged.

## Regression checks

- All 78 non-ignored `stakes_life` tests pass, as they do at `9d30397`. Each ran
  in its own process and empty folder.
- The Node 9 result file is byte-identical (`cc46a1bf…d775`).
- The memory map gives identical files after the change.
- The other 2,869 tests of the crate were not run.

## Limits

- "New worlds" means new seeds for the environment draws: the same graph, and
  the same agent state at tick 2,837. The runs are not independent agents.
- We tested the two changes together, not separately.
- The hungry start recovers within a few harvests, so it is a weak test of scarcity.
- The switch is reachable only from test code. No running agent uses it.
- A state with the switch on cannot be read by the historical version.
