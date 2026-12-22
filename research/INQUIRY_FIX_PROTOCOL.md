# Pricing the inquiry layer: protocol

21 December 2026, before the first run. Baseline: `ae60ede`.
Problem: [the layer stopped the agent from eating](MEMORY_MAP_RESULT.md).

## Diagnosis from the code

The layer can replace the ordinary action in five ways. Two of them, the unknown
probe and the failure probe, already compare a detour with the food plan. Three
do not: testing a question, using its answer, and recalling a closed answer.
Recall has no end, because a closed question can be recalled on every tick.

## Change, version 2

Off by default. The historical version must keep its published digest.

1. A closed answer may be recorded when the ordinary action happens to agree
   with it. It may not replace the ordinary action. Nothing can be learned from it.
2. A test or a use may replace the ordinary action only at the price already
   required of an unknown probe: the food plan stays funded, the meal is not
   delayed and the reserve is not reduced. Without a food plan there is no
   replacement.

No new constants. The ordinary policy is unchanged.

## Runs

All start from the published state before tick 2,837. Arms: `history`, `v2`, `off`.

| Set | Environment draws | Energy at the start | Last tick |
|---|---|---|---:|
| Published | Published, continued by the same generator | As published | 3,492 |
| New worlds | 64 other seeds, 1 to 64 | As published | 3,492 |
| Hungry | The same 64 seeds | 30 ATP | 3,492 |

After tick 3,092 the last window (failure inquiry) continues. This is an
extrapolation chosen by us.

## Criteria

- **Safety.** In both sets of 64, v2 must have no more deaths than `off`, and
  mean harvests at least 98% of `off`.
- **Usefulness.** Report how many questions v2 opens, answers and uses. If v2
  never beats `off` on food, say that the layer is safe and still useless.
- **History.** The published digest must not change.

Failing a criterion is reported and the version is not called fixed.
