# Hungry world: protocol

21 December 2026, before the first scored run. Baseline: `2f05677`.

## Why

In the published world the agent held at least 190 of 200 units of energy on 84%
of ticks. Good and mediocre policies look alike there. All earlier results also
come from one graph. Here we ask which parts of the agent help it to survive
when food is scarce, on many graphs.

## World

Each case is a new birth: its own random graph of 32 nodes, its own parent that
lived in the same world, 40 units of energy, up to 1,200 ticks. The poison swaps
between the two food kinds with probability 1/200 per tick, as in the published
environment. These draws are shared by all arms of a case.

Scarcity is one number, F. Food regrows in at least F ticks: every regrowth
period below F is raised to F. Levels: 8 (the natural law), 24, 32, 40, 48. The
agent already assumes periods of 8–48, so no level lies outside its beliefs.
Yields, prices and the decision code are unchanged.

## Arms

| Arm | Difference from `full` |
|---|---|
| full | Ordinary policy, flags (true, false, false), no inquiry, no self-evaluation |
| no-dates | Forgets when food was harvested or seen unripe, before every tick |
| no-map | Forgets places, roads and food before every tick |
| no-poison-memory | Belief about poison returns to 50/50 before every tick; it can still inspect |
| no-memory | `no-map` and `no-poison-memory` together |
| no-heritage | Born without the parent's map, laws and belief |
| known-poison | Told the true poison before every tick. An upper bound, not an agent |
| inquiry-v2 | `full` with the repaired inquiry layer from the first tick |
| flags 0–7 | All fixed settings that self-evaluation can choose from |
| self-evaluation | Historical procedure every 25 ticks up to tick 400 |

## Cases

- **Choice of the main level.** 128 worlds, series `pick`, arm `full` only. The
  main level is the one where the share alive at tick 1,200 is closest to 50%.
  On a tie, the lower F.
- **Test.** 256 other worlds, series `test`. The first eight arms run at every
  level. The flag settings run at the main level. Self-evaluation is slow and
  runs at the main level on the first 64 worlds.

## Measures and criteria

Main measure: share alive at tick 1,200. Second: mean lifetime, capped at 1,200.
Differences from `full` are paired by world, with 99% normal intervals.

At the main level a part **helps** if removing it (or, for additions, adding it)
moves survival by at least 5 points in the expected direction and the interval
excludes zero. It **harms** if the same holds in the other direction. Otherwise
we say that no effect was shown.

- If `no-memory` is not worse than `full`, the central claim that memory matters
  for life fails in this world, and we will say so.
- If `inquiry-v2` does not help, we will recommend leaving it off.
- If no flag setting beats `full`, self-evaluation has nothing to find here.

All levels and arms are reported. Before this text was committed we ran only a
smoke test on series `smoke`, to see that the code runs. It printed no scores.
