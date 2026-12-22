# A choice that plans for survival: result

21 December 2026, macOS ARM64, Rust 1.98.1. [Protocol](SURVIVE_PROTOCOL.md) and
code committed before the scored runs, as `25fbf46`. A second run on a clean
build gave identical files.

## Version 4 survives more often

1,024 new worlds, alive at tick 1,200. Differences are paired against `base`,
with 99% intervals.

| Arm | Alive | Difference, points | Median life |
|---|---:|---|---:|
| base (published settings) | 136 (13.3%) | | 57 |
| **v4** | **187 (18.3%)** | **+5.0 [+2.8, +7.2]** | **103** |
| plan, without bold | 185 (18.1%) | +4.8 [+2.7, +6.9] | 102 |
| cultivate first, alone | 169 (16.5%) | +3.2 [+1.5, +4.9] | 103 |

The criterion was at least 3 points with an interval above zero. **It is met.**
v4 saved 64 agents that `base` lost, and lost 13 that `base` saved.

About two thirds of the gain comes from one change of order: pay for cultivation
before the meal, not after it. The bold rule adds almost nothing.

## Memory still carries it

First 256 worlds, where v4 survives in 37:

| v4 without | Alive | Difference, points |
|---|---:|---|
| food dates | 3 | −13.3 [−18.8, −7.8] |
| map | 1 | −14.1 [−19.7, −8.5] |
| memory of poison | 0 | −14.5 [−20.1, −8.8] |
| parent's heritage | 3 | −13.3 [−18.9, −7.6] |

All four pass the criterion.

With the true poison given at every tick, v4 survives in 88 of 256. This is an
upper bound, but it shows where most of the remaining loss is: food that turns
poisonous without warning.

## The published agent

| Set | Arm | Alive | Harvests | Mean energy |
|---|---|---:|---:|---:|
| Published world, ticks 437–3,492 | base | 1 of 1 | 676 | 195.5 |
| | v4 | 1 of 1 | 676 | 196.1 |
| 64 new environments, ticks 2,837–3,492 | base | 64 of 64 | 145.4 | 195.7 |
| | v4 | 64 of 64 | 145.4 | 195.6 |

**No harm, and no gain.** She already has a full map, cultivated food and a full
reserve. Version 4 helps in the first few hundred ticks, which she has passed.

In both arms the inquiry layer is off. With it, the published version
[dies at tick 3,208](INQUIRY_FIX_RESULT.md).

## Ideas that failed

They were tried on development worlds only and are not in the code.

- **Moving instead of standing still before death.** The agent freezes when no
  plan is left. We took this for the cause of death. It is a symptom: walking
  only spent the last energy sooner.
- **Inspecting before a possibly fatal meal** did not help.
- **A scouting rule that weighs each trip against the plan** did worse than the
  simple rule.

## Limits

- Most agents still die. The generator makes many worlds that are very hard.
- One generator, one set of prices.
- v4 searches more per decision. We did not compare it with `base` at equal
  computing cost.
- The switch is reachable only from test code. No running agent uses it, and an
  older version cannot read a state that has it on.
- All 78 non-ignored `stakes_life` tests pass. The published digest, the Node 9
  result and the data of the earlier studies are unchanged.
