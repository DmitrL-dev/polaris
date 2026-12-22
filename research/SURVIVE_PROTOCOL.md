# A choice that plans for survival: protocol

21 December 2026, before the scored runs. Baseline: `664faa8`.

## Development, on worlds that support no claim

We used 256 worlds of series `dev`. An autopsy of 64 of them gave two findings.

- The agent pays to cultivate a source *after* eating from it. Cultivation only
  acts at the next meal, so the first regrowth is always slow. Paying one action
  earlier costs the same.
- The agent looks one meal ahead. It can circle between two sources with no gain
  for 70–150 ticks. One poisoned meal then kills it.

We tried about ten ideas. Two were kept. Dropped, because they did not help or did
harm: gambling when no plan is left, a strict limit on cultivation, a higher
value of undiscovered sources, an inspection before a possibly fatal meal, a
discount for later meals, a scouting rule that weighs each trip against the plan,
and cultivating first together with planning (no extra gain).

On the development worlds the chosen version survived in 54 of 256 against 40.
This number is biased upwards, because we chose the best of about 40 settings.

## Version 4

Off by default. The historical state and actions must not change.

1. **Plan.** Search sequences of meals and cultivation over about 120 ticks,
   using only the agent's map, records, belief and prices. Take the sequence with
   the best average energy change among those that never run out of energy.
2. **Bold.** If no such sequence lasts, or the best one loses energy, drop the
   caution rules about exploring.

It uses no hidden information. It needs more computing per decision.

## Runs

- **New worlds.** 1,024 worlds, series `improve`, natural food rate, 1,200 ticks,
  self-evaluation and inquiry off. Arms: `base` (the published settings), `v4`,
  `cultivate-first` alone, `plan` without `bold`. On the first 256 also `v4`
  without dates, map, poison memory or heritage, and with known poison.
- **The published agent.** From its state before tick 437 with the published
  environment to tick 3,492, and from tick 2,837 in 64 new environments to 3,492.

## Criteria

- **Success.** `v4` survives to tick 1,200 more often than `base` by at least 3
  points, and the paired 99% interval excludes zero. We expect less than the 5.5
  points seen in development, so the threshold is 3.
- **No harm to the published agent.** No more deaths than `base` and at least 98%
  of its harvests in the 64 environments, and survival in the published one.
- **Memory.** Each ablation is compared with `v4` as before: 5 points, interval
  excluding zero.

Results are reported whether or not they pass.
