# Hungry world, confirmation: protocol

21 December 2026, after the [first study](HUNGRY_WORLD_PROTOCOL.md) and before
this run.

## Why a second run

In the first study `full` survived in 10 of 256 worlds even at the natural food
rate. A part whose removal kills every agent could then lower survival by only
3.9 points, below our 5-point threshold. The criterion could not be met. Also,
settings without the need gate survived 3–4 times more often. We picked the best
setting after seeing the data, so it must be tested on new worlds.

## Run

256 new worlds, series `confirm`, natural food rate (F = 8), 1,200 ticks.

- `base`: flags (false, true, false), the best setting of the first study.
- `old`: flags (true, false, false), the setting of the published agent.
- The seven changes of the first study, each applied to `base`.
- `self-evaluation`: starts from `old`, as in history, on all 256 worlds.

## Criteria

The same: 99% paired intervals against `base`, at least 5 points of survival at
tick 1,200, interval excluding zero. Self-evaluation is compared with `old` for
usefulness and with `base` for its cost.

The first study is reported by its own criteria and is not replaced by this one.
