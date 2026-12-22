# Hungry world: result

21 December 2026, macOS ARM64, Rust 1.98.1. Protocols:
[first study](HUNGRY_WORLD_PROTOCOL.md) (`93e9a45`) and
[confirmation](HUNGRY_WORLD_CONFIRM_PROTOCOL.md) (`87f9c9c`), each committed
before its run. Second runs gave identical files.

## 1. The published life is a rare one

We did not need to make the world hungrier. On new graphs, at the natural food
rate, 39 of 256 agents (15%) with the published settings were alive at tick
1,200. Half were dead by tick 59. The published agent lived past 3,000.

This is not a fault of the new bench. The historical birth function gives the
same picture: 68 of 256 (27%) alive at tick 400, against 17 of 64 (27%) for the
matching arm here.

Many of these worlds may be impossible. A planner that knows the whole map and
all future swaps survived in 15 of the first 64. It is a limited search, so its
failure is not a proof. The published settings survived in 9 of the same 64.

**One recorded life says little about how well the agent lives in general.** We
do not know by which rule the published world was chosen; that is in the closed
archive.

## 2. Memory matters for life

Confirmation, 256 new worlds, alive at tick 1,200. Differences are paired
against `base`, with 99% intervals.

| Arm | Alive | Difference, points | Mean life |
|---|---:|---|---:|
| base (published settings) | 39 (15.2%) | | 293 |
| no-dates | 3 (1.2%) | −14.1 [−19.7, −8.5] | 91 |
| no-map | 0 | −15.2 [−21.0, −9.4] | 46 |
| no-poison-memory | 0 | −15.2 [−21.0, −9.4] | 40 |
| no-memory | 0 | −15.2 [−21.0, −9.4] | 28 |
| no-heritage | 4 (1.6%) | −13.7 [−19.4, −7.9] | 67 |
| known-poison (upper bound) | 55 (21.5%) | +6.2 [+2.1, +10.4] | 368 |
| inquiry-v2 | 36 (14.1%) | −1.2 [−3.4, +1.1] | 277 |
| old settings | 14 (5.5%) | −9.8 [−14.6, −5.0] | 168 |
| self-evaluation | 36 (14.1%) | −1.2 [−3.4, +1.1] | 281 |

By the criteria set in advance:

- **Food dates, map, memory of poison and the parent's heritage each help.** No
  agent without a map or without memory of poison survived.
- **Self-evaluation helps.** From the old settings it raised survival from 14 to
  36 worlds: +8.6 points [+4.1, +13.1]. It nearly reached the best fixed setting.
- **Inquiry shows no effect.** We recommend leaving it off.
- **Knowing the poison would add 6 points.** That is the room left for a better
  belief about poison.

This changes two of our own recent statements. In the [memory map](MEMORY_MAP_RESULT.md)
losing one record cost little, and self-evaluation never changed a setting. Both
hold for the published life, which was well fed and already had the best setting.
Neither holds for new births.

## 3. The need gate kills

The old settings contain a gate that stops the agent from cultivating food when
expected income reaches 1.25 per tick. In the first study all four settings
without the gate survived in 14.1–14.5% of worlds, and all four with it in
3.9–4.7%. The number 1.25 does not include the cost of executor service. That may
be the reason; we have not tested it.

## 4. Slower food

Alive at tick 1,200 of 256, old settings:

| Food regrows in at least | 8 (natural) | 24 | 32 | 40 | 48 |
|---|---:|---:|---:|---:|---:|
| Agents alive | 10 | 1 | 0 | 0 | 0 |
| Planner that knows all, of 64 | 15 | 8 | 1 | 0 | 0 |

From 32 ticks the world is too hard to measure anything.

## What went wrong in our own protocols

- The first study took the old settings as `full`. So few survived that a removed
  part could not lose 5 points. By its own criteria it shows no survival effect
  for map, dates or poison memory. The effects above come from the confirmation.
- No level came near the planned 50% survival. The rule chose the natural world.
- The confirmation protocol calls the old settings "the setting of the published
  agent". This is wrong. The published agent used (false, true, false) on every
  tick, which is `base`. The runs are not affected.

## Limits

- Every arm changes a hand-written policy that expects its memory. A policy
  designed to work without memory might do better than `no-memory`.
- All graphs come from one generator. The rules and prices are the same.
- The planner and the comparison with the historical function were added after
  the first result. They are exploratory.
- The body takes no part in these runs.
- All 78 non-ignored `stakes_life` tests pass, and the published digest and the
  Node 9 result are unchanged.
