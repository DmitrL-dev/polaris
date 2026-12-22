# Can the agent avoid poison by thinking harder? Result: not at these prices

21–22 December 2026. **This is development work, not a confirmed study.** There
was no protocol before it. All numbers come from the same 1,024 worlds of series
`dev`, with version 4 of the choice as the baseline. None of the variants was
adopted, so nothing was run on fresh worlds.

## Where the loss is

| Version 4 with | Alive at tick 1,200, of 1,024 |
|---|---:|
| its own knowledge | 216 |
| the true poison shown whenever it stands at a source | 310 |
| the true poison known everywhere | 320 |

A free and exact check at the source would save 94 agents. Almost all the value
of knowing the poison is in the moment before eating.

## Buying that knowledge does not pay

We tried 21 variants in three rounds.

| Group | Variants | Alive, range |
|---|---:|---:|
| Inspect while waiting for food to ripen | 7 | 186–217 |
| Inspect in front of ripe food | 3 | 179–217 |
| Never inspect for poison | 1 | 209 |
| Do not pay to confirm a bite | 1 | 218 |
| Avoid meals whose poison would leave no way out | 3 | 211–221 |
| Combinations | 6 | 176–224 |

The more the agent inspected, the fewer agents lived. The best variant, 224, has
a paired difference of +0.8 points with a 99% interval of [−0.0, +1.6]. We had
set a stopping rule before the last round: adopt nothing unless the interval is
above zero. It is not. After 21 attempts a gain of this size can be luck.

## Why

- The poison moves about 5 times in 1,000 ticks.
- The agent is poisoned 4.7 times in 1,000 ticks: **about one bite per move**.
- Six times more inspections cut the bites only from 4.7 to 4.1.

So roughly 45 extra inspections prevent one bite. A bite costs 16 units of
energy: 6 lost and 10 not gained. An inspection costs at least 0.5, plus wear.
One bite is close to the cheapest way to notice that the poison has moved.

## What could still help

- A cheaper or a remote sign of poison. That changes the world, not the agent.
- A larger reserve before the move happens. Version 4 helps in this way.

## Limits

- One set of prices, one swap rate, one generator of worlds.
- The variants are simple rules with thresholds. A policy that plans over its
  own future beliefs was not tried and might find more.
- "Free and exact" removes both the price and the 5% error of an inspection. We
  did not separate the two.

## Data and checks

[variants.tsv](data/poison/variants.tsv) has every run. The three rounds are
kept as [patches](data/poison/) against commit `394a6c3`; they are not in the
code. The first patch was rebuilt afterwards and gave the same 4,096 rows.

The runs were made on Linux x86-64. There, the published digest and the data of
the memory map, the inquiry repair, the 1,024 test worlds and the published
agent's check are byte-identical to those from macOS ARM64.
