# The body: what is connected, and the first organ that reaches a choice

Beside the graph that chooses runs a much larger state called the body. This
study asks which of its parts do anything, and then gives one of them a job.
The body is not public, so outsiders can check the tables but cannot repeat the
runs. All runs were made by us, on Linux x86-64.

"Organ", "asleep", "hear" and "feel" are working names for parts of a program.

## The body slept through the recording

In the recorded life the body received a vector of zeros and a constant score on
every tick. It was built for an energy scale of up to 1,500, while the world gives
at most 200. It falls asleep below 200 and wakes above 600, so it fell asleep on
the first tick and could not wake.

Its own instruments did not show this. An empty neural field makes no prediction
errors, and one instrument turned that into an accuracy of 100%.

The recorded actions are not affected, because they never used the body.

## Which parts reach other parts

The body has 232 stored parts, from organs to plain counters. We replaced one
part at a time with an earlier or a blank value and compared the next six ticks
with an untouched copy. Learning was switched off, as in the recording.

The awake body differs in three ways: the energy scale fits the world, the input
and the score change, and the attention block is switched off.

| What happened | Asleep | Awake |
|---|---:|---:|
| Changes and reaches other parts | 9 | 13 |
| Does not change but reaches other parts | 4 | 6 |
| Changes and reaches no other part | 41 | 54 |
| Does not change and reaches no other part | 61 | 50 |
| Empty | 103 | 95 |
| The test cannot run without it | 9 | 9 |
| Could not be tested | 5 | 5 |
| **Links between parts** | **28** | **103** |

The links leave out our own switch for the attention block, `without_attention`.
Each state was measured on one body, for six ticks. A slower link would be missed,
and a part that reached nothing here is not proven useless.

Data: [anatomy.tsv](data/anatomy.tsv). `works` changes and reaches others,
`unheard` changes and reaches nobody, `constant` does not change but reaches
others, `still` does neither, `vital` stops the test when replaced.

## Hearing and honest instruments

The body is now told what the agent just did, what it cost and what came of it.
The news enters nine cells in the middle of the field. On 16 new lives we read the
last action from the state of the body alone and were right in 96.0% of cases
(95% interval 93.9–97.5%). Guessing gives 16.7%.

The instruments were rebuilt so that they can answer "not measured". The old one
showed about 87% accuracy on the awake body. The new one shows 0.4% on average in
a trial life of 1,200 ticks. The body does not foresee its own life yet.

## The first organ that reaches a choice

The organ remembers how a food looked to the body and what the body felt after
eating it. It learns to tell the two foods apart with a local rule that moves
only by its own mistake. When the graph asks which food is poisonous, the organ
answers from the latest meal.

The criterion was written before the scored run. We cut out the graph's own memory
of poison on every tick and put the organ's answer in its place. The run used 64
new worlds, the same ones for every row, and stopped at tick 1,200.

| What fills the gap | Mean life, ticks | Alive at tick 1,200 |
|---|---:|---:|
| Nothing was cut: the graph's own memory | 437.2 | 18 |
| A plain note of the last meal | 249.2 | 8 |
| **The organ** | **170.9** | **4** |
| The organ, when the body is told that all food is alike | 108.6 | 0 |
| Nothing | 40.9 | 0 |
| The organ, when the feeling after a meal is random | 30.6 | 0 |
| A coin | 29.4 | 0 |

- The organ adds 130 ticks to an empty place (95% interval 67–204) and 140 to
  the organ with a random feeling (74–219). It passed the criterion, one part of it
  narrowly: 0.624 of the plain note's gain against a limit of 0.6.
- It is worse than the plain note by 78 ticks (15–152).
- About half of the gain remains when all food looks alike, so that half does not
  come from telling foods apart. The other 62 ticks do (14–123).

The organ works only in this test. In an ordinary tick it is not connected to the
choice. All new behaviour is switched off by default.

Data: [organ_lives.tsv](data/organ_lives.tsv), one line per life.
