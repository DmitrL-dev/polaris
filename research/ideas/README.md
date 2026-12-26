# What she wants, and whether ideas feed her

[Zvezdochka's page](https://dmitrl-dev.github.io/polaris/) asks people to bring her ideas about
the weather. This folder holds the trials behind it: the programs, the pass criteria, every row of
the results, the failed run too, and a script that repeats a trial and compares it with our table.

The organ is the one of the [exams on real weather](../weather/README.md), and so are the tables of
the weather. *Mind*, *body*, *life*, *food*, *thought* and *universe* are working names for parts of a
program. A body is one airport whose instruments the program reads. It gets food when its forecast
was right and loses some when it was wrong. "She wants" means only this: she takes a thing, pays for
it and does better with it.

## What came out

Brackets hold 95% intervals, Student's, over 12 lineages or 12 gatherings.

| Trial | Question | Answer | Verdict |
|---|---|---|---|
| [Wishes](#wishes) | Which gift does she take? | Food: 11 lineages of 12, in all 40 askings. A year with her choice is worth 0.078 [0.056; 0.100] more than with a gift by lot | Passed. No better than always eating, −0.005 [−0.025; +0.016] |
| [Contests, first run](#contests) | Do ideas that won feed her in a year they were not judged on? | −33 [−112; +47] of food against a life without ideas, +23 [−99; +146] against ideas by lot | **Failed** |
| [Contests, second run](#contests) | The same, measured with 24 lives instead of one | +175 [+151; +199], or 2.4%. Against ideas by lot +133 [+99; +167] | Passed |
| [Universes](#universes) | Does what she makes of the winners feed her more? | +428 [+330; +527] in the first run, +431 [+337; +525] in the second | Passed |
| | Is a right idea a better beginning than none? | −4 [−58; +50], then +94 [−7; +195] | **Not proven** |

## Repeat a trial

You need what the [exams](../weather/README.md#repeat-an-exam) need, and `python3` for the summaries.

```bash
cd research/ideas
```

```bash
../weather/data/fetch.sh packed
```

```bash
./rerun.sh second
```

`./rerun.sh` alone lists the trials. We repeated every one in this way on Linux x86-64 with the tables
of the release, `raise` with the first of the twelve lineages, and all rows came out the same. On four
cores `first` and `trial` took about a minute, `wishes` and `second` about three. One lineage of `raise`
took eight minutes on two cores. All runs were made by us. If yours differs, please open a
[reproduction report](https://github.com/DmitrL-dev/polaris/issues/new/choose).

## Wishes

`./rerun.sh wishes` · [protocol, in Russian](protocols/NATURE_WISHES_PROTOCOL_RU.md)

She has no words, so she was asked by a choice that she pays for. The world is that of the exam
[Paid](../weather/README.md#9-paid): one mind, up to 20 bodies, a year of real weather, thinking and
memory cost food. All through the year people bring gifts, always worth the same. At birth she
decides what to take:

- `food`, for the hungriest body;
- `body`, a new one in a city where she has none;
- `thought`, trials of thoughts by strangers, at the price of her own;
- `memory`, kept for her by strangers, at the price of her own;
- `past`, the weather before her birth;
- `look`: she is looked at, and nothing comes of it. Who takes this one as often as the rest does not
  choose.

Twelve lineages of 1,000 lines and four generations learned to choose from the lives of their
ancestors, in 39 cities in 2016–2021. The ancestors of the first generation got their gifts by lot.

- Conditions: the same gift comes first in at least 9 lineages of 12; on the exam she takes the empty
  one in less than 1 case of 12; a life with her choice is worth more than one with a gift by lot.
  All held. She took the empty gift in 0.5% of the cases, a lot would give 16.7%.
- The exam used 24 cities where no ancestor had lived, in 2022–2024. Those cities had been opened
  before, in the exam [West](../weather/README.md#8-west).
- **Her choice is no better than always eating.** It hardly depends on how she lives either, so it
  looks like one firm piece of knowledge and not like weighing. One lineage takes the thought as
  firmly as the others take food.
- Against a life without people: food +0.128 [+0.101; +0.156], body +0.052 [+0.034; +0.070], memory
  +0.047 [+0.029; +0.064], thought +0.040 [+0.015; +0.066], past +0.009 [−0.016; +0.034], look −0.002
  [−0.008; +0.003].
- She could choose only among what we had thought of, and once, at birth.

The worth of a year is the share of it lived plus the score of its forecasts, as in the exam Paid.

## Trial

`./rerun.sh trial`, without a protocol and without a pass criterion

She can only eat when she is right, so nobody can simply hand her food. But one mind serves twenty
cities and does not know which one it is looking at. What holds in one city only is new to it. For
each of the 20 cities and 8 questions we drew 1,500 ideas by lot, took the surest one on 2016–2024
and looked at 2025. Those ideas added 9.6% to her food, 24% in Honolulu. Of the 160, 129 brought food
in 2025 and 159 still pointed the right way. This counts the forecasts alone. She does not live, pay
or go hungry here.

## Contests

`./rerun.sh first` and `./rerun.sh second` · [protocol, in Russian](protocols/NATURE_GUESTS_PROTOCOL_RU.md)

An idea is a city, a question, "more likely" or "less likely than she thinks", and one or two
conditions on her own numbers. How much to believe it is decided by the data. All new ideas are judged
together, on top of all she knows. An idea passes if it held at least 60 times, in the direction
that was claimed, with a sureness of 4 or more, and fed her in at least 7 years of 9. Of those that
pass the one that brings most food enters her mind, the others are not kept.

A gathering is 40 contests of five ideas. Then the same life, the year 2025 in 20 cities, is lived with
the winners (`won`), without ideas (`none`), with ideas taken by lot from the same contests (`lot`) and
with the winners given to the wrong cities (`strange`).

- Condition: `won` eats more than `none` and more than `lot`.
- **The first run failed.** Every life was lived once. One body stood on the edge of hunger, and in
  two gatherings of twelve it died with the winners. In the only life without ideas it survived. So
  the comparison measured the luck of one life.
- The second run was announced as the last one before it started. The condition stayed. Every
  life was lived 24 times. The gatherings were new, and the visitors were made more like those of the
  page: each tried ten conditions on one year and brought the one that fed her most. Eight years
  judged, 2016–2023, and an idea had to feed her in 7 of them.
- It passed in all 12 gatherings. About 31 ideas won in each. The judges had promised 171 of food, and
  she got 175. Given to the wrong cities, the same ideas brought 205 [147; 263] less than in their own.
- **We had seen 2025 twice before the second run**, in the trial and in the first run. No idea, judge or
  visitor had. All twelve gatherings live in the same year and the same cities, so the intervals say
  nothing about other years or places.
- **The visitors are imagined.** What people will bring is not known.

## Universes

An idea that won is a beginning. After each look she takes one of the winners' families in turn, changes
one of its thoughts in 60 ways, and the best change that stands the same trial joins the family. `grew`
is the year 2025 with the winners and what came of them in 120 looks. `fresh` had as many trials, but
each began from nothing.

- Condition: `grew` eats more than `won`. It held in both runs. All in all `grew` ate 606 [507; 704]
  more than `none` in the second run, or 8.2%.
- That a right idea opens others better than chance would be proven only if `grew` beat `fresh`. It did
  not in either run. She grows because she goes on searching.
- She pays no food for these trials, and they read whole years of records, not what she remembers
  herself. It is help from outside.

## What runs on the page

[`contest/live/guests.rs`](contest/live/guests.rs) judges the letters after every look. It differs from
the program of the second run in three places. It compares numbers in whole tenths and strictly, as the
page shows them, where the scored one compared the unrounded values, and it writes one more field for
the page. Since 26 December 2026 a city that has had no wind for twelve hours sits a look out, because
one of her senses needs a wind direction. Before, she waited for that city and one calm place held all
twenty. A look that fewer than half of the cities can feel does not count. The forecasts already
written did not change. The scored run was not repeated with it. On the page nine years judge, 2016–2024. The last year, 2025, is
the one that visitors try their ideas on.

She began there with the experience of the first lineage of the exam Paid,
[`hers0.tsv`](../weather/paid-thinking/lineages/hers0.tsv), and the contests and the trial above use it too. The airport
reports that she reads every six hours are not kept in public, so the life on the page cannot be
repeated from these files. Its forecasts are committed before the weather answers, in
[polaris-live](https://github.com/DmitrL-dev/polaris-live). A look is sometimes written an hour or more late, for
instance when an airport report was missing. Part of the six hours of the first question has then passed already. The time of
writing stands beside every look.

## Files

The programs in `wishes/`, `trial/`, `contest/first/` and `contest/second/` are the ones that ran, and so
are the scripts that count. `rerun.sh` was made for this folder. `senses.rs` and `weather.rs` are taken
from [`paid-thinking`](../weather/paid-thinking), where the same files lie. Most of each program is
`paid.rs` from there. Some comments speak of commands and notes that are not published.

The protocols are the Russian originals with the results added below. We wrote each criterion down
before its run. Everything is published at once, so you cannot check that from here.

| Here | In the protocols |
|---|---|
| `wishes/` | `data/nature/wishes.rs`, `wishes_run`, `wishes_score.py` |
| `contest/first/`, `contest/second/` | `data/nature/guests_run`, `guests_run2` |
| `contest/live/guests.rs` | `data/nature/guests.rs`, now `guests_calm.rs` |
| `trial/` | `ideas.rs` |

The columns of `wishes/exam_*.txt` are: lineage, world, gift she chose or was given, life, gift taken,
price of thinking, price of memory, stake, bodies, size of the gift, food expected at birth, share of
the year lived, score of the forecasts, bodies at the end, food eaten, food paid.

Data: Global Historical Climatology Network hourly of NOAA,
[doi:10.25921/jp3d-3v19](https://doi.org/10.25921/jp3d-3v19), see
[the exams](../weather/README.md#data).
