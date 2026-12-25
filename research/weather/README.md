# Ten exams on real weather

Zvezdochka, the agent of this project, has an organ that learns how its world
works. It had passed every exam that we set in worlds we had made up. Those exams are not
published. In December 2026 it sat its first ten exams on real weather. A small trial had
warned us, and the first exam confirmed it: the old organ did worse than an answer that
never changes.

This folder holds all ten: the programs, the pass criteria, every row of the results
and a script that repeats an exam and compares it with our table.

The organ keeps what it has seen and makes up short ideas, such as "rain is more likely
if visibility has dropped over the last three hours". An idea gets a weight and stays
only if it keeps explaining something at different times. It has no neural network and
no language model.

*Mind*, *body*, *life*, *child* and *food* are working names for parts of a program. A
body is one airport whose instruments the program reads. A look is one reading of them,
with the questions asked at that moment. A child starts with the ideas of its parents.

## What came out

Seven exams passed in full, two in part, one failed. The score is the share of a constant
answer's squared error that a forecast removes: one is always right, zero is no better
than the constant. Brackets hold 95% intervals. [More on the numbers](#how-to-read-the-numbers).

| | Exam | Question | Answer | Verdict |
|---|---|---|---|---|
| 1 | [First](#1-first) | Can the organ understand real weather? | The old organ scored −0.985 and lost to a constant answer in all 12 cities. The repaired one scored 0.197. Knowing the usual weather of the month and hour gives 0.123 | In part, 3 conditions of 4 |
| 2 | [Places](#2-places) | Is one memory for all cities better than one for each? | No better in eight cities: −0.001 [−0.032; +0.030]. In the 15 cities of exam 3 it was | Failed |
| 3 | [Home](#3-home) | Does a memory of home help a shared mind? What does a child know in a new city? | Home helps: 0.181 against 0.164 for a shared mind without it. Separate minds scored 0.134. A newborn scored 0.145, but its own first two years added nothing | In part |
| 4 | [Senses](#4-senses) | Can it build senses of its own from raw readings? | 0.252 with its own, 0.212 with the 16 signs we had made. Learned in the same way as its own, our signs score 0.218, and with a look every two days the two are level | Passed |
| 5 | [Kin](#5-kin) | Are children born with those senses? | Newborns scored 0.210 in cities where no ancestor had lived, about as much as a child born empty after two years, 0.201 | Passed |
| 6 | [Feeds](#6-feeds) | Can forecasts of rain feed it? | 47% of the children lived for a year. Of those that knew only the usual weather, none did. A table of eight frequencies, tried later, kept 36% alive | Passed |
| 7 | [Together](#7-together) | Does one mind with twelve bodies learn before it starves? | 28% of the bodies lived for a year, against 4% with twelve separate minds | Passed |
| 8 | [West](#8-west) | Does it help to feel the instruments of all bodies at once? | Yes: 0.226 became 0.266. Looking half a day ahead or more, a city gave on average 84% of the weight it put on others to cities further west | Passed |
| 9 | [Paid](#9-paid) | If thinking costs food, can it decide how much to think? | A year of its life was worth 0.757, the share of the year it lived plus the score. The best of our 480 fixed schedules gave 0.687, the best four, one for each quarter of the price range, 0.756 | Passed |
| 10 | [Line](#10-line) | Does a family keep what it understood? | Fourth life, with a memory of 250 looks: 0.106 under the new rule, 0.001 under the old one. With 500 looks: 0.145 and 0.069. The usual weather of the month and hour would have given 0.115 and 0.118 over the same lives | Passed |

For scale, the automated forecast of the US National Weather Service is far better. On
rain in the next six hours, the one question we compared, it scored 0.454 and the agent
0.310, on the same 12 airports and moments. The forecast was six hours old by then, while
the agent saw the instruments of that moment. The mean of the two scored 0.441, no better
than the service alone. This was a comparison, not an exam. Run it with
`./rerun.sh service`, where the agent is called `she`.

Ordinary regression is still more accurate. On the same readings it scored 0.268 against
0.252 in exam 4 and 0.253 against 0.226 in exam 8. We have not tried stronger standard
methods.

## Repeat an exam

You need `rustc` 1.82 or newer with a C linker (we used 1.97 and 1.98), `bash`, `awk`, `gzip`,
`tar` and `curl`. There are no other dependencies.

```bash
cd research/weather
```

```bash
./data/fetch.sh packed
```

```bash
./rerun.sh first
```

The first script downloads 57 MB of hourly tables. The second one builds the program,
runs it with the arguments of the scored run, says whether every row is the same as ours
and prints the summary that the protocol quotes. `./rerun.sh` alone lists the exams and six
checks that we made after them.

We repeated every exam in this way on Linux x86-64, `paid` with the first of its twelve
lineages. All rows came out the same. Exams 1 to 7 had been scored on macOS ARM64 and 8 to
10 on Linux, so the first seven agree across the two systems. On six cores most runs took
between six seconds and three minutes, `west` nine and one lineage of `paid` four.

All runs were made by us. If yours differs, please open a
[reproduction report](https://github.com/DmitrL-dev/polaris/issues/new/choose). A
mismatch is as valuable as a match.

You can also make the tables yourself from the files of NOAA with
`./data/fetch.sh noaa first home third fourth fifth`. That is about 13 MB for every
station and year, 8.5 GB in all. The forecasts that `service` reads come with
`./data/fetch.sh mos`. `./data/fetch.sh check` compares the tables with the sums in
[SOURCES.tsv](data/SOURCES.tsv).

## How to read the numbers

In exams 1 to 5 and 8 the agent answers eight questions about each moment: rain within
6 hours, rain in 12 to 24 hours, warmer in 24 hours, higher pressure in 12 hours, south
wind in 12 hours, covered sky in 12 hours, windier in 6 hours, warmer in 3 hours. Rain is
any precipitation, snow too. A south wind is any wind from the southern half of the compass,
and a covered sky has clouds over at least six eighths of it. A ninth question is a coin toss,
and the right thing is to have no opinion on it.

**The score** is the share of the squared error of a constant answer that the forecast
removes. The constant is how often the thing happened in that city before the test, counted
from every look, one in three hours, and in exams 4 and 8 from the looks that the agent
learned from. One means always right, zero means no better than the constant, below zero is
worse. We give the mean over the eight questions and all cities. Scores of different exams
cannot be compared, because the airports, the years of learning, the number of looks and
this constant differ.

The constant knows neither the hour nor the month, so the daily and yearly round counts as
knowledge here. The usual weather of the month and hour, counted from every look of the past,
scores 0.123 in exam 1 by itself, and 0.124, 0.132, 0.111 and 0.120 in the cities of exams 3,
4 to 7, 8, and 9 and 10. The agent had fewer looks. Counted from no more than it had, the usual
weather scores only 0.087 in exam 1 with a look every 12 hours and 0.034 with one every two
days. In exams 1 to 3 the repaired organ is certainly ahead of that calendar. Its lead over the
full one is not certain in exam 1 with a look every two days, for any mind of exam 2, and for
the separate minds and the newborn of exam 3. With a look every six days those separate minds
are certainly behind it, 0.079 against 0.124. We counted this afterwards: `./rerun.sh rulers`.
In exams 9 and 10 the calendar is a close rival, see there.

**The brackets** hold a 95% interval for a paired difference. In exams 1 to 8 it comes
from 10,000 resamples: of the cities, but in exam 7 of the quarters of a year. In 9 and 10 it
is Student's interval over lineages and over families. In 7, 9 and 10 all of them share the
same cities, so these intervals say nothing about other places.

**Passed** means that every condition of the protocol held, *in part* that the main ones
held and another did not, *failed* that the main one did not. The protocol of exam 1 had
set its third condition apart and calls the exam accepted. We count it as in part. Unless
noted below, a condition says that the lower end of the interval is above zero. Exams 1 to 5
and 8 also demanded that the score on the coin, averaged over the cities, stays within
0.01 of zero. The closest was the child of exam 5 with a look every two days: −0.009, and
−0.037 in its worst city.

Every exam used cities or years that had not been opened when its criterion was written.
Exams that share airports had all their criteria written before the first of them ran. In
exams 1 to 5 and 8 learning also got a few answers from the first day of the test, see
[One day too many](#one-day-too-many).

## The exams

The names in `code` are the ones you will meet in the tables. The protocols are in Russian.
Their conditions are given here in English.

### 1. First

`./rerun.sh first` · [protocol](protocols/NATURE_PROTOCOL_RU.md) · 12 airports from
Alaska to Hawaii, learning in 2016–2021, test in 2022–2025

It sees 16 signs that we made, such as "the pressure has fallen in the last three hours".
Table `a` has a look every 12 hours, table `b` one every two days.

- `as_is` is the old organ, `grown` the repaired one. The old organ kept 48 observations
  and took each answer at face value. In a trial on the years 2016 to 2021 it had scored
  −0.627 in five cities, so we made the repaired one before the exam. That one remembers all
  observations and believes an idea only if it has held at different times.
- `usual` knows the usual weather of the month and hour, `one_sign` the best single sign.
  `ghost` is `grown` taught with the answers of the next year, which can teach it nothing
  but the calendar. `pairs_same_looks` is ordinary regression on the signs and their pairs,
  `pairs` the same taught with every look of the past. `usual` and `one_sign` had every look
  too, four times as many as `grown` in `a` and 16 times as many in `b`.
- Conditions: `grown` beats `one_sign`, `usual` and `ghost` in `a`; `grown` beats `as_is`
  in both; `grown` beats `pairs_same_looks` in `b`; the coin, as above.
- **The third condition did not hold**: +0.006 [−0.016; +0.024]. This regression was measured
  from a constant of its own few looks, which flattered it in `b`. From the constant of the
  others the lead of `grown` is +0.016 [−0.005; +0.033], still not certain. And we had not tuned
  the regression. With its shrinking chosen on the last fifth of the past, as in exam 8, it
  beats `grown` by 0.020 [0.010; 0.034]. `./rerun.sh rulers` counts both, with the repaired
  reading described below. In `a` the regression was a little better anyway, 0.212 against
  0.197, and with every look 0.236.
- In `b` the lead of `grown` over the single sign, +0.008 [−0.009; +0.024], and over the usual
  weather, +0.020 [−0.002; +0.042], is not certain. These were not conditions.
- On one question, warmer in 3 hours, the usual weather of the month and hour beats `grown` in
  all 12 cities, 0.552 against 0.390 in `a`. With no more looks than `grown` had it is still
  ahead, 0.451 against 0.393 with the repaired reading.

After the exam we found that from 27 August 2025 the archive leaves the rain of a dry hour
empty, where it used to write zero. Most of the last four months had dropped out of the
test. We repaired the reading and counted again: `./rerun.sh first-fixed`. Differences
moved by at most 0.008 and no conclusion changed.

### 2. Places

`./rerun.sh places` · [protocol](protocols/NATURE_PLACES_PROTOCOL_RU.md) · eight of the 12
airports, and four that the shared mind never saw

- `apart` has a mind for each city, `mind` is one for all, `placed` also feels which city
  it is in, `jumbled` was told a random city at every look while it learned.
- Conditions: `mind` beats `apart`; `placed` beats `mind` and `jumbled`.
- **The first condition did not hold.** Feeling the place helped a little: +0.020
  [+0.003; +0.038] over `mind`. Its lead over separate minds, +0.019 [−0.001; +0.039], is not
  certain.
- Exam 3 made the same two comparisons in 15 other cities. They were not conditions there,
  and they came out the other way: `mind` beat `apart` by 0.030 [0.011; 0.051], and `placed`
  added nothing to `mind`, +0.004 [−0.004; +0.013].
- The fault in reading the rain touched this exam too. Counted again with the repair,
  `./rerun.sh places-fixed`, the differences are −0.000, +0.020 and +0.025, and the same
  condition fails.

### 3. Home

`./rerun.sh home` and `./rerun.sh newborn` · [protocol](protocols/NATURE_HEIRS_PROTOCOL_RU.md)
· 15 new airports

- `home` is a shared mind where each city also remembers what is different at home.
  `stranger` got the memory of another home. Table `a` has a look every two days, `b` one
  every six. Conditions: `home` beats `apart`, `mind` and `stranger` in `a`, and `apart` in
  `b`. All held. `home` thinks about a look twice, in the shared mind and at home. Allowed as
  much thinking, in a repeat that is not in this folder, `mind` gained 0.002 and `home` still
  led by 0.015 [0.007; 0.025].
- `heir` is born in 2020 with what ancestors learned in 12 other cities, `blank` is born
  empty, and the ancestors of `false` were taught with the answers of the next year.
  Conditions: `heir` beats both at birth and after 365 looks, and knows more after 365 looks
  than at birth. **The last one did not hold.** In the six cities that had 365 looks it knew
  less than at birth: −0.012 [−0.019; −0.006]. At the end of its second year, in all 15, the
  difference was +0.001 [−0.009; +0.015].
- Two faults of ours. The first program stopped at the first answer because it looked for a
  name in the wrong list. The second one found 365 looks in only six cities, so we added a
  row for the end of childhood after the first run. It is marked 999. The older rows came
  out the same.
- The score of `heir` on the coin was within 0.01 of zero at birth, after 365 looks and at the
  end. After 180 looks, where nothing was compared, it was −0.0101.

### 4. Senses

`./rerun.sh senses` · [protocol](protocols/NATURE_SENSES_PROTOCOL_RU.md) · 12 new airports

It gets nine quantities now and up to 48 hours ago, the hour and the day of the year: 56
numbers. It decides itself what counts as high and what to compare with what.

- `own` uses its own senses, `random` as many random senses without a check, `given` is the
  repaired organ of exam 1 with our 16 signs. `ghost` learned from the next year. It had a third
  of the thinking time. A repeat with all of it, not in this folder, changed its score by 0.003.
  `line` is ordinary regression on the 56 numbers and their squares, `pairs` on our signs.
- Conditions: `own` beats `given`, `random` and `ghost`, with a look every 12 hours (`a`) and
  every two days (`b`).
- **`given` differed from `own` in more than its senses.** It thinks a little after every look,
  while `own` goes over its whole past 200 times. We saw that only after the exam. Learned in the
  way of `own`, our signs score 0.218 in `a` and 0.184 in `b`: `./rerun.sh signs`. So its own
  senses are worth +0.034 [0.025; 0.041] in `a` and nothing in `b`, +0.001 [−0.012; +0.013].
- With frequent looks the raw numbers say more than our signs. Regression gained about as much
  from them, from 0.221 to 0.268, and it is still better than the organ: by 0.016 [0.010; 0.023]
  in `a` and by 0.029 [0.012; 0.046] in `b`. It uses 113 weights for a question, the organ 10
  to 19 ideas on average in `a` and 4 to 8 in `b`.

### 5. Kin

`./rerun.sh kin` · [protocol](protocols/NATURE_KIN_PROTOCOL_RU.md) · ancestors in 27 cities
in 2016–2019, children in the 12 airports of exam 4

- `birth` is the newborn, `adult` the same child after two years, `blank` a child born empty,
  also after two years. `false` and `false_adult` had ancestors taught with the next year.
  `given_birth` inherits regression on our signs. Table `kin_4` has a look every 12 hours,
  `kin_16` one every two days.
- Conditions: `birth` beats `false`; `adult` beats `blank` in both tables; `adult` beats
  `birth` with a look every 12 hours.
- The newborn's lead over the child born empty is not certain: +0.009 [−0.027; +0.043] with a
  look every 12 hours. With a look every two days the empty child knew only 0.068.

### 6. Feeds

`./rerun.sh feeds` · [protocol](protocols/NATURE_FEEDS_PROTOCOL_RU.md) · 36 births in each of
the 12 airports, at most one year of life

Every six hours the agent goes out or stays in. Six dry hours bring food, rain costs food,
and the price is set so that going out always, or at random, brings nothing on average.

- `heir` inherits and learns, `heir_still` only inherits, `usual` knows how often it rains in
  this month and hour, `always` goes out, `knows_all` knows the future.
- Conditions, both for living to the end of the year and for the share of it lived: `heir`
  beats `false`, `blank` and `usual`.
- Learning during life did not help. Survival is very uneven: nearly all children lived for a
  year in Caribou and Cleveland, none in Hilo and Reno.
- An empty child thinks for the first time after 30 days, and 330 of the 432 were dead by
  then. So `blank` says little about learning. The real rivals are `false` and `usual`.
- The bar was low. A table of eight frequencies, how often rain follows with and without a
  covered sky, recent rain and poor visibility, keeps 36% of the children alive. `heir` keeps
  47%, but over the cities that lead is not certain: +0.109 [−0.116; +0.331]. We tried the
  table after the exam: `./rerun.sh simple`.

### 7. Together

`./rerun.sh together` · [protocol](protocols/NATURE_TOGETHER_PROTOCOL_RU.md) · the same food,
no ancestors, 36 birthdays

- `one1` to `one12` are one mind with so many bodies, `apart12` twelve bodies with a mind
  each. `muddled12` is told about the rain in another city.
- Conditions, for both measures: `one12` beats `apart12`, `muddled12` and `one1`. The unit is
  a quarter of a year.
- Separate minds are held back by more than a small memory. A mind needs 96 looks before it
  thinks for the first time. For one body that is day 25, and 30 of the 36 single bodies were
  dead by then.

### 8. West

`./rerun.sh west` · [protocol](protocols/NATURE_FAR_PROTOCOL_RU.md) · 24 new airports, bodies in
all 63 opened so far, learning in 2020–2021

- `alone` has the instruments of its own city, `all` those of the other bodies too. In `false`
  the news of the others is four weeks old. `ruler_alone` and `ruler_all` are ordinary
  regression.
- Conditions: `all` beats `alone` and `false`; bodies further west get more weight than their
  number would give them, in the five questions about 12 hours and more.
- Nobody told it where the cities are. In these five questions a city kept on average 60% of
  the weight it put on instruments for its own. Of the rest, on average 84% went to cities
  further west, which are 52% of the other 55. Alaska and Hawaii are left out.
- Regression is better: 0.253 against 0.226 with the instruments of one city, in all 24
  cities, and 0.277 against 0.266 with those of all bodies. There it got only the present
  readings of the others, while the organ could look back 48 hours.

### 9. Paid

`./rerun.sh paid` · [protocol](protocols/NATURE_PAID_PROTOCOL_RU.md) · 24 new airports, 12
lineages, 240 worlds for each, three generations in a world

Food comes from the eight questions. On each one it knows something about, the agent says to
which side the weather will depart from what is usual in that city. It eats if it was right
and loses food if it was not. Every idea it tries and every memory it carries costs food, at
a price that differs from world to world. At birth it feels the prices and decides how much
to think, how much to remember and when to stop learning. Each lineage learned to decide
from its own 27,000 earlier lives in other cities. That lesson is the one thing nobody pays
for.

The worth of a year is the share of it lived plus the score of its forecasts over that year,
0.668 and 0.089 for `hers`. Here the constant is the mean answer over all hours and months of
2020 and 2021. Where thinking cost nothing, a year was worth 1.069, and without any thinking
0.047.

The usual weather of the month and hour, taken from those two years in the same cities, would
have scored 0.085 over the same lives: `./rerun.sh calendar`. So at these prices the agent
understood little more than the calendar, which it had not been given. In the first life, and
in the dearer half of the prices, it understood less. On 72 other airports, in a later run that
is not in this folder, it understood less overall too, 0.084 against 0.090.

- `hers` decides for itself. `blind` learned from as many lives, but feels nothing at birth:
  not the prices, the size of a meal, the number of its bodies or what it was born with.
  `ours` is the best of our 480 fixed schedules, each of which says in advance how much to think,
  how much to remember and when to stop learning, `four` the best one for each quarter of the
  price. `share` thinks and forgets as often as `hers`, but at random moments and about random
  questions. `old` thinks every five days, as in exam 7, and forgets nothing, `never` does not
  think, and for `free` thinking costs nothing.
- Conditions: `hers` beats `ours`, `blind`, `old` and `share`. All held in all 12 lineages.
- It only drew level with `four`: 0.757 against 0.756, +0.001 [−0.004; +0.006]. `four` did
  better where thinking was cheapest, 0.993 against 0.975, where it was dearest, 0.513 against
  0.484, and in the first life, when the agent is born empty, 0.555 against 0.527.
- Two of the 24 airports have gaps in their records, Cheyenne in the rain and Shreveport
  mostly in the pressure, so a body there gets few questions and little food. Cheyenne allows
  a look at 19 to 50% of the steps of a year, Shreveport at 65, 56 and 20% in 2023 to 2025. We
  noticed it after the runs. All arms lived in the same cities, and in the 200 worlds of 2,880
  without these two `hers` still beats `ours`, +0.074 [+0.048; +0.099]. Against `four` they are
  too few to tell, 0.000 [−0.028; +0.028].
  `./rerun.sh gaps` counts this.
- `LINEAGES=1 ./rerun.sh paid` repeats the exam of the first lineage of twelve. One lineage
  gives no interval, so its brackets only repeat the difference. The script starts from what
  the lineages had learned, [lineages](paid-thinking/lineages), and from the outcome of our
  search for schedules, [schedules](paid-thinking/schedules). It repeats neither. `paid.rs` can,
  with its commands `raise` and `plans`.

### 10. Line

`./rerun.sh line` · [protocol](protocols/NATURE_LINE_PROTOCOL_RU.md) · the airports of exam 9,
96 families, four lives each

A child is born with what its parent understood. With a small memory, each generation added
its small errors, and after several lives nothing was left. Under the new rule an old family
changes its mind more carefully.

- `care` is the new rule, `whole` the old one. The number is the score of the forecasts over a
  year of life, as in exam 9, and here thinking is free. The block `1,1,250,-,250` of the output
  has a memory of 250 looks, `1,1,500,-,500` of 500.
- Conditions: `care` beats `whole` in the fourth life; from the second life to the fourth,
  `care` loses less than 0.015. It gained 0.012 and 0.009. From the third life to the fourth
  it lost a little: 0.112 became 0.106, and 0.152 became 0.145.
- With a memory of 250 looks even the fourth life understood less than the usual weather of
  the month and hour, 0.106 against 0.115 over the same lives. With 500 looks it understood
  more, 0.145 against 0.118: `./rerun.sh calendar`.
- The third block, `1,3,800,90,12`, learns for 22 days and then keeps 12 looks. It had no
  condition, and the rule changes little there: 0.092 against 0.081.

## One day too many

We divided the looks by the day of the question, and an answer comes 3 to 24 hours later. So
learning also got what the weather of 1 January 2022 answered to the questions of 31 December
2021, although the test begins on that 1 January. In `west` it is 380 answers of 550,283, in
table `a` of `senses` 91 of 406,304. A review of this folder found it before publication.

`./rerun.sh EXAM strict` repeats an exam without these answers and compares every row with the
tables in [strict](strict). We did it for all exams that are touched. **Every condition came out
as before**, including the three that had not held.

| Exam | Number | Scored | Strict |
|---|---|---|---|
| First | the repaired organ; the old one | 0.197; −0.985 | 0.197; −1.004 |
| Places | one memory against separate ones | −0.001 | −0.001 |
| Home | with a memory of home; without it | 0.181; 0.164 | 0.181; 0.164 |
| Newborn | at birth; at the end of childhood | 0.145; 0.146 | 0.145; 0.146 |
| Senses | its own; our signs | 0.252; 0.212 | 0.250; 0.212 |
| Kin | newborn; born empty, after two years | 0.210; 0.201 | 0.210; 0.198 |
| Feeds | children that lived for a year | 47% | 47% |
| Together | one mind; twelve minds | 28%; 4% | 27%; 4% |
| West | alone; with all instruments; weight to the west | 0.226; 0.266; 84% | 0.226; 0.267; 85% |
| Line | fourth life with 250 looks, new rule; old rule | 0.106; 0.001 | 0.106; −0.001 |
| Rain, not an exam | the agent; the Weather Service | 0.310; 0.454 | 0.310; 0.454 |

`paid` is not touched: no life in it begins before 30 January 2022. The table of eight
frequencies keeps 36% of the children alive in the strict variant too.

## What to keep in mind

- It is one country. Neighbouring cities share their weather, so intervals over cities
  are somewhat too narrow. With 8 to 15 cities Student's interval would be another 13 to 30%
  wider. One more condition would then fail, `placed` over `mind` in exam 2: +0.020
  [−0.003; +0.042].
- Ten exams are not ten independent confirmations. They use five groups of airports: 1 and 2
  share one, 4 to 7 another, 9 and 10 the last.
- Only the weather is real. The questions, the food and the prices are ours.
- The organ is not connected to the recorded agent or its body. These are tests of the organ.
- We wrote each criterion down before the run. Everything is published at once, so
  you cannot check that from here.

## Files

The programs, and the summaries of exams 4 to 10, are the ones that ran. We changed two
paths, in `first-exam/exam.rs` and `west/sum_whom.sh`. Made later, for this folder:
`rerun.sh`, `data/fetch.sh`, the summaries of exams 1 to 3, `pairs.rs` with the same
calculation as in the program that ran, the programs of the checks (`rulers.rs`, `simple.rs`,
`signs.rs`, `calendar.rs`, `gaps.rs`, `looks.rs`) and the tables in `strict/`. Where a
comment says `rustc -O`, add `--edition 2021`, as `rerun.sh` does. A comment in `weather.rs`
says that the airports of exam 8 were opened for a trial of care. That trial was never scored,
and exam 8 opened them first.

The protocols are the Russian originals, with the results and what we found afterwards added
below. All but that of exam 8 print the SHA-256 of their text above the results. You can
check it:

```bash
sed '/^## Итог зачёта/,$d' protocols/NATURE_KIN_PROTOCOL_RU.md | sed '$d' | shasum -a 256
```

From `NATURE_PROTOCOL_RU.md` and `NATURE_LINE_PROTOCOL_RU.md` we cut a quotation of a private
conversation. The sums that these two print are those of the uncut texts.

Protocols and comments also mention other trials and notes, earlier and later, that are not
published. `paid.rs` has a command `now` for a run on fresh airport reports. It is a
demonstration and not one of these exams.

| Here | In the protocols |
|---|---|
| `first-exam/`, `first-exam/fixed/` | `data/nature/score1`, `score1fix` |
| `home/` | `data/nature/score2/repaired`, `score2` |
| `own-senses/` | `data/nature/score3` |
| `west/`, with `far.rs` | `data/nature/score4`, `far_score1.rs` |
| `paid-thinking/`, with `paid.rs`, `lineages/`, `schedules/` | `data/nature/score5`, `paid_score1.rs`, `paid_sages/`, `paid_ours/` |
| `data/stations.tsv` | `doc/*_stations.csv` |

## Data

The hourly observations are from the Global Historical Climatology Network hourly (GHCNh)
of NOAA's National Centers for Environmental Information,
[doi:10.25921/jp3d-3v19](https://doi.org/10.25921/jp3d-3v19). We took 87 U.S. airports and
kept eight readings of the routine hourly reports.
[SOURCES.tsv](data/SOURCES.tsv) gives the address and SHA-256 of every file we used.

The forecasts of the National Weather Service (GFS MOS) are from the archive of the
[Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/mos/) of Iowa State University.
