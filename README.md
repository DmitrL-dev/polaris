<h1 align="center">
  <picture>
    <source media="(max-width: 640px)" srcset="assets/hero-en-narrow.svg">
    <img src="assets/hero-en.svg" width="100%" alt="Polaris. One agent, one recorded life. 3,092 actions recomputed from a 2,505-byte birth graph, a fixed world and an external schedule.">
  </picture>
</h1>

<p align="center">
  <b>English</b> · <a href="README.ru.md">Русский</a> &nbsp;|&nbsp;
  <a href="#check-it-yourself">Check it</a> ·
  <a href="docs/ARCHITECTURE.md">Architecture</a> ·
  <a href="docs/REPRODUCIBILITY.md">Evidence</a> ·
  <a href="docs/FAQ.md">FAQ</a>
</p>

**How much of an agent's life follows from its beginning, and what was each decision resting on?**

Polaris is an experimental Rust system that keeps one agent's trajectory as something you can compute again. You can start from its birth state and check every step. You can also stop at one decision, change one memory, and see whether the agent still does the same thing.

- **3,092 consecutive actions** come out identical when recomputed from the birth graph. The model receives no past action or reward as input.
- **61,840 comparisons** with the archived trajectory, zero mismatches.
- **One erased memory** at tick 654 sends the agent down a different road.

The calculation also needs a world specification, an external schedule and some fixed metadata. All of it is in this repository, and [the conditions](#what-is-reproduced-and-under-which-conditions) matter as much as the numbers.

## Erase one memory

At tick 654 the agent stands at node 2 and walks to node 9. Its memory records the last harvest at node 9 at tick 326. It inspected the source at tick 327 and left at tick 328.

What if that record were gone?

<p>
<picture>
  <source media="(max-width: 640px)" srcset="assets/node9-en-narrow.svg">
  <img src="assets/node9-en.svg" width="100%" alt="Three runs of tick 654 from the same saved state. Memory slot left alone: 2 to 9. Slot taken out and put back: 2 to 9. Slot removed: 2 to 14. Energy after the move is 185.5 ATP in all three.">
</picture>
</p>

| Memory slot `srcs[9]` | Move | Energy after the move |
|---|---|---:|
| Left alone | 2 → 9 | 185.5 ATP |
| Taken out, same record put back | 2 → 9 | 185.5 ATP |
| Removed | 2 → **14** | 185.5 ATP |

The middle run is the control for the act of editing. In the third run, putting the record back restores the agent's serialized state byte for byte, so nothing else was touched. The outside world made the same transition in the compared runs.

**What this shows.** In this saved state, that record was necessary for that choice.

**What it does not show.** The result covers one decision. A simple rule that reads a table would react the same way, and the [selection code](docs/ARCHITECTURE.md#why-node-14) is indeed an explicit scoring rule.

**What we learned later.** We continued the altered branch for 200 ticks. It ended with 2 fewer harvests and 2.5 less energy. The destination 14 is a product of the way we removed the record: the agent believed that a source was missing and went to look for it. [Memory map](research/MEMORY_MAP_RESULT.md)

[Protocol and controls](docs/REPRODUCIBILITY.md#one-record-one-decision) · [Raw excerpt](node9/decision.json) · [Test hook](node9/intervention/node9_graph_test.inc.rs)

## Recompute a life from birth

The birth graph is 2,505 bytes. It holds the world, the starting energy and what the agent inherited from its parent. From there the program computes each decision and its consequences, 3,092 times in a row.

<p>
<picture>
  <source media="(max-width: 640px)" srcset="assets/trajectory-en-narrow.svg">
  <img src="assets/trajectory-en.svg" width="100%" alt="The full trajectory: node occupied at each of 3,092 ticks, periods when each of two foods was poisonous, ten poisoned harvests out of 660, and energy between 22.5 and 200 ATP.">
</picture>
</p>

This figure is drawn from the output of the public launcher. The agent lives on a map of 32 nodes with two kinds of food. One kind is poisonous, and from time to time the poison silently moves to the other. The hatched bands mark which food is poisonous. The agent never sees them. It finds out by eating or by a noisy inspection, then changes its route.

Across 13 swaps it ate poison 10 times in 660 harvests, never twice between two swaps. This describes one trajectory. There is no comparison group here, so it says nothing about how good the policy is. The [later studies](#beyond-the-recording) do have one.

[Inputs, schedule and controls](FORECAST.md)

## Beyond the recording

One recorded life cannot say how other lives would go. Five later studies asked, and some answers are unflattering. [Watch the recorded life and 256 others in 3D](https://dmitrl-dev.github.io/polaris/first/).

- **The recording stops shortly before a death.** In its last 64 ticks the agent harvested nothing. One layer kept replacing the search for food with waiting. We continued the run. The agent used up its energy, ate poisoned food with 2 units left and died at tick 3,208, which is 116 ticks after the recording ends. [Details](research/INQUIRY_FIX_RESULT.md)
- **This life was a rare one.** Of 256 agents born into new worlds with the same settings, 39 were alive at tick 1,200. [Details](research/HUNGRY_WORLD_RESULT.md)
- **Memory keeps agents alive.** Without the map, or without memory of poison, none of the 256 survived. Without harvest dates, 3 did.
- **Planning for survival helps.** A new version of the choice kept 187 of 1,024 agents alive, against 136 before. [Details](research/SURVIVE_RESULT.md)
- **Checking for poison more often does not.** We tried 21 variants and adopted none. [Details](research/POISON_RESULT.md)

These runs use the graph alone, without the body. The policy is written by hand and expects its memory, so another design might depend on it less. The decision code on this branch is unchanged. The code of the studies is [kept separately](research/README.md#where-the-code-is).

## How Polaris works

<p>
<picture>
  <source media="(max-width: 640px)" srcset="assets/architecture-en-narrow.svg">
  <img src="assets/architecture-en.svg" width="100%" alt="Schematic of one tick. The world gives a local view to the agent graph, which holds memory, belief and choice. A proposal goes to the executor, and the outcome returns to the world. Energy passes to the body, which also receives physical time. The drive ranking is not passed to the choice.">
</picture>
</p>

Each tick follows the same order.

1. **The world moves.** Every tick costs 1 ATP. The poison may swap.
2. **The agent looks.** It sees its node, the neighbouring roads and any food here. The true map and the poison stay hidden.
3. **It updates memory and belief.** Memory keeps roads, food sources and harvest times. Belief is a probability that each food is poisonous.
4. **It chooses.** Known food and unexplored places compete on expected return per tick.
5. **The executor acts.** Outcomes and costs become part of the next state. Every fourth use of the executor leads to a repair that costs 2 ATP.

State is saved as hash-bound checkpoints and events, so each step refers to the exact state before it. The [architecture guide](docs/ARCHITECTURE.md) maps these parts to source files.

## The body and physical time

Beside the compact graph runs a much larger native state that the project calls the *body*. At tick 654 it serializes to 60,612,392 bytes. It measures how long its own computation takes, and those measurements change an internal drive called `Substrate`.

This is where physical time enters, and where easy determinism ends.

- In a paired test, limiting the CPU to 40% of one core stretched six ticks from 96.47 to 268.55 seconds. `Substrate` changed on five of them. All six actions stayed the same.
- In a diagnostic model, making the first cycle **one nanosecond** longer changed the hash of the serialized body. The graph's decision stayed the same.

In this build the graph sets the body's energy, but the body's drive ranking is not passed to the graph that chooses the route. These experiments therefore show that physical conditions change the body. They do not show the body changing a decision.

[CPU experiment](timing/DECISIONS.md) · [Body audit](BODY_AUDIT.md) · [Check the timing formula with `rustc` alone](timing/README.md)

## Inside the body

<p><a href="https://dmitrl-dev.github.io/polaris/first/"><img src="assets/anatomy-en.jpg" width="100%" alt="Transparent star with 36 labelled organs around a neural field, joined by nerves: thought at the top, memory on the right, self and senses on the left, energy and drives below."></a></p>

Later we took the body apart to see which of its 232 parts do anything. The star and the positions are our drawing. The links are measured or built. [Open the 3D page](https://dmitrl-dev.github.io/polaris/first/) to turn the body, wake it and pick an organ.

- **It had slept through the whole recording.** It received only zeros, and its energy scale did not fit the world. Its own instruments still showed 100% accuracy, because an empty field makes no errors.
- **Awake, more of it is connected.** We found 28 links between parts asleep and 103 awake. Even then 54 parts are busy while no other part reacts to them.
- **It can hear its own life.** Its last action can be read from the state of the body in 96% of cases, where guessing gives 17%. It cannot foresee that life yet.
- **One organ learns from its mistakes.** It takes over the memory of poison in a test on 64 new worlds. Mean life rises from 41 ticks to 171. A plain note of the last meal still does better, with 249.

<p><a href="https://dmitrl-dev.github.io/polaris/first/"><img src="assets/asleep-awake-en.jpg" width="100%" alt="The same body twice. Asleep, the field is dark and 28 links are drawn. Awake, the field is lit and there are 103 links."></a></p>

The recorded actions never used the body, so they are unchanged. The body is not public, so these runs cannot be repeated outside the project. [Method, tables and limits](research/BODY_RESULT.md)

## On real weather

<p><a href="research/weather/README.md"><img src="assets/weather-west-en.jpg" width="100%" alt="Map of the United States with 22 cities as stars. Lines show which other cities each of them listens to when it looks half a day ahead or more. Most lines are blue and come from the west. 84% of the weight a city gives to the others goes further west, on average. With equal weights it would be 52%."></a></p>

Another organ learns how the world works. It had passed every exam in worlds that we had made up. Those exams are not published. In December 2026 it sat its first ten on real weather, from the hourly records of 87 U.S. airports.

- **As it was, it failed at once.** In all 12 cities of the first exam its forecasts were worse than an answer that never changes. The repaired version knows more than the calendar if it looks twice a day.
- **It builds its own senses.** From raw readings it scored 0.252, and from the signs we had made, learned in the same way, 0.218. One would mean always right, zero no better than a constant answer. With a look only every two days the two were level. Its children are born with these senses.
- **It listens to the west.** It could use the instruments of 63 cities, and nobody told it where they are. Looking half a day ahead or more, a city gives on average 84% of the weight it puts on others to cities further west.
- **It decides how much to think.** When every thought costs food, its own choice beat the best of 480 fixed schedules that we had tried.

Seven exams passed in full and two in part. One failed: in eight cities a memory shared by all was no better than a separate one in each. The automated forecast of the US National Weather Service is far better at rain in the next six hours, the one question we compared. Ordinary regression on the same readings is also still more accurate, and four of our schedules, one for each range of prices, did as well as the organ's own choice. Where thinking costs food, it understood about as much as the usual weather of the month and hour would tell. The organ is tested alone and is not connected to the recorded agent. You can repeat these exams with `rustc` and a 57 MB download. [All ten, with programs and results](research/weather/README.md)

**She now lives in the present, and people can teach her.** On [her page](https://dmitrl-dev.github.io/polaris/) this organ forecasts the weather of 20 cities every six hours and eats only when it is right. Anyone may bring an idea, such as "in Honolulu, when the pressure has dropped since yesterday, rain is more likely than she thinks". After every look the new ideas are judged on nine years of real weather, and the best one enters her mind. In our trial with imagined visitors such ideas brought her 2.4% more food in a year. An earlier run had failed, and we have not proven that a right idea is a better beginning for new ones than none. [What she wants, and whether ideas feed her](research/ideas/README.md)

## What is reproduced, and under which conditions

<p>
<picture>
  <source media="(max-width: 640px)" srcset="assets/reproducibility-en-narrow.svg">
  <img src="assets/reproducibility-en.svg" width="100%" alt="Decisions and energy: identical on x86-64 and ARM64 and equal to the archive on all 3,092 ticks, with a public launcher. Body with virtual clocks: identical on both architectures, equal to the archive on none. Body with historical observations: identical on both and equal to the archive on all ticks. Both body results need private inputs.">
</picture>
</p>

| Result | Needs | Can you run it? |
|---|---|---|
| 3,092 actions and energy values equal the archive | Birth graph, world specification, external schedule, fixed metadata | **Yes** |
| One record changes one decision at tick 654 | Eight fixture files with the graph saved at tick 653 | **Yes** |
| The body is the same on x86-64 and ARM64 with virtual clocks, but differs from history | All inputs of the first row, plus the initial body | No, private input |
| The historical body matches byte for byte on both architectures | The initial body, recorded clocks, process ID, map order and 2,068 recorded tie outcomes | No, private inputs |

The third and fourth rows mark the boundary. A deterministic body is possible once time is synthetic. The *historical* body needs a record of what the outside world did to it, because birth alone does not contain that information.

Dot, a second AI operator, ran both public experiments from a clean clone of `54b04e9` on the same VPS. Both output files matched. An independent run on separate hardware [is still open](REVIEW.md#scope-of-the-candidate).

## Check it yourself

Start with a clone.

```bash
git clone https://github.com/DmitrL-dev/polaris.git
cd polaris
```

**Two minutes, no build.** With `jq` installed, check the exported decision and the package manifest.

```bash
jq -e -f check-excerpt.jq node9/decision.json
shasum -a 256 -c SHA256SUMS
```

**The full experiments.** You need Linux x86-64, Git, Bash, GNU coreutils, a C toolchain, pkg-config and Rust with Cargo. The reference toolchain is Rust 1.98.1. Use a Git clone, since the build checks Git provenance and a source ZIP will not work.

```bash
bash run-node9.sh
```

```bash
bash run-forecast.sh
```

On the reference server these took about 5 and 21 minutes including the build, with dependencies already downloaded. The first build may need access to the Cargo registry. Each script checks its result against a published digest and stops with an error if it differs.

| Script | A successful run ends with |
|---|---|
| `run-node9.sh` | `Matched the complete recorded Node 9 report (cc46a1bf…).` |
| `run-forecast.sh` | `Matched 3092 forecast records (d82a6818…).` |

A matching digest shows that your run gives our result. It cannot prove where the private archive came from. If you get a different digest, [please report it](CONTRIBUTING.md#report-a-reproduction). See the [reproducibility guide](docs/REPRODUCIBILITY.md) for full digests and troubleshooting.

## Limits

- **One trajectory.** The two public experiments concern one agent, one world and one history. Rates for new worlds come only from the [later studies](research/README.md), which use one world generator and one set of prices.
- **A retrospective check.** The history was known when the forward model was written. The result demonstrates reproducibility, not prediction of an unseen future.
- **Outside inputs are real inputs.** The schedule and the world's random seed cannot be derived from birth.
- **Private evidence.** The archive, the body and its observations are not published. For those results you can read the method and the digests, but you cannot rerun them.
- **Working vocabulary.** *Birth*, *life*, *children*, *memory*, *senses*, *thoughts* and *body* name data structures and records. Polaris makes no claim of consciousness, subjective experience, general intelligence or artificial life.

## Open questions

- What happens when more of the body is allowed to influence the choice, and all the time?
- Would a policy designed to work without memory survive as well?
- Can an agent that plans over its own future beliefs avoid more poison?
- Do these results hold for other world generators and other prices?

[Research notes](docs/RESEARCH.md) explain what is known so far and what would count as an answer.

## Documentation

| Read | To learn |
|---|---|
| [Architecture](docs/ARCHITECTURE.md) | What happens in a tick and where it is in the code |
| [Reproducibility](docs/REPRODUCIBILITY.md) | Every claim with its conditions, evidence and public check |
| [Research notes](docs/RESEARCH.md) | The question, the method and what remains open |
| [Studies](research/README.md) | Studies beyond the recording, with protocols, data and failures |
| [Exams on real weather](research/weather/README.md) | Ten exams of an organ that learns how its world works, and a script that repeats them. The protocols are in Russian |
| [Wishes and ideas](research/ideas/README.md) | Which gift she takes, whether ideas of visitors feed her, the run that failed, and a script that repeats the trials. The protocols are in Russian |
| [FAQ](docs/FAQ.md) | Short answers to sceptical questions |
| [Forecast](FORECAST.md) · [Body audit](BODY_AUDIT.md) · [Release review](REVIEW.md) | The original technical reports |
| [Node 9 reports](node9/) · [Timing](timing/) | The two smaller experiments. Node 9 protocols are in Russian |
| [Changelog](CHANGELOG.md) · [Security](SECURITY.md) | Project history and reporting |

## Take part

The most useful contribution is an independent run on your own hardware, whether or not it matches. Criticism of the method is welcome too. Start with [CONTRIBUTING](CONTRIBUTING.md). To cite the project, use [CITATION.cff](CITATION.cff).

## License

Polaris is **source-available** under [MITNC-1.0](LICENSE) (`LicenseRef-MITNC-1.0`), © 2026 Polaris contributors. The license excludes Anthropic and the other parties defined in Section 2, and its conditions carry over to redistribution and derivative work. It is not an OSI-approved open source license. Third-party components [keep their own licenses](THIRD_PARTY.md).
