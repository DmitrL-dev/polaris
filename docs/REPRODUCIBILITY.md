# Reproducibility

Every claim made on the front page is listed here with its conditions, its evidence and what you can check yourself.

- [Claims](#claims)
- [Run the public experiments](#run-the-public-experiments)
- [One record, one decision](#one-record-one-decision)
- [A life from birth](#a-life-from-birth)
- [The body and the clock](#the-body-and-the-clock)
- [Who has run it](#who-has-run-it)
- [Test suite](#test-suite)
- [About the figures](#about-the-figures)
- [When something fails](#when-something-fails)

## Claims

**Public** means that this repository and the files of its releases contain everything needed. **Private** means that the inputs are withheld and only the method and digests are available.

| Claim | Conditions | Check | Evidence |
|---|---|---|---|
| 3,092 consecutive actions equal the archive | Birth graph, world specification, external schedule, metadata fixed at activation | Public calculation, private comparison | [FORECAST](../FORECAST.md#checks-against-the-archive) |
| 61,840 comparisons, no mismatches | 20 fields on each of 3,092 ticks | Private | [FORECAST](../FORECAST.md#checks-against-the-archive) |
| Removing `srcs[9]` changes Move(9) to Move(14) | Tick 654, graph saved at 653 | Public | [Report](../node9/CAUSAL_RESULT_RU.md), [excerpt](../node9/decision.json) |
| Historical body matches on 3,092 ticks on two architectures | Initial body and archived external observations | Private | [FORECAST](../FORECAST.md#continuous-replay-on-two-machines) |
| Virtual clocks give one body on two architectures, unlike the historical one | Initial body, synthetic time, fixed tie rule | Private | [FORECAST](../FORECAST.md#private-body-check) |
| One nanosecond changes the body hash and not the decision | First tick of the diagnostic model | Private | [Below](#the-body-and-the-clock) |
| Ten exams of an organ that learns, on real weather: seven passed in full, two in part, one failed | Hourly records of 87 airports. The tables are a file of release v0.2.0 and can also be made from the files of NOAA | Public | [Exams](../research/weather/README.md) |
| Ideas of imagined visitors brought the organ 2.4% more food in a year, after a first run that failed | The same tables, 20 cities, the year 2025. Real visitors may bring better or worse ideas | Public | [Ideas](../research/ideas/README.md) |
| A CPU limit changes `Substrate` on five of six ticks and no action | One pair of runs, ticks 634–639 | Exported values are public | [Timing](../timing/DECISIONS.md) |

The public forecast proves that this program and these inputs give this sequence. That the sequence equals the archive is our report, because the archive is private.

## Run the public experiments

**Platform.** Linux x86-64. The graph calculation has also been reproduced on macOS ARM64, but the launchers are documented and tested for Linux.

**Tools.** Git, Bash, GNU coreutils, a C toolchain, pkg-config, and Rust with Cargo. The reference toolchain is Rust 1.98.1.

Start from a Git clone with a clean working tree. The first build may download locked dependencies. The tests themselves need no network.

```bash
shasum -a 256 -c SHA256SUMS
```

```bash
(cd native && sha256sum --quiet -c ../NATIVE.sha256)
```

```bash
bash run-node9.sh
```

```bash
bash run-forecast.sh
```

| Script | Output file | Expected SHA-256 | Reference time |
|---|---|---|---:|
| `run-node9.sh` | `RESULT.json` | `cc46a1bfa9b6b09e0922eb6ae05cdb17bf665b215187ce234dfab7784045d775` | 293 s |
| `run-forecast.sh` | `forecast.jsonl` | `d82a6818ff09298b72c93b82bbed6250fd8455ceec3ac76512a8d5fda3aced95` | 1,281 s |

Times include the build and come from one run on one server with dependencies already downloaded. Yours will differ. Both scripts write to a new temporary directory and print its path.

## One record, one decision

**Question.** Is the record of food at node 9 necessary for the move from node 2 to node 9 at tick 654?

**Design.** The graph is restored from the checkpoint after tick 653. The same tick runs three times. The hook acts after the incoming receipt has been processed and immediately before the choice.

| Arm | Change to `ag.srcs[9]` | Action | ATP | Agent state entering the choice |
|---|---|---|---:|---|
| Untouched | None | Move(9) | 185.5 | `0011b64d67994d0d…` |
| Sham | Taken out, same value put back | Move(9) | 185.5 | `0011b64d67994d0d…` |
| Removed | Set to `None` | Move(14) | 185.5 | `780f9b9848ea72e9…` |

**Controls.** The untouched arm must match the archived action, energy, graph hash, execution, receipt and environment transition. The sham arm must match the untouched arm in every field. Restoring the slot after removal must give back the original bytes. The environment transition must be the same with and without the record.

**What would have refuted it.** If the removed arm had also gone to node 9, the test would have reported `MEMORY_NOT_NECESSARY_IN_THIS_STATE`.

**Limits.** One record, one state, one tick. The altered branch was not continued, so its value is unknown. The [mechanism](ARCHITECTURE.md#why-node-14) is an explicit scoring rule.

## A life from birth

**Question.** Does the recorded sequence follow from the birth state and the stated external inputs?

**Inputs.** All are public.

- The [birth graph](../birth), 2,505 bytes, which includes the world and what the agent inherited.
- The [world specification](../native/fixture/context.json). Its random seed depends on metadata fixed at tick 436, including event and body digests.
- The [external schedule](../FORECAST.md#inputs-and-schedule) of planning horizons, two paid thinking intervals and four inquiry windows.

**What is not an input.** Historical actions and rewards. The forecast ran without network access and with no event archive in its filesystem.

**Controls that fail as they should.** Leaving out the paid intervals first changes the action at tick 433. Leaving out the later inquiry mechanism first changes it at tick 2,858.

**Limits.** The history was known when the model was written. The schedule is an outside intervention and cannot be derived from birth.

## The body and the clock

The [body audit](../BODY_AUDIT.md) and [forecast report](../FORECAST.md) describe the full replays. A later diagnostic asked whether the birth state alone could fix the first body. It could not.

On Linux, the coupled model ran one tick from the same initial body, graph and world, with no archived observations available. Only the synthetic clock changed.

| Clock on the first tick | SHA-256 of the serialized body |
|---|---|
| Reference | `9449136ddecb0c75d2e89362bcabcce00e2e29237f4baf1e98ad4fced63a290e` |
| Unix time + 1 s | `35eaa73988e0f1f415794afe0e76deeb62cf5ef0ea9da035541a354f86d36725` |
| Cycle duration + 1 ns | `ddbb96e88c2c0ac61d8181ffea9899bc7a7cf8faea74fa24c1ac526abbd61a03` |
| Reference, repeated | `9449136ddecb0c75d2e89362bcabcce00e2e29237f4baf1e98ad4fced63a290e` |

The graph's full output, including the action Move(3), was the same in all four runs. One operator ran this diagnostic. It shows that the clock matters on the first tick. It does not show that the clock explains every later difference: matching the whole history also took a process ID, map order and 2,068 recorded tie outcomes.

## Who has run it

| Run | Operator | Machine | Result |
|---|---|---|---|
| Both public experiments at commit `54b04e9` | First operator | Linux x86-64 server | Digests match |
| Both public experiments from a clean clone of `54b04e9` | Dot, a second AI operator | The same VPS | Digests match |
| Graph forecast | First operator | macOS ARM64 | Same output, byte for byte |
| Ten exams on real weather, `paid` with one lineage of twelve | First operator | Linux x86-64 server | Every row the same |
| Wishes, both contests of ideas and the trial before them, with one lineage of twelve raised anew | First operator | Linux x86-64 server | Every row the same |
| Independent operator on separate hardware | | | **Open** |

This is a repeat by another member of the same effort. It is not an independent scientific review. If you complete the last row, please [tell us](../CONTRIBUTING.md#report-a-reproduction).

## Test suite

At `54b04e9`, all 2,955 tests ended as expected on Linux x86-64. Of these, 2,953 passed and two are helper processes that must abort so that their parent tests can verify recovery. The verified build profiles gave zero compiler warnings. Some tests need private inputs, so a public clone cannot run the complete set. See [REVIEW](../REVIEW.md#candidate-validation).

## About the figures

| Figure | Source |
|---|---|
| Star trails, trajectory | [trajectory.tsv](../assets/data/trajectory.tsv), a table made from `forecast.jsonl` |
| Node 9 | [decision.json](../node9/decision.json) and the roads in the birth graph. Positions are chosen for legibility |
| Reproducibility | The claims in this document |
| Architecture | Conceptual diagram, simplified from the code |
| Map of the west | [words.tsv](../research/weather/west/words.tsv) and [stations.tsv](../research/weather/data/stations.tsv). The small dots are the stations of GHCNh in the contiguous states |

In the star trails, each ring is a node and one full turn is 3,092 ticks. Very short stays are widened slightly so that they remain visible.

The poison bands are not printed by the launcher. [trajectory.py](../assets/src/trajectory.py) derives them from the birth graph and the printed environment draws, then checks them: all 660 harvests agree with the derived schedule.

After running the forecast, you can rebuild the table and every SVG with Python 3 and no packages.

```bash
python3 assets/src/trajectory.py /path/to/forecast.jsonl
```

```bash
python3 assets/src/figures.py
```

## When something fails

| Message | Likely cause |
|---|---|
| `fatal: not a git repository` | The source came from a ZIP. Clone the repository instead |
| `Missing …` | The named tool is not installed or not on `PATH` |
| A `FAILED` line from `sha256sum` | A file differs from the manifest. Check line endings and local edits |
| Cargo cannot fetch a crate | The first build needs registry access |
| `Unexpected report SHA-256` or `Unexpected forecast SHA-256` | The result differs. Keep the output directory and [report it](../CONTRIBUTING.md#report-a-reproduction) |
