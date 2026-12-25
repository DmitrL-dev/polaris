# Studies beyond the recording

The front page describes one recorded life. These studies, made in
December 2026, ask what it can and cannot tell us. They include results that
weaken our own earlier statements.

| Study | Question | Answer |
|---|---|---|
| Memory map · [protocol](MEMORY_MAP_PROTOCOL.md) · [result](MEMORY_MAP_RESULT.md) | How often is one record necessary for the action? | In 11.4% of 18,277 cases, on about half of all ticks. In 90% of cases a simple table rule predicts the outcome |
| Inquiry layer · [protocol](INQUIRY_FIX_PROTOCOL.md) · [result](INQUIRY_FIX_RESULT.md) | What happens after tick 3,092? | The agent runs down its energy and dies at tick 3,208. A repaired layer is safe, but useless for feeding |
| Hungry world · [protocol](HUNGRY_WORLD_PROTOCOL.md) · [confirmation protocol](HUNGRY_WORLD_CONFIRM_PROTOCOL.md) · [result](HUNGRY_WORLD_RESULT.md) | How do other births fare, and does memory help? | 39 of 256 are alive at tick 1,200. Without a map or memory of poison, none |
| Survival plan · [protocol](SURVIVE_PROTOCOL.md) · [result](SURVIVE_RESULT.md) | Can a better choice save more agents? | Yes: 187 of 1,024 against 136 |
| Poison · [result](POISON_RESULT.md) | Can the agent avoid poison by checking more? | Not at these prices. 21 variants, none adopted |
| Body · [result](BODY_RESULT.md) | Which parts of the body do anything, and can one of them help a choice? | It slept through the recording. Awake it has 103 links instead of 28. The first organ raises mean life from 41 to 171 ticks in a test, less than a plain note |

The first four had a protocol committed before the scored runs. The poison study
is exploratory and had none. In the body study the protocols are not published and
the map of links is a measurement without a pass criterion. The body itself is
private, so that study cannot be repeated outside the project.

## Exams on real weather

The studies above use worlds that we made up. In December 2026 an organ that learns
sat its first [ten exams on real weather](weather/README.md). They have their own folder with
the programs, our results and a script. You can repeat them on `main` with `rustc`, a few
common command-line tools and a 57 MB download of hourly tables.

## Wishes and ideas

These are the trials behind [her page](https://dmitrl-dev.github.io/polaris/), where people bring
ideas about the weather: [what she wants, and whether ideas feed her](ideas/README.md). One of the
scored runs failed, and it is there too. They use the same tables of the weather as the exams.

## Where the code is

The decision code on `main` is unchanged, and so are the digests that the launchers
expect. The code of the studies is on the branch [`studies`](https://github.com/DmitrL-dev/polaris/tree/studies).
Its history shows each protocol before its result. The changed behaviour sits
behind switches that are off by default and reachable only from test code.

`NATIVE.sha256` does not match on that branch, so `run-node9.sh` and
`run-forecast.sh` work only on `main`.

## Run a study

You need the tools listed on the [front page](../README.md#check-it-yourself).
Download the dependencies once, because the script builds offline.

```bash
git switch studies
```

```bash
cargo fetch --locked --manifest-path native/assembly/polaris-core/Cargo.toml
```

```bash
mkdir -p out && bash run-memory-map.sh "$PWD/out" memory_map::memory_map
```

| Last argument | Writes the data of |
|---|---|
| `memory_map::memory_map` | Memory map |
| `memory_map::inquiry_fix` | Inquiry layer |
| `hungry::hungry_world`, `hungry::hungry_check`, `hungry::hungry_confirm` | Hungry world |
| `hungry::hungry_improve`, `memory_map::survive_published` | Survival plan |

Compare the files with [data](data/). We got identical files on macOS ARM64 in
repeated runs. The memory map, the inquiry layer and the survival plan were also
repeated on Linux x86-64, with identical files. The hungry world was run only on
macOS and the poison study only on Linux. All runs were made by us; nobody
has repeated them independently.
