# Does CPU availability change a decision?

In six paired steps, the CPU limit changed the recorded Substrate drive
on the last five steps. It changed zero proposed or executed actions.
This is a narrow result for this particular saved life and interval.

## Controlled comparison

Both runs started from the same sealed tick 633 prefix in separate copy-on-write
filesystems, with network access disabled. Each ran the same historical binary
for six cycles under a recorder on the same Linux host. The first had no quota
on the test scope. The second received 4,000 microseconds per 10,000 microsecond
period across the scope. The OS reported throttling in 26,841 of 26,850 periods.
The recorded elapsed times were 96.47 and 268.55 seconds including startup,
state loading, persistence and verification. No new birth or outside ATP was
allowed. The original HEAD remained unchanged.

| Tick | Action in both runs | Measured phases, normal (ms) | Measured phases, limited (ms) |
|---:|---|---:|---:|
| 634 | Move(5) | 16.37 | 50.64 |
| 635 | Move(8) | 8.78 | 29.41 |
| 636 | Idle | 9.79 | 28.45 |
| 637 | Harvest | 8.77 | 34.85 |
| 638 | Move(5) | 12.32 | 31.12 |
| 639 | Move(16) | 9.48 | 30.83 |

At 639, Substrate measured 0.21485567 without the quota and 0.21488993
with it. Hunger scored 1.0 on both sides. The identical first drive value
is expected because it reads measurements from the common prior step.
Both branches had the same proposal, post-action ATP and graph state at
every step. The recorded phase times cover part of a cycle.

## Separate historical check

The existing baseline covered 634–655, including the same first six ticks.
Do not add the two counts as independent observations. On all 22 pairs,
Hunger led and the decisions agreed. We also evaluated the Substrate formula
at 0 and 1 for its timing input, holding all other inputs fixed for each
recorded step. The recorded gain is positive and all intervening operations
are nondecreasing. Even at the upper bound, the smallest gap to Hunger
was 0.65077251 at tick 638. This calculation does not propagate the altered
state to future ticks.

The graph executor in this build receives graph state, endpoint, authority,
prior receipt, clock and environment. The drive ranking is not supplied
directly. Other paths, long trajectories and near ties remain open questions.
The input measures slowdown relative to prior performance. A CPU quota adds
scheduling delays. It does not emulate another processor architecture.
The tests ran once each in fixed order, so host load and cache effects
remain possible. A 22-step quota run stopped before its first step at
the normal disk admission check. Both six-step runs respected that check.

## Inspect the evidence

Run `jq -e -f timing/check-decisions.jq timing/decisions.json` from the root
with jq 1.7. The [rows](decisions.json) retain the original actions and drive
measurements. Equality flags come from the recorded Rust comparison of private
events and decoded states. The script checks the exported assertions. It cannot
reconstruct the private trajectory. Summary extraction used jq outside Rust
and the recorder.

| Private evidence | SHA-256 |
|---|---|
| Historical executable | `c127bd9a06db5765e9fb66379f83c411467b1f5555eba9a1e379c9b6b1b6c7a0` |
| Historical decision comparison | `9e3cba4af634a42f8962cd8a387db18eb842751c5857421b125d79dbbe1b0b5f` |
| Normal CPU receipt | `845a932880f390452629370a67cb65f99470c79c3da18544303265e9be48df3c` |
| Limited CPU receipt | `23425f3ff11e00991c006d80569be522088d96127d498cd21ea02b5baf319e83` |
| Paired CPU comparison | `d4e608f1d79857ee71787347cefa668d8ffa195f271480702541fd1f5345f85f` |
| Paired comparison receipt | `b8d0db05ebb813711c6080a1221af152ca70fb47ad2c7988609b161611a2bd5b` |
