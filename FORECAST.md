# Forecast from the birth graph

Run `bash run-forecast.sh` in a Git checkout on Linux x86-64. The reference
build uses Rust 1.98.1 with the locked dependencies and the library test
profile at optimization level 1. The launcher prints the output directory.
Inspect a record with `sed -n '2858p' forecast.jsonl` there.

The SHA-256 of the 3,092 compact JSON lines including each final LF is
`d82a6818ff09298b72c93b82bbed6250fd8455ceec3ac76512a8d5fda3aced95`.
The digest check detects changes to this implementation's result. A match
alone cannot establish the provenance of the private historical archive.

## Inputs and schedule

The [test](native/assembly/polaris-core/src/body_trajectory.rs) decodes
a 2,505-byte birth checkpoint under [birth](birth) and validates the graph
binding. This includes the inherited state of the child. The test neither
recreates its ancestors nor starts a resident. The checkpoint SHA-256 is
`aada871330dc255e0eb4d118188f621a5a7d5f66af7fc29989b797fbf2299ad4`.

The model uses the original [environment specification](native/fixture/context.json).
Its random seed depends on metadata fixed at the historical activation,
including the event and body digests at tick 436. Those identifiers enter
the seed calculation. The model never reads that event or body. A birth
snapshot alone cannot predict a later external seed or operator intervention.

| Ticks | External protocol |
|---|---|
| 1–400 | Fixed horizon with policy evaluation at 1 and before each following 25-step block |
| 401–432 | Rolling horizon, policy evaluation at the close of 425 |
| 433–436 | Two externally scheduled two-step windows. Each requires a paid observation interval followed by an ordinary step |
| 437–2,836 | One environment draw per tick, with a poison swap below 1/200 |
| 2,837–2,900 | Allow the agent to test predictions about its own actions |
| 2,901–2,964 | Allow recall of closed questions |
| 2,965–3,028 | Allow paid probes of missing predictions |
| 3,029–3,092 | Allow new questions after a prediction failure |

The last four windows retain the environment stream. The dry model carries
closed answers in memory and enables recall only in its assigned window.
It computes service fees and repairs, uses one simulated endpoint epoch
and generates its own model receipts for the two paid Think intervals.
These two actions were required by the protocol. The run does not recreate
native leases, worker settlement, crash recovery or the complete event log.

## Checks against the archive

A separate Rust program read the output after the run. It checked the
chain of 3,092 original events from the genesis digest through the pinned
last event. Each row had 20 comparisons including tick, action, two policy
vectors, service fee, repair flag, environment draw, deliberation count,
inquiry journal and eleven graph fields including ATP, node and trace.
All 61,840 comparisons matched. The forecast ran with network isolation
and no event archive in its filesystem. The research history was already
known when implementing the model. This is a retrospective reproducibility
test. It gives no estimate of accuracy in an unseen world.

Two earlier versions serve as diagnostic controls. Omitting the paid
windows first changed the action at 433. Restoring those intervals while
leaving out the later inquiry mechanism first changed it at 2,858. There,
the ordinary policy waited and the agent with inquiry chose to travel to
node 2. The later policy code is confined to the test build.

## Private body check

The coupled mode adds the original body at tick zero. It computes the
native cycle before applying the graph energy difference, verifies ATP
and death agreement, and hashes the entire serialized body at each step.
The graph makes the decisions in this model. Identical action traces with
and without the body do not establish a causal role for the body.

The diagnostic uses a logical second per cycle from Unix time 1,700,000,000,
1 ms per sampled phase, a synthetic PID reading at 200, portable activation
math, CBOR key sorting, and the largest numeric key on familiarity ties.
These choices are test-only. All 3,092 body digests differ from the
historical ones. See the [historical body audit](BODY_AUDIT.md) for the
external measurements needed to recover the original bytes.

| Private evidence | SHA-256 |
|---|---|
| Graph run receipt | `7e4ab558330096cc180f5faf64535833721207dc0f6cbefeca05a74ba5bb8c37` |
| Graph comparison receipt | `4298167fa36e489d4a88300c52d50ddfd553a69b0844274ff1dc5e0859981c53` |
| Coupled run receipt | `37a7f775c6ad9ae8ca3f746b13a111262b6caa57e9dcc332ba2271b0494f841f` |
| Coupled comparison receipt | `3a1cc10972e575051b362de07d32417d0faa0ad1251c89fc2da401942976d8f0` |
| Second coupled run receipt | `b806aa0626021919c3490ccff3efa92171a5c656f227ca8a6536611eaa680f79` |
| Second coupled comparison receipt | `1371bf2a3a82e7b3f58f0fa96d3d55e42025680116aba1fd04ce91bd39de429a` |
| Comparison program | `e914f51d33e9f59d9088a7dd6392c7e57d18ba8e29ac44275a63925c15625088` |

Two separate Linux x86-64 processes completed the coupled run in 5,699.73
and 5,648.10 seconds. Both produced the same 3,092 body hashes. The SHA-256
of the list (decimal tick, space, lowercase body digest, LF) was
`9b5f80a072714a49fb249db8d2e81824baacc90a89f00ff03cf574d5ced03e66`.
Both runs reproduced the graph-only output after removing the additional
body digest field.

## Continuous replay on two machines

The updated test advances the graph and body together for all 3,092 ticks
on Linux x86-64 and macOS ARM64. Both machines reproduced the coupled list
above and the same graph output. With `DOT_FORECAST=historical`, both matched
the historical body list (`d59eaf7782898a1f895f6c9a6e6f00acfaa49586ef75b7effad30a65916e972b`).
A separate Rust comparison on Linux verified each body digest against its
event and all 61,840 graph and protocol comparisons. The same operator
ran both machines. Additional file comparisons used shell tools outside
Rust and the recorders.

Both private modes start with the original body and compute energy from
the graph. Historical mode also consumes one private observation per tick
with clock samples and map ordering, a PID at tick 200 and 2,068 eviction
ranks from tick 1,025 onward. Those ranks reveal past tie outcomes.
No later body, action, reward or archived energy delta drives the run.
The test checks the list digest after the last tick. The public launcher
requires neither the body nor the observations and runs only the graph.

The first cross-host difference appeared at tick 1,000. A read-only working
directory prevented telemetry publication on Linux. Only two serialized
fields differed, `markov_last_emit_cycle` and `markov_prev_breath_phase_bits`.
Historical replay now requires the real writer and rename to succeed in
a temporary directory at ticks 1,000, 2,000 and 3,000. Coupled replay skips
publication. Both check the emission counter every tick. This test hook
leaves the live writer unchanged.

| Private receipt | SHA-256 |
|---|---|
| Tick 1,000 comparison | `dd5063d6b187bd5d02c15b567411c85ed710d9171a96ad141c6a5c3dd1a34379` |
| Linux historical | `6011bad3d27ee5084ce351e363b3cca9ed304673b6c4adac189b960fd4c6e4c3` |
| Linux archive comparison | `7dc6364e9199e7a267669090157e7f22eacd79d86054a724e0afcca7c2c1a811` |
| Mac historical | `1013f2969a9d61132f112a601ff015e3938568258cb2bc1b790fd466fad6f52c` |
| Linux coupled | `2945c42a617d00c43402b10b927b53f2ae36d1166954cdfc4b06adb2dd913095` |
| Mac coupled | `2bfeeaf38a1f58f4015d53052ba260451ed9bc283cc86bf8f1df47a8ef5971d6` |
