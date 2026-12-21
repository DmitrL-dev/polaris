# Polaris · 3,092 actions from the birth graph

[По-русски](README.ru.md) · **Release candidate**

Run `bash run-forecast.sh` from a Linux x86-64 Git checkout with the toolchain
listed below. It writes one JSON record per step and checks the digest of
the complete sequence. The initial graph, environment seed material and
operator schedule are included. The forecast has no historical action or
reward stream. We compared its output with the private history separately.
See [inputs, controls and limits](FORECAST.md).

## One decision at tick 654

Historical experiment, 24 November 2026.

Would an agent still take the road to node 9 if it lost just the record of food there?

The team restored the graph after tick 653 and ran the next decision three times.
At node 2, after processing the incoming receipt and immediately before route
selection, a test hook changed one slot, `ag.srcs[9]`.

| Intervention | Recorded move | Energy after the move (ATP) |
|---|---|---:|
| Leave the record alone | 2 → 9 | 185.5 |
| Take it out and put the same value back | 2 → 9 | 185.5 |
| Leave the slot empty | 2 → 14 | 185.5 |

The second run controls for the act of editing memory. The hook also restores
the original slot temporarily and compares the serialized agent byte for byte.
The test checks the external environment transition across branches. It reports
a negative finding if removing the slot leaves the decision unchanged.

**What follows from this?** The archived report supports a causal role for that
slot in this one choice. An ordinary routing rule that reads a table could
produce this effect. Both branches ended the step with the same energy.
Only the historical trajectory continued to tick 655. We cannot infer which
route would have been better.

## Run the native decision test

From a Git checkout on Linux x86-64, run `bash run-node9.sh`. Use Git, Bash,
GNU coreutils, Rust with Cargo, a C toolchain and pkg-config. The reference
toolchain is Rust 1.98.1. Cargo may need registry access for the first build.
The build checks Git provenance, so a source ZIP alone is insufficient.
The test prints the report directory and verifies the full SHA-256 against
the historical result. [How the fixture works](node9/portable/README.md).

## Does host speed affect decisions?

We replayed six steps twice from the same starting point. A CPU quota of
40% of one core increased elapsed time from 96.47 to 268.55 seconds. An
internal drive changed on five steps. All six actions and their energy
outcomes matched. See the [measurements and limits](timing/DECISIONS.md).

## Inspect the evidence

Inspect the [decision excerpt](node9/decision.json) with `jq -e -f check-excerpt.jq node9/decision.json`.
It includes the per-branch state digests. The environment and sham comparisons
are derived from the private report. See [extraction details](REVIEW.md).


1. Read the [original protocol](node9/PROTOCOL_RU.md) and [intervention design](node9/INTERVENTION_DESIGN_RU.md) (Russian).
2. Compare the [test hook](node9/intervention/node9_graph_test.inc.rs) with the [native assertions](node9/intervention/node9_resident_test.inc.rs).
3. Read the [baseline](node9/BASELINE_RESULT_RU.md), [byte comparison](node9/evidence_v1/BYTE_CHECK.txt) and [intervention report](node9/CAUSAL_RESULT_RU.md).
4. From this directory, verify the top-level package with `shasum -a 256 -c SHA256SUMS`. The manifest detects changed files. It does not authenticate their origin.

Check native sources with `(cd native && sha256sum -c ../NATIVE.sha256)`.

## Reproduction status

The control replay preserved all 22 graph states. All complete events differed
at the byte level. The follow-up [body audit](BODY_AUDIT.md) examined all
22 pairs and traced a drive difference to CPU timings. Run the
[standalone Rust check](timing/README.md) to reproduce that calculation from
the exported numbers. No private inputs are needed for the numerical check.

The [native test](node9/portable/README.md) reproduced the original report
byte for byte in four controlled checks. The last one used eight fixture
files with the original data directory masked. Removing the predecessor
event stopped verification before a report could be written.

[Private reconstruction](BODY_AUDIT.md#cross-host-reconstruction) matched all
3,092 serialized bodies on Linux x86-64 and macOS ARM64. It used archived
clock readings, process metadata, map order, graph energy effects and topic
eviction choices. Within that historical reconstruction, only ticks 634–655
included a joint graph and body replay. The separate forward model uses
synthetic telemetry for its private coupled test. Two Linux runs matched
each other on every body digest. These digests differ from the archive.
The public fixture tests the graph decision. It excludes the private body
and replay inputs. See the [release checklist](REVIEW.md).

## License

Original Polaris code in this repository is source-available under
[MITNC-1.0](LICENSE) (`LicenseRef-MITNC-1.0`). It excludes Anthropic and
other parties defined in Section 2. Read the redistribution and derivative
work conditions before reuse. Third-party materials retain their own licenses.

See [third-party notices](THIRD_PARTY.md) for vendored code.
