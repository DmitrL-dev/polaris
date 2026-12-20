# Isolated Node 9 test

The historical test creates its context from a machine-specific path.
The [fixture variant](node9_resident_test.inc.rs) opens a directory supplied
by the test operator. It pins the original event bytes for 653 and 654 before
reading the historical identity. It uses the engine's test-only qualification
context and checks that its synthetic authority identity is distinct.
There is no write to a resident journal. The report file must be new.

The bundled graph fixture contains eight files. There are three events (652, 653,
654), two graph manifests, two graph chunks and a JSON file with only the
environment field. No serialized body or owner approval file is required.
The fixture is 212 KiB on the reference filesystem. Its event identifiers
and environment bindings are part of the test input. Never use the live owner
directory to run this test.

## Integration boundary

The historical assembly uses source revision
`f263a3bbb7a48b5e7518a008d913a4915415834e`. The test version includes
[the original hook](../intervention/node9_graph_test.inc.rs) under
`cfg(test)` in nrgraph10_graph.rs and this variant in stakes_resident_a1.rs.
In nrgraph10_a1life.rs, call `dot_node9_before_choice(ag,&o)` exactly once
under `cfg(test)` immediately before `admit.choose(ag,&o)`.
Only one resident test include should be active.

The test name is
`stakes_life::resident_a1::dot_node9_archived_graph_necessity`.
Use the library test target with default features disabled and
`astra-continuity-proof` enabled. The repository ships the
assembly and fixture. The [launcher](../../run-node9.sh) sets the variables below. A reviewer with the test binary and
fixture sets the following variables.

| Variable | Input or output |
|---|---|
| POLARIS_NODE9_FIXTURE | Fixture root containing events, manifests and graph chunks |
| DOT_NODE9_CONTEXT | Context JSON containing the environment |
| DOT_NODE9_REPORT | New report path outside the read-only fixture |

Check the full report against the [recorded digest](../../REVIEW.md).
A matching report establishes the same single graph intervention. It
does not establish that a new simulation will generate the same body.

## Recorded checks

On Linux x86-64 the controlled rebuild reproduced the original full JSON
byte for byte. A second test used only the eight fixture files under the
historical mount point. A separate build of this variant read the same
fixture by explicit path with the original owner directory masked by
a read-only empty filesystem. The three reports have SHA-256
`cc46a1bfa9b6b09e0922eb6ae05cdb17bf665b215187ce234dfab7784045d775`.
Removing event 652 from a disposable copy made graph verification fail with
a missing-file error and no output report, as required.

| Private recorder receipt | SHA-256 |
|---|---|
| Historical rebuild | `92d3d4f0cc3c44be2cf09aec0e7c5d6725454c876466173b144db5fd6b81a395` |
| Rebuilt test | `f51305de67bd21355d3017a65d62057f437492028c7a71873b1a2decd345e9c6` |
| Reduced fixture | `ac8abbe39382060a2ae65b2bfb9d59edcb5c16e6b1be8e6254a69a46b7e171ae` |
| Fixture adapter build | `ca2fc44c95e75b18015e43912f62646adddb98ca233cd93dd9b2b96bfa8d9c9d` |
| Original directory masked | `0a448f7e36b2d2efd87ab7a33709e54680e9f1cffd49265eeec59f6dbfd06471` |
| Missing predecessor check | `9c9b5b37950db11a8b3d50fd703632a1f5ae170a3c80db58c6b1ee956a28c4c5` |
