# Release review · Node 9

## Evidence and extraction

The private RESULT.json and five recorder receipts matched the archived manifest.
Preparation completed. The first build failed before testing. The Git preparation,
second build and test completed. Recorder logs stay private. The fixture includes the graph identifier.
The original RESULT.json SHA-256 is
`cc46a1bfa9b6b09e0922eb6ae05cdb17bf665b215187ce234dfab7784045d775`.
With authorized access to that file, run
`jq -S -f extract.jq /path/to/RESULT.json | cmp - node9/decision.json`.
An excerpt alone cannot establish the two equality flags or the original digest.


Run `jq -se -f check-report.jq /path/to/RESULT.json` with jq 1.7.
Exit 0 means the declared values and selected invariants agree with the report
summarized here. Any other exit needs investigation. The filter cannot verify
the input files, recompute the graph or establish that the run happened.
Do not reconstruct missing evidence from the table.

## Scope of the candidate

The reproducible target is the decision at node 2 on tick 654.
The historical assembly was pinned to
`f263a3bbb7a48b5e7518a008d913a4915415834e`, plus two test includes and
three edits to install the hook and resident test. The export isolates
the library and excludes operational binaries, machine-specific documents
and the original Git database. In the exported source, examples of personal
names and server paths have been replaced. The test loads a graph identity
from a pinned event and uses a separate test authority. This is a research
snapshot. Do not use it for live operation or recovery of an existing life.

- [x] Compare the private report and five receipts with their recorded hashes.
- [x] Package events 652–654, two manifests, two graph chunks and the environment.
- [x] Confirm the eight files reproduce the historical report with the original
  directory masked. Removing 652 fails before report creation.
- [x] Check timing under CPU restriction. See [paired measurements](timing/DECISIONS.md).
- [x] Confirm owner authorization for the core and restart authority under
  MITNC-1.0 with collective attribution. Keep [third-party notices](THIRD_PARTY.md).
- [ ] Independent operator reproduction on a second host.

## Distinct research questions

Full-body replay remains unresolved. See [body audit](BODY_AUDIT.md) for the
timing mechanism and map ordering. The scope of the historical graph test
does not include a deterministic restart of the whole organism. A six-step
controlled timing comparison cannot establish invariance over all trajectories.
The private replay inputs used for body diagnostics do not ship with this test.

## Distribution

The native manifest is relative to `native/`. Always include both vendor
Cargo.lock files, even if a nested ignore file would omit them. Check with
`(cd native && sha256sum -c ../NATIVE.sha256)` and then `sha256sum -c SHA256SUMS`.
Do not publish an archive repository's branches or history. Publish only the
reviewed tree from a fresh repository with non-personal author metadata.

The original license template came from the-shop/mitnc, Git blob
`52c7eee9b8e8f71d992f3824ba33809580a2261d`. The owner selected the notice
“Polaris contributors”. See [LICENSE](LICENSE) for the complete terms.

## Verification of the source export

The Linux x86-64 source check used Rust 1.98.1, a populated offline Cargo
cache and the supplied launcher. The verifier used a shallow Git base and
the candidate files in the index for the build provenance check. The original
owner directory was hidden and the process had no network. Build and test
took 315.77 seconds. The recorder confirmed that inputs and source remained
unchanged. The output matched the historical JSON byte for byte.

| Artifact | SHA-256 |
|---|---|
| Native file manifest | `18eba54a89df9a701b1c0e17e5dd3b33508f30a09abccc12a4b564369f3503dd` |
| Test launcher | `ea12bfb1c97f6d40851f292fcf6dd55c44acb5a254554fc0ef64681984383f8e` |
| Private build and test receipt | `fcc93794827d5bcd4d8fb74f6b1ed95cf2809f3567da5472c0e0a9762428b883` |
