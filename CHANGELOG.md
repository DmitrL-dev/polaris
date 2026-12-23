# Changelog

This changelog records the public research snapshots.

## Unreleased

- Five [studies beyond the recording](research/README.md), with protocols, data and failed ideas.
- Corrected the front pages and guides: the recorded agent dies at tick 3,208 when the run is continued, its long life is rare among new births, and the destination 14 depends on how the record was removed.
- An interactive [3D page](https://dmitrl-dev.github.io/polaris/) drawn from the published data. Its source is in `assets/src/page`.
- Corrected the inquiry study: the last step before the death was a poisoned meal, not plain starvation.
- A [study of the body](research/BODY_RESULT.md): it slept through the recording, what its parts reach when awake, and the first organ that takes part in a choice in a test. The 3D page now shows the anatomy.
- Security: the optional telepathy server no longer prints its session key. It used to appear in the start banner and in every login attempt. The key lasts until the server restarts, so restart it if its logs were shared. The launchers do not build this server. `NATIVE.sha256` changed for this one file, so its own digest no longer equals the one recorded in `REVIEW.md`.
- No change to the decision code, its inputs or the expected digests of the two launchers. The code of the studies is on the branch `studies`.

## v0.1.0

- New English and Russian front pages, visual identity and figures drawn from the public results.
- Guides to the architecture, reproducibility, research questions and common objections.
- Contribution, security and citation files, with issue and pull request templates.
- No change to the Rust source, tests, inputs, historical reports or expected digests.

## 2026-12-21

- `54b04e9` Replayed the historical body continuously from birth on Linux x86-64 and macOS ARM64, using archived observations. Isolated a telemetry difference between hosts at tick 1,000.
- `4b157fc` Reproduced 3,092 actions from the birth graph and verified the model that couples the graph with the body.

## 2026-12-20

- `e4ef875` Verified body reconstruction across hosts and exercised the resident contracts.
- `59ef1b9` Reconstructed the body at tick 654, stabilized admission of simulated PTX candidates and verified recovery.
- `2aa3ea3` First export: the Node 9 experiment and CPU timing evidence.

See [REVIEW.md](REVIEW.md) for the validation record of each commit.
