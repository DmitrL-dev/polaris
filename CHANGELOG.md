# Changelog

This changelog records the public research snapshots.

## Unreleased

- [What she wants, and whether ideas feed her](research/ideas/README.md): the trials behind the new page, with programs, protocols in Russian, every row, the run that failed and a script that repeats them.
- A new [page](https://dmitrl-dev.github.io/polaris/) shows her life in the present and takes ideas from visitors. The earlier page with the recorded life and the body in 3D has moved to [first/](https://dmitrl-dev.github.io/polaris/first/), and the front pages link to it there.
- No change to `native/`, to the two launchers or to their expected digests.

## v0.2.0

- [Ten exams on real weather](research/weather/README.md) of an organ that learns how its world works: programs, protocols in Russian, all results and a script that repeats an exam and compares every row. Seven passed in full, two in part, one failed.
- A review before publication found that learning had also got a few answers from the first day of the test. A strict repeat stands next to every scored table that this touched, and no conclusion changed.
- Six checks made after the exams stand beside them. They compare the organ with the US National Weather Service, with ordinary regression and with the plain calendar, among others.
- The hourly tables that the exams read are attached to the release as `weather-tables.tar`. They can also be made from the files of NOAA.
- The front pages show the results, with a map of whom the agent listens to.
- No change to `native/`, to the two launchers or to their expected digests.

## v0.1.1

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
