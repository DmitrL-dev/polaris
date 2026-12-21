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

The candidate includes a [birth graph forecast](FORECAST.md) and a
separate intervention at node 2 on tick 654.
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
- [x] Compare the complete archived body trajectory on x86-64 and ARM64.
- [x] Inspect the birth checkpoint and package its one compressed chunk and manifest.
- [x] Recompute 3,092 actions in isolation and compare them to the sealed archive.
- [x] Run the forecast launcher from a fresh clone with candidate changes applied.
- [x] Have Dot, a second AI operator, repeat both experiments from a clean clone of `54b04e9` on the same VPS. Both output digests matched.
- [ ] Have an independent operator reproduce both experiments on a separate host.

## Distinct research questions

[Cross-host reconstruction](BODY_AUDIT.md#cross-host-reconstruction) matched
3,092 archived bodies with external inputs and recorded eviction choices.
See the [body audit](BODY_AUDIT.md) for the
timing mechanism and map ordering. The scope of the historical graph test
does not include a deterministic restart of the whole organism. A six-step
controlled timing comparison cannot establish invariance over all trajectories.
The private replay inputs used for body diagnostics do not ship with this test.

## Distribution

The Rust core retains its original Cargo author entry, `Syntrex Team`.
The owner chose `Polaris contributors` for the copyright notice in this
distribution. See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY.md).

The native manifest is relative to `native/`. Always include both vendor
Cargo.lock files, even if a nested ignore file would omit them. Check with
`(cd native && sha256sum -c ../NATIVE.sha256)` and then `sha256sum -c SHA256SUMS`.
Do not publish an archive repository's branches or history. Publish only the
reviewed tree from a fresh repository with non-personal author metadata.

The original license template came from the-shop/mitnc, Git blob
`52c7eee9b8e8f71d992f3824ba33809580a2261d`. The owner selected the notice
“Polaris contributors”. See [LICENSE](LICENSE) for the complete terms.

## Changes since the first export

The PTX simulator measures the time spent checking a candidate on the host.
With the 1 µs reference, a stub scoring 0.8 for quality could reach the 1.6
acceptance threshold at 1 µs and fall below it at 2 µs. The optimization
arsenal now uses `2 × quality − 0.1` for simulation admission. Raw timing
remains in sandbox history. Simulated entries record a neutral 1.0× speedup.
This changes the acceptance policy for simulated candidates. The host timing
of a simulation gives no evidence of GPU throughput.

The CEP checkpoint path checks deque layout on little-endian 64-bit x86
and ARM builds. The release tests exercised x86-64 only. A failed layout
probe refuses restoration. The voice test now creates its field through
the owner factory. For isolated runs, set `POLARIS_VOICE_ARTIFACT_PATH`
to a fresh absolute path in a writable test directory.

## Candidate validation

The Linux and Mac test builds with Rust 1.98.1 produced zero warnings.
The additional Linux library check used the four features listed under
4b157fc and also produced zero warnings. See the [two-machine results](FORECAST.md#continuous-replay-on-two-machines)
for the graph and body checks and their private inputs.

Linux ran all 2,955 distinct tests, including 20 normally ignored tests.
The inventory retained every previous name and added a test rejecting
archived outcomes in the observation input. There were 2,953 passes and
two expected SIGABRT exits in `crash_child`. Both retry parents and the full
recovery test passed. The Node 9 report matched the original SHA-256.
The recorder measured 1,662.75 seconds with unchanged source and inputs.
Shell checks on names, statuses and file digests ran outside Rust and
the recorders.

| Artifact | SHA-256 |
|---|---|
| Native file manifest | `af7852007bbef44add8e8c6e4de0257fc4d1c2b29581b3453a3d78d1c3f76ce7` |
| Linux test build | `6f5345c137a8d2f76eda0c148974114a0496e0d0606e8bff223d83209c34dafd` |
| Mac test build | `ce99db9b7bea6262fac40a6e8d3df6ad11963b5414f9b1338e8fe0d99dc1f37a` |
| Linux additional library check | `583f42a1272de577d1567b28257bde376d3ecb26afa8bf7b08a5b4b207148475` |
| Linux full suite | `49e6a417e97c8df8a6ee08784f63a7ce37efe45eabce49d4cc166f063e1b19d0` |

## Validation at local commit 4b157fc

On Linux x86-64 with Rust 1.98.1, both the locked library test build and
the additional library check completed with zero compiler warnings. The
latter reproduced 69 warnings before the changes. It used `cargo check
--lib --locked --offline --no-default-features` with the following features
enabled together.

- `astra-continuity-proof`
- `native-invocation-qualification-v1`
- `native-postrepair-memory-v1`
- `native-resident-compute-v1`

Test fixtures, legacy wrappers and accessors now follow their consumers'
build conditions. The CEP checkpoint module builds for tests and C1 replay.
The updated profiles were verified on Linux. The prior Mac run predates
these changes.

The suite covered all 2,952 previous names plus the forward model and a
motor inquiry regression. All 20 normally ignored tests were included.
There were 2,952 passes and two expected SIGABRT exits in `crash_child`.
Both retry parents passed. The Node 9 report matched the original digest.
The recorder measured 1,709.50 seconds and confirmed unchanged inputs
and source. Shell tools counted test names and statuses outside the recorder.

The public launcher ran in a fresh clone of e4ef875 with the candidate
source, birth fixture and launcher applied to the index. It verified all
3,092 rows in 1,079.21 seconds including the build. For the separate private
archive comparison and its limits, see [forecast evidence](FORECAST.md).

| Artifact | SHA-256 |
|---|---|
| Native file manifest | `8d40b915d8d7496b41be7992ed30e59139f80e1650dab8c4717244d560d67d06` |
| Test build receipt | `633ce189a2784db019f6f4d90d5d6819503b8c3f00240034b496b927ae7464e5` |
| Additional library check receipt | `30bf602f4bfbba22e5e667e2b7082ccb8559c704cf77f963dac1a7b7a91a7218` |
| Public launcher receipt | `a73a411883876488003b96da82e977d659f0b4ee4307fd84de7f43da4b9a9f0b` |
| Full suite receipt | `1eb570c6666c5b65fd76667ac3933f213976b52f4cc642cafc39bb4dab91a54c` |

## Validation at local commit e4ef875

The locked library test build with `--no-default-features --features
astra-continuity-proof` produced zero warnings on Linux x86-64 and macOS
ARM64 with Rust 1.98.1. This resolves the 28 warnings from the previous
Linux test build. A separate Mac library check during development with
`native-invocation-qualification-v1`, `native-postrepair-memory-v1` and
`native-resident-compute-v1` added produced 69 warnings (66 unused code
and three unused imports). The clean build claim covers only the test profile.

The Linux suite ran 2,952 distinct tests in isolated processes, including
all 2,943 original names and 19 normally ignored tests. Of those, 2,950
passed and two `crash_child` helpers exited with the expected SIGABRT
(status 134). Both `crash_publication_retry` parents passed, as did the
full recovery phase and the 22-step trajectory window. The Node 9 report
matched the original SHA-256 above. The recorder measured 1,675.23 seconds
and confirmed unchanged inputs and source. Counts and name comparisons
used shell utilities on the logs outside Rust and the recorder.

The same operator ran both [trajectory checks](BODY_AUDIT.md).
The machines used different math paths, so their elapsed times cannot
isolate the effect of processor speed.

| Artifact | SHA-256 |
|---|---|
| Native file manifest | `7e963a310fbaec76e962b7ac191f2e56b20f069fa7d8b123d8f566756852995e` |
| Linux test build receipt | `2cd4624f931cac181fd928451d739a0b31c67ce4719c9481096b2501c621def4` |
| Mac test build receipt | `0d3083629e8a114caa18b6299e4f8ed54c7b6ba6c772e6a928191f424b0767c0` |

Linux full suite receipt SHA-256
`f84fa8896992b9fb2371cc5476c9d614113f171af65f3a7bb01e58a04873b888`

## Validation at local commit 59ef1b9

Linux x86-64, Rust 1.98.1, locked offline library tests with
`--no-default-features --features astra-continuity-proof`, optimization
level 1, overflow checks and debug assertions enabled. Each test ran in a
separate process without network access, including 18 normally ignored tests.
Some require private historical inputs. The public launcher runs only Node 9.

The inventory contains all 2,943 original names and four new tests. Of
2,947 executions, 2,944 passed on the full run. The voice test then passed
with a writable artifact destination. Two `crash_child` helpers aborted as
requested. Both parent tests verified SIGABRT and successful publication
on retry. No unexpected failures remained. The recovery qualification
also interrupted delivery after syncing the temporary event for tick 437
and verified delivery on reopen. These checks used disposable owner copies
and fresh test authority directories. The output counts were summarized
from recorded logs with awk outside Rust and the recorder.

Compiler warnings fell from 58 to 28 in this configuration. All remaining
warnings are `dead_code`. They cover diagnostic state, optional restart
and wire helpers, resident execution and research interfaces, and test
accessors. No blanket warning suppression was added. This build alone
cannot establish that those paths are unused in other feature combinations.

| Artifact | SHA-256 |
|---|---|
| Native file manifest | `6f1dd657cda90c5d97e856ff8072b236c4e450f9299ed4243f37b28f68c2c33f` |
| Build receipt | `3f32c81c9477f916de7d5147508e1981a1a2293e8455df2809c7b3d999572559` |
| Full suite receipt | `938f931fa84eb80231f976d4e717bd082f07c1c5f2af27d6a5e35821fedc9e6f` |
| Voice retry receipt | `d24cfc46e7136951952be819c35dd2ad86b4b9dc14a03c89a27683fc1b68a071` |
| Body reconstruction on this build | `daa6c8f4f8bc03d73f9198b50865e01c3d768419b7c01e52f5e18b3ae628b7ed` |

## Verification of the initial source export (2aa3ea3)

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
