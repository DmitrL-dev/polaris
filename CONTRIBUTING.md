# Contributing

The best way to help is to try to prove us wrong.

## Report a reproduction

Run either [public experiment](docs/REPRODUCIBILITY.md#run-the-public-experiments), or one of the [exams on real weather](research/weather/README.md#repeat-an-exam), and open a **Reproduction report** issue. A mismatch is as valuable as a match.

Include the commit, operating system, CPU model, Rust version and the digest you obtained. For a weather exam, give its name and what `rerun.sh` said about the rows. If the result differs, keep the output directory. Before attaching logs, remove user names, host names and paths that you do not want to publish.

An independent run on separate hardware would close an item that is still open in the [release review](REVIEW.md#scope-of-the-candidate).

## Question a claim

Open a **Scientific question** issue. Name the claim, the document that makes it, and what evidence would change your mind. Corrections to wording that overstates a result are welcome.

## Propose a change

Open an issue before starting a large change. Keep each pull request to one purpose.

These files define the recorded results. Do not change them in an ordinary pull request.

- `native/` and `NATIVE.sha256`
- `birth/`, `node9/` and `timing/`
- `FORECAST.md`, `BODY_AUDIT.md`, `REVIEW.md`
- `run-forecast.sh`, `run-node9.sh` and the root `*.jq` filters

If you find an error in one of them, report it. A correction should be added beside the record, and never replace an expected digest to make a check pass.

For documentation:

- State the conditions next to the number.
- Separate what was observed from how you interpret it.
- Update `README.md` and `README.ru.md` together.
- Edit figures in `assets/src/figures.py`, then regenerate them.
- Update `SHA256SUMS` for every file you change, and add new public files to both `SHA256SUMS` and the allowlist in `.gitignore`.

## Terms

By submitting a contribution, you agree that it may be distributed under the repository's [license](LICENSE). Submit only work you have the right to share, and keep third-party notices intact. Never submit private archives, body snapshots, observations, keys or personal data.
