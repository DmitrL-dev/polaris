# Security

Polaris is a research snapshot. It is not intended for production, for live operation or for restoring an existing agent.

## Report a vulnerability

Please report vulnerabilities privately with **Security → Report a vulnerability** on GitHub. Do not open a public issue for them. If that button is missing, open an issue that asks for a private contact and leave out the details.

Reports are especially useful if they concern:

- unsafe handling of checkpoints, manifests or other files read from disk;
- a way to make a launcher report a match when the result is different;
- private data, credentials or infrastructure details published by mistake.

Say which commit you used and how to reproduce the problem. If you found private data, do not copy it into the report. Point to its location.

## Before you run it

The launchers build Rust code and run one test each. Cargo also runs build scripts, including those of dependencies. Use a disposable machine or container if you have not reviewed the source. Network access is needed only to download dependencies.

`SHA256SUMS` and `NATIVE.sha256` detect changed files. They do not prove who published them.
