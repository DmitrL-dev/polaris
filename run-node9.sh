#!/usr/bin/env bash
# Build only the library test. No resident process is started.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
root=$(pwd -P)
git rev-parse --verify HEAD >/dev/null
git ls-files --error-unmatch native/assembly/polaris-core/src/node9_resident_test.inc.rs >/dev/null
for program in cargo rustc sha256sum mktemp; do
    command -v "$program" >/dev/null || { echo "Missing $program" >&2; exit 1; }
done
(cd native && sha256sum --quiet -c ../NATIVE.sha256)
# This launcher always exercises the bundled graph fixture.
unset DOT_NODE9_FIXTURE DOT_BODY_REPLAY_DIR DOT_BODY_OUTPUT
export POLARIS_NODE9_FIXTURE="$root/native/fixture/root"
export DOT_NODE9_CONTEXT="$root/native/fixture/context.json"
result_dir=$(mktemp -d "${TMPDIR:-/tmp}/polaris-node9.XXXXXXXX")
export DOT_NODE9_REPORT="$result_dir/RESULT.json"
echo "Report directory: $result_dir"
export CARGO_INCREMENTAL=0 CARGO_PROFILE_TEST_DEBUG=0 CARGO_PROFILE_TEST_OPT_LEVEL=0
export CARGO_PROFILE_TEST_DEBUG_ASSERTIONS=true CARGO_PROFILE_TEST_OVERFLOW_CHECKS=true
export RUST_MIN_STACK=33554432 GIT_OPTIONAL_LOCKS=0
cargo test --manifest-path native/assembly/polaris-core/Cargo.toml \
    --lib --no-default-features --features astra-continuity-proof --locked --jobs 1 \
    -- --exact stakes_life::resident_a1::dot_node9_archived_graph_necessity
expected=cc46a1bfa9b6b09e0922eb6ae05cdb17bf665b215187ce234dfab7784045d775
actual=$(sha256sum "$DOT_NODE9_REPORT" | cut -d' ' -f1)
if [[ "$actual" != "$expected" ]]; then
    printf 'Unexpected report SHA-256: %s\n' "$actual" >&2
    exit 1
fi
echo "Matched the complete recorded Node 9 report ($actual)."
