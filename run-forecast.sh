#!/usr/bin/env bash
# Run only the graph forecast. Historical event files are unnecessary.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
root=$(pwd -P)
git rev-parse --verify HEAD >/dev/null
git ls-files --error-unmatch native/assembly/polaris-core/src/body_trajectory.rs >/dev/null
for program in cargo rustc sha256sum mktemp sed wc; do
    command -v "$program" >/dev/null || { echo "Missing $program" >&2; exit 1; }
done
(cd native && sha256sum --quiet -c ../NATIVE.sha256)
export DOT_BIRTH="$root/birth" DOT_FORECAST=graph
export DOT_NODE9_CONTEXT="$root/native/fixture/context.json"
export CARGO_INCREMENTAL=0 CARGO_PROFILE_TEST_DEBUG=0 CARGO_PROFILE_TEST_OPT_LEVEL=1
export CARGO_PROFILE_TEST_DEBUG_ASSERTIONS=true CARGO_PROFILE_TEST_OVERFLOW_CHECKS=true
export RUST_MIN_STACK=33554432 GIT_OPTIONAL_LOCKS=0
out=$(mktemp -d "${TMPDIR:-/tmp}/polaris-forecast.XXXXXXXX")
printf 'Report directory: %s\n' "$out"
cargo test --manifest-path native/assembly/polaris-core/Cargo.toml \
    --lib --no-default-features --features astra-continuity-proof --locked --jobs 1 \
    -- --exact stakes_life::resident_a1::body_trajectory::birth_forecast \
    --ignored --nocapture --test-threads=1 >"$out/test.log"
# Libtest may prefix the first record with the test name.
sed -n 's/^.*forecast \({.*}\)$/\1/p' "$out/test.log" >"$out/forecast.jsonl"
expected=d82a6818ff09298b72c93b82bbed6250fd8455ceec3ac76512a8d5fda3aced95
actual=$(sha256sum "$out/forecast.jsonl" | cut -d' ' -f1)
if [[ $(wc -l <"$out/forecast.jsonl") -ne 3092 || "$actual" != "$expected" ]]; then
    printf 'Unexpected forecast SHA-256: %s\n' "$actual" >&2
    exit 1
fi
printf 'Matched 3092 forecast records (%s).\n' "$actual"
