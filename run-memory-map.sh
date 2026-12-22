#!/usr/bin/env bash
# Research branch only. See research/MEMORY_MAP_PROTOCOL.md.
set -euo pipefail
cd "$(dirname "$0")"; root=$(pwd -P)
export DOT_BIRTH="$root/birth" DOT_NODE9_CONTEXT="$root/native/fixture/context.json"
export MEMORY_MAP_OUT="${1:?output directory}"
export CARGO_INCREMENTAL="${CARGO_INCREMENTAL:-0}" CARGO_PROFILE_TEST_DEBUG=0 CARGO_PROFILE_TEST_OPT_LEVEL=1
export CARGO_PROFILE_TEST_DEBUG_ASSERTIONS=true CARGO_PROFILE_TEST_OVERFLOW_CHECKS=true RUST_MIN_STACK=33554432
cargo test --manifest-path native/assembly/polaris-core/Cargo.toml --lib --no-default-features \
    --features astra-continuity-proof --locked --offline --jobs "${JOBS:-4}" -- \
    --exact stakes_life::resident_a1::"${2:-memory_map::memory_map}" --ignored --nocapture --test-threads=1
