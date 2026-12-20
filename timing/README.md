# Why two runs with identical moves have different bodies

The control compared two recordings of the same route from tick 634 through
655. All 22 graph states match byte for byte. All 22 body addresses differ.
Tick 634 already records different elapsed times. From tick 635, those
measurements change an internal drive named Substrate.

## Run the calculation

From the repository root, with Rust installed, run the following in a shell.
The example writes binaries to a fresh directory. It needs no network, Cargo,
external crates, owner files or service accounts.

```sh
(
  set -eu
  out=$(mktemp -d)
  trap 'rm -f "$out/tests" "$out/replay" && rmdir "$out"' EXIT
  rustc --edition 2021 --test timing/replay.rs -o "$out/tests"
  "$out/tests"
  rustc --edition 2021 -O timing/replay.rs -o "$out/replay"
  "$out/replay"
)
```

Reference run on Linux x86-64 with rustc 1.98.1 passed four tests. The expected
output is `Tick 634 shares the initial drive. Ticks 635–655: 42/42 exact, 0/42 with swapped timings.`
The test compares f32 bit patterns. If a platform's math library changes a
rounded value, record the compiler, target and failing tick before interpreting it.

## Read one pair

At tick 634 both recordings end with intensity 0.21351853013038635.
The sums of measured phase times are already different, 6,676,658,563 ns
and 6,677,989,975 ns. The next cycle reads these totals before closing its own
sensor. The two calculated intensities now differ.

Each row in [timing.tsv](timing.tsv) contains the cycle number, comparable
sample count, best cycle in ns, cumulative measured times in ns for each
recording, myelin, bias, deficit and both recorded intensities. Only the sums
and intensities need separate columns. Equality of the other columns was
checked before export. Rows are paired observations along one trajectory.

For tick t the mean uses the prior row's sum and count. Pressure is the
positive difference between that mean and the best time divided by the mean.
The drive multiplies pressure by the current maturity and age factors, applies
the prior bias and adds a bonus based on the prior deficit. See
[replay.rs](replay.rs) for casts, clipping and operation order. The control
exchanges only the two sums. All 42 substituted results disagree with their
respective recorded targets. Tick 633 is outside this export, so the first
row anchors the public comparison. The private diagnostic also inspected 633.

## Scope

This calculation tests one mechanism. It does not run the graph, restore a
body or demonstrate a change in route. It consumes measured myelin and
recorded timing inputs. The two series are dependent and provide no estimate
of how often decisions would change in new worlds.
