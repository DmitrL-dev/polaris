//! Recompute the Substrate drive from an archived pair of CPU timing traces.
//! This is a numerical audit of one drive, independent of the native simulator.
const DATA: &str = include_str!("timing.tsv");

struct Row {
    tick: u32,
    samples: u64,
    best: u64,
    sums: [u64; 2],
    myelin: f32,
    bias: f32,
    deficit: f32,
    recorded: [f32; 2],
}

fn read(data: &str) -> Vec<Row> {
    let mut lines = data.lines();
    assert_eq!(lines.next(), Some("tick\tsamples\tbest_ns\tarchive_ns\treplay_ns\tmyelin\tbias\tdeficit\tarchive_drive\treplay_drive"));
    let rows: Vec<_> = lines.enumerate().map(|(index, line)| {
        let c: Vec<_> = line.split('\t').collect();
        assert_eq!(c.len(), 10);
        let row = Row {
            tick: c[0].parse().unwrap(),
            samples: c[1].parse().unwrap(),
            best: c[2].parse().unwrap(),
            sums: [c[3].parse().unwrap(), c[4].parse().unwrap()],
            myelin: c[5].parse().unwrap(),
            bias: c[6].parse().unwrap(),
            deficit: c[7].parse().unwrap(),
            recorded: [c[8].parse().unwrap(), c[9].parse().unwrap()],
        };
        assert_eq!(row.tick, 634 + index as u32);
        assert_eq!(row.samples, u64::from(row.tick));
        assert!(row.best > 0 && row.sums.iter().all(|&sum| sum / row.samples >= row.best));
        assert!(row.myelin.is_finite() && row.bias.is_finite() && row.deficit.is_finite());
        assert!(row.recorded.iter().all(|x| (0.0..=1.0).contains(x)));
        row
    }).collect();
    assert_eq!(rows.len(), 22);
    rows
}

// The current cycle closes its sensor AFTER integrating drives.
// Both traces have the same non-timing inputs in this window.
fn predict(previous: &Row, current: &Row, sum_ns: u64) -> f32 {
    let mean = sum_ns as f64 / previous.samples as f64;
    let pressure = ((mean - previous.best as f64).max(0.0) / mean) as f32;
    let maturity = (current.myelin / 0.10).clamp(0.0, 1.0);
    let age = (current.tick as f32 / 20_000.0).clamp(0.0, 1.0);
    let raw = pressure.clamp(0.0, 1.0) * maturity * age;
    let biased = (raw * previous.bias).clamp(0.0, 1.0);
    if previous.deficit > 50_000.0 {
        return 1.0;
    }
    let bonus = ((1.0 + previous.deficit as f64 / 1000.0).log10() as f32).clamp(0.0, 0.30);
    (biased + bonus).clamp(0.0, 1.0)
}

fn verify(rows: &[Row]) {
    assert_eq!(rows[0].recorded[0].to_bits(), rows[0].recorded[1].to_bits());
    for pair in rows.windows(2) {
        let (prev, now) = (&pair[0], &pair[1]);
        for arm in 0..2 {
            let expected = now.recorded[arm].to_bits();
            let own = predict(prev, now, prev.sums[arm]);
            let swapped = predict(prev, now, prev.sums[1 - arm]);
            assert_eq!(own.to_bits(), expected, "tick {} arm {}", now.tick, arm);
            assert_ne!(swapped.to_bits(), expected, "swap at tick {}", now.tick);
        }
    }
}

fn main() {
    let rows = read(DATA);
    verify(&rows);
    println!("Tick 634 shares the initial drive. Ticks 635–655: 42/42 exact, 0/42 with swapped timings.");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn historical_pairs() {
        verify(&read(DATA));
    }

    #[test]
    #[should_panic]
    fn rejects_swapped_clocks() {
        let mut rows = read(DATA);
        rows[0].sums.swap(0, 1);
        verify(&rows);
    }

    #[test]
    #[should_panic]
    fn rejects_single_bit_change() {
        let mut rows = read(DATA);
        rows[20].recorded[0] = f32::from_bits(rows[20].recorded[0].to_bits() ^ 1);
        verify(&rows);
    }

    #[test]
    #[should_panic]
    fn rejects_missing_tick() {
        read(&DATA.lines().take(22).collect::<Vec<_>>().join("\n"));
    }
}
