
// rerun.sh calendar puts these lines at the end of a copy of paid.rs, and into its `live` one line that hands over every question which a
// living body could have answered. What would the usual weather of the month and hour of 2020 and 2021 have scored over the very same lives?
// Counted as `known` in `live`; the calendar itself is that of first-exam/rulers.rs.
// ./calendar DIR SAGES > exam, group, world, price, life, known, calendar
static CELLS: std::sync::OnceLock<std::collections::HashMap<&'static str, Vec<[f64; Q]>>> = std::sync::OnceLock::new();
thread_local! { static SCORE: std::cell::RefCell<std::collections::BTreeMap<usize, f64>> = std::cell::RefCell::default(); }

fn cell(step: usize) -> usize { date((step / 4) as i64).1 * 4 + step % 4 }
/// Five looks' worth of the average keep a rare hour from saying too much.
fn cells(city: &City) -> Vec<[f64; Q]> {
    let mut sum = vec![city.mean.map(|m| (5.0 * f64::from(m), 5.0)); 13 * 4];
    for (step, look) in city.felt.iter().enumerate() {
        let Some((_, y)) = look else { continue };
        if date((step / 4) as i64).0 >= 2022 { break; }
        for q in 0..Q { if y[q] != 0 { let c = &mut sum[cell(step)][q]; c.0 += f64::from(y[q]); c.1 += 1.0; } }
    }
    sum.iter().map(|c| c.map(|(s, n)| s / n)).collect()
}
fn usual(city: &City, born: usize, t: usize, q: usize, y: i8, unsure: f64) {
    let (was, mean) = (f64::from(y), f64::from(city.mean[q]));
    let more = if y == 0 { 0.0 } else { (was - mean).powi(2) - (was - CELLS.get().unwrap()[city.name][cell(born + t)][q]).powi(2) };
    SCORE.with_borrow_mut(|s| *s.entry(born).or_default() += more / unsure);
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (new, threads) = (cities(&a[1], &FIFTH, 2020, 2025, 2022), knob("THREADS", 4.0) as usize);
    CELLS.set(new.iter().map(|c| (c.name, cells(c))).collect()).unwrap();
    // The lives of one family are a year apart, so the days of birth put them in order.
    let told = |head: String, out: &[Out]| -> String {
        let score: Vec<f64> = SCORE.take().into_values().collect();
        assert_eq!(score.len(), out.len());
        out.iter().zip(score).enumerate().map(|(g, (o, c))| format!("{head}\t{g}\t{:.4}\t{c:.4}\n", o.known)).collect()
    };
    println!("exam\tgroup\tworld\tprice\tlife\tknown\tcalendar");
    for l in 0..12 {
        let sage = Sage::load(&format!("{}/hers{l}.tsv", a[2]));
        let f: Vec<Field> = fields(240, &mut Rng::new("fifth", l)).into_iter().map(|f| Field { from: 2022, ..f }).collect();
        for r in many(f.len(), threads, |k| {
            let r = std::cell::RefCell::new(Rng::new("choice", f[k].seed));
            told(format!("paid\t{l}\t{k}\t{:.3}", f[k].dear), &line(&new, f[k], &|_, before| Way::Plan(sage.chooses(&f[k], born_with(before), &mut r.borrow_mut())), false))
        }) { print!("{r}"); }
    }
    for name in ["1,1,250,-,250", "1,1,500,-,500"] {
        for r in many(96, threads, |k| {
            let mut r = Rng::new("fifth", 1000 + k as u64);
            let bodies = 8 + r.below(9);
            let mut out: Vec<Out> = vec![];
            for g in 0..4 {
                let w = World { who: some_cities(new.len(), bodies, &mut r), born: (2 + 365 * (6 + g)) * 4, passed: YEAR, diary: false, whole: false, lore: out.last().map(|o| Arc::new(o.lore.clone())), dear: 0.0, carry: 0.0, stake: 0.13, seed: r.0 };
                out.push(live(&new, &w, Way::Plan(plan(name)), true));
            }
            told(format!("line\t{name}\t{k}\t0"), &out)
        }) { print!("{r}"); }
    }
}
