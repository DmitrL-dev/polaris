
// rerun.sh gaps puts these lines at the end of a copy of paid.rs. They draw the cities of the exam again and print the families that
// never had a body in Cheyenne or Shreveport, where many hours lack a record of the rain or of the pressure.
fn main() {
    for lineage in 0..12 {
        for (k, f) in fields(240, &mut Rng::new("fifth", lineage)).into_iter().enumerate() {
            let mut r = Rng::new("line", f.seed);
            r.below(330 * 4);
            let there = |r: &mut Rng| some_cities(FIFTH.len(), f.bodies, r).into_iter().any(|c| matches!(FIFTH[c].1, "Cheyenne" | "Shreveport"));
            if !(0..LONG).any(|_| there(&mut r)) { println!("{lineage}\t{k}\t{:.3}\t{}", f.dear, f.bodies); }
        }
    }
}
