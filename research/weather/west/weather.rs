// Real weather as a world to learn from: hourly airport observations (NOAA GHCNh, fetch.sh) turned into yes-or-no signs of a
// moment and yes-or-no questions about what comes. Every sign uses only the past; every answer is what really happened.
use std::process::Command;

pub const SIGNS: usize = 16;
pub const SIGN: [&str; SIGNS] = ["pressure fell 3h", "pressure below usual", "pressure fell 24h", "warmer than usual", "warmer than yesterday", "air damper than usual", "damper than yesterday",
    "wind from east half", "wind from south half", "wind above usual", "sky covered", "rain in last 3h", "poor visibility", "day", "second half of day", "warm half of year"];
pub const ASKS: usize = 9;
pub const ASK: [&str; ASKS] = ["rain within 6h", "rain in 12-24h", "warmer in 24h", "pressure up in 12h", "south wind in 12h", "covered in 12h", "windier in 6h", "warmer in 3h", "a coin"];
/// How many hours pass before the answer is known.
pub const WAIT: [usize; ASKS] = [6, 24, 24, 12, 12, 12, 6, 3, 3];
pub const STATIONS: [(&str, &str, f64); 12] = [("USW00014732", "New York", -73.9), ("USW00003017", "Denver", -104.7), ("USW00012839", "Miami", -80.3), ("USW00024233", "Seattle", -122.3),
    ("USW00023183", "Phoenix", -112.0), ("USW00026411", "Fairbanks", -147.9), ("USW00022521", "Honolulu", -157.9), ("USW00094846", "Chicago", -87.9),
    ("USW00012916", "New Orleans", -90.3), ("USW00023234", "San Francisco", -122.4), ("USW00014922", "Minneapolis", -93.2), ("USW00014739", "Boston", -71.0)];
/// Airports opened only for the later trials: shared mind with a home memory, children in new places.
#[allow(dead_code)]
pub const FRESH: [(&str, &str, f64); 15] = [("USW00026451", "Anchorage", -150.0), ("USW00013874", "Atlanta", -84.4), ("USW00003927", "Dallas", -97.0), ("USW00023169", "Las Vegas", -115.2),
    ("USW00024127", "Salt Lake City", -112.0), ("USW00094847", "Detroit", -83.3), ("USW00013994", "St Louis", -90.4), ("USW00024033", "Billings", -108.5), ("USW00014764", "Portland ME", -70.3),
    ("USW00023050", "Albuquerque", -106.6), ("USW00023174", "Los Angeles", -118.4), ("USW00012836", "Key West", -81.8), ("USW00014913", "Duluth", -92.2), ("USW00024131", "Boise", -116.2), ("USW00013897", "Nashville", -86.7)];
/// Airports opened only for the trial of senses she invents herself.
#[allow(dead_code)]
pub const THIRD: [(&str, &str, f64); 12] = [("USW00025309", "Juneau", -134.6), ("USW00021504", "Hilo", -155.0), ("USW00023044", "El Paso", -106.4), ("USW00013967", "Oklahoma City", -97.6),
    ("USW00013881", "Charlotte", -81.0), ("USW00024229", "Portland OR", -122.6), ("USW00023185", "Reno", -119.8), ("USW00012842", "Tampa", -82.5), ("USW00014820", "Cleveland", -81.9),
    ("USW00003947", "Kansas City", -94.7), ("USW00012921", "San Antonio", -98.5), ("USW00014607", "Caribou", -68.0)];
/// Airports opened only for the trial of care, 2020-2025.
#[allow(dead_code)]
pub const FOURTH: [(&str, &str, f64); 24] = [("USW00014735", "Albany", -73.8), ("USW00013893", "Memphis", -90.0), ("USW00013722", "Raleigh", -78.8), ("USW00014942", "Omaha", -95.9), ("USW00024157", "Spokane", -117.5), ("USW00023160", "Tucson", -111.0), ("USW00013889", "Jacksonville", -81.7), ("USW00014733", "Buffalo", -78.7), ("USW00024143", "Great Falls", -111.4), ("USW00023232", "Sacramento", -121.5), ("USW00026617", "Nome", -165.4), ("USW00022536", "Lihue", -159.3), ("USW00013970", "Baton Rouge", -91.1), ("USW00013740", "Richmond", -77.3), ("USW00093821", "Louisville", -85.7), ("USW00093819", "Indianapolis", -86.3), ("USW00014839", "Milwaukee", -87.9), ("USW00014933", "Des Moines", -93.7), ("USW00093193", "Fresno", -119.7), ("USW00023047", "Amarillo", -101.7), ("USW00014944", "Sioux Falls", -96.7), ("USW00013876", "Birmingham", -86.7), ("USW00014771", "Syracuse", -76.1), ("USW00094224", "Astoria", -123.9)];
pub const DRY_IS_EMPTY: &str = "2025-08-27";
/// One look is possible every so many hours.
pub const STEP: usize = 3;

#[derive(Clone, Copy, Default)]
pub struct Hour { pub temp: Option<f64>, pub dew: Option<f64>, pub slp: Option<f64>, pub dir: Option<f64>, pub speed: Option<f64>, pub rain: Option<f64>, pub vis: Option<f64>, pub sky: Option<f64> }
#[derive(Clone, Copy)]
pub struct Moment { pub hour: usize, pub year: usize, pub month: usize, pub clock: usize, pub x: u16, pub y: [i8; ASKS] }

/// Days since 2016-01-01.
fn day(y: usize, m: usize, d: usize) -> i64 {
    let (y, m, d) = (y as i64 - i64::from(m <= 2), (m as i64 + 9) % 12, d as i64);
    365 * y + y / 4 - y / 100 + y / 400 + (153 * m + 2) / 5 + d - 1 - 736_269
}
pub fn date(days: i64) -> (usize, usize, usize) {
    let z = days + 736_269; let era = z / 146_097; let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); let mp = (5 * doy + 2) / 153;
    let (d, m) = (doy - (153 * mp + 2) / 5 + 1, if mp < 10 { mp + 3 } else { mp - 9 });
    ((yoe + era * 400 + i64::from(m <= 2)) as usize, m as usize, d as usize)
}
pub fn hour_of(t: &str) -> Option<usize> {
    let n = |a: usize, b: usize| t.get(a..b).and_then(|s| s.parse::<usize>().ok());
    let (y, m, d, h, min) = (n(0, 4)?, n(5, 7)?, n(8, 10)?, n(11, 13)?, n(14, 16)?);
    usize::try_from((day(y, m, d) * 1440 + (h * 60 + min) as i64 + 30) / 60).ok()
}
pub fn load(dir: &str, station: &str, years: std::ops::RangeInclusive<usize>) -> Vec<Hour> {
    let mut all: Vec<Hour> = vec![];
    for y in years {
        let out = Command::new("gzip").arg("-dc").arg(format!("{dir}/hourly/{station}_{y}.tsv.gz")).output().expect("gzip");
        assert!(out.status.success(), "{station} {y}");
        for l in String::from_utf8(out.stdout).unwrap().lines().skip(1) {
            let f: Vec<&str> = l.split('\t').collect();
            let Some(h) = hour_of(f[0]) else { continue };
            if all.len() <= h { all.resize(h + 1, Hour::default()); }
            let v = |i: usize| f.get(i).and_then(|s| s.parse::<f64>().ok());
            // Since 27 August 2025 the archive leaves the rain of a dry hour empty instead of writing zero.
            let rain = v(6).or(if f[0] >= DRY_IS_EMPTY && v(1).is_some() { Some(0.0) } else { None });
            all[h] = Hour { temp: v(1), dew: v(2), slp: v(3), dir: v(4), speed: v(5), rain, vis: v(7), sky: v(8) };
        }
    }
    all
}
fn coin(h: usize, lon: f64) -> i8 { let mut s = (h as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ lon.to_bits(); s ^= s >> 31; s = s.wrapping_mul(0x94d0_49bb_1331_11eb); if s >> 40 & 1 == 0 { 1 } else { -1 } }

/// Signs and answers for every third hour. `usual` is a slow mean of what she has already lived through.
pub fn moments(all: &[Hour], lon: f64) -> Vec<Moment> {
    let last = |h: usize, f: &dyn Fn(&Hour) -> Option<f64>| (h.saturating_sub(2)..=h).rev().find_map(|i| all.get(i).and_then(f));
    let yes = |b: bool| if b { 1i8 } else { -1 };
    let (mut slp, mut wind) = (None::<f64>, None::<f64>);
    let (mut temp, mut damp) = ([None::<f64>; 24], [None::<f64>; 24]);
    let slow = |m: &mut Option<f64>, v: Option<f64>, days: f64| if let Some(v) = v { *m = Some(m.map_or(v, |o| o + (v - o) / days)); };
    let mut out = vec![];
    for h in 0..all.len() {
        let a = &all[h];
        let c = h % 24;
        if h % STEP == 0 && h >= 24 * 30 {
            let (y, month, _) = date(h as i64 / 24);
            let local = ((h % 24) as f64 + lon / 15.0).rem_euclid(24.0);
            let get = |b: usize, f: &dyn Fn(&Hour) -> Option<f64>| h.checked_sub(b).and_then(|i| last(i, f));
            let (p, t, d, w, s, v) = (get(0, &|a| a.slp), get(0, &|a| a.temp), get(0, &|a| a.dew), get(0, &|a| a.speed), get(0, &|a| a.sky), get(0, &|a| a.vis));
            // A calm or turning wind has no direction: then the last one that was known.
            let dir = (h.saturating_sub(12)..=h).rev().find_map(|i| all[i].dir.filter(|x| *x > 0.0 && *x <= 360.0));
            let rains = |from: usize, to: usize| -> Option<bool> { if to >= all.len() { return None; } let r: Vec<f64> = (from..=to).filter_map(|i| all[i].rain).collect(); if r.len() * 2 < to - from { None } else { Some(r.iter().any(|r| *r > 0.0)) } };
            let signs = (|| -> Option<[bool; SIGNS]> { Some([
                p? < get(3, &|a| a.slp)?, p? < slp?, p? < get(24, &|a| a.slp)?, t? > temp[c]?, t? > get(24, &|a| a.temp)?, t? - d? < damp[c]?, d? > get(24, &|a| a.dew)?,
                dir? < 180.0, (90.0..270.0).contains(&dir?), w? > wind?, s? >= 6.0, rains(h - 2, h)?, v? < 10.0, (6.0..18.0).contains(&local), local >= 12.0, (5..=10).contains(&month)]) })();
            if let Some(signs) = signs {
                let x = signs.iter().enumerate().map(|(i, s)| if *s { 1u16 << i } else { 0 }).sum();
                let then = |k: usize, f: &dyn Fn(&Hour) -> Option<f64>| if h + k < all.len() { last(h + k, f) } else { None };
                let o = |b: Option<bool>| b.map_or(0, yes);
                let far = (h + 9..=h + 12).rev().filter(|i| *i < all.len()).find_map(|i| all[i].dir.filter(|x| *x > 0.0 && *x <= 360.0));
                let y8 = [o(rains(h + 1, h + 6)), o(rains(h + 12, h + 24)), o(then(24, &|a| a.temp).zip(t).map(|(a, b)| a > b)), o(then(12, &|a| a.slp).zip(p).map(|(a, b)| a > b)),
                    o(far.filter(|_| h + 12 < all.len()).map(|d| (90.0..270.0).contains(&d))), o(then(12, &|a| a.sky).map(|s| s >= 6.0)), o(then(6, &|a| a.speed).zip(w).map(|(a, b)| a > b)),
                    o(then(3, &|a| a.temp).zip(t).map(|(a, b)| a > b)), coin(h, lon)];
                out.push(Moment { hour: h, year: y, month, clock: h % 24 / STEP, x, y: y8 });
            }
        }
        slow(&mut slp, a.slp, 24.0 * 30.0); slow(&mut wind, a.speed, 24.0 * 30.0);
        slow(&mut temp[c], a.temp, 10.0); slow(&mut damp[c], a.temp.zip(a.dew).map(|(t, d)| t - d), 10.0);
    }
    out
}
