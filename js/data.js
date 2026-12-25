// The two live files: where they are, whether they are sound, and how to read any look out of them.
export const HOUR = 36e5, T = s => +new Date(s);
/* Where the ray of each question stands, in eighths of a turn clockwise from the top: pressure above, warmth to the right, wind below, water to the left. */
export const ASK_AT = [7, 6, 5, 0, 4, 3, 1, 2];
const LIVE = location.pathname.startsWith('/polaris/') && '/polaris-live/';
const ask = url => fetch(url, { cache: 'no-cache', signal: AbortSignal.timeout?.(20000) }).then(r => { if (!r.ok) throw Error('missing'); return r });
export const get = async (root, name, sound) => {
  const one = async url => { const r = await ask(url); let d; try { d = await r.json() } catch { throw Error('broken') } if (!sound(d)) throw Error('broken'); return d };
  return LIVE ? one(LIVE + name).catch(() => one(root + 'live/' + name)) : one(root + 'live/' + name);
};
const bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));
const okNow = d => d?.v === 1 && d.now?.length && d.cities?.length && d.asks?.length === 8 && d.mind && d.said && !isNaN(T(d.look));
const okLife = d => d?.v === 1 && d.looks?.length > 1 && d.cities?.length && d.asks?.length === 8 && !isNaN(T(d.start));

export async function read(root) {
  const [a, b] = await Promise.allSettled([get(root, 'now.json', okNow), get(root, 'life.json', okLife)]);
  if (a.status === 'rejected') throw a.reason;
  return life(a.value, b.status === 'fulfilled' ? b.value : null);
}

/* Four bits for an answer: 0 none, 1 no, 2 yes, and 2 more if she was closer. */
const tell = (p, b) => { const v = Array.from(p, (_, k) => b[k >> 1] >> 4 * (k & 1) & 15); return { y: v.map(x => x && (x - 1) % 2 + 1), hit: v.map(x => x && (x > 2 ? 2 : 1)) } };
/* One shape for every look: food[city], p and u [city*8+question] from 0 to 1 or null, y 0 none 1 no 2 yes, hit 0 none 1 the usual was closer 2 she was, wrote in minutes or null. */
function life(now, old) {
  const n = now.cities.length, looks = [], same = old && old.cities.join() === now.cities.map(c => c.name).join();
  if (same) old.looks.forEach((r, i) => {
    const t = T(old.start) + i * old.every * HOUR, d = new Date(t).toISOString(), f = bytes(r[0]), p = bytes(r[5]), y = bytes(r[6]), u = bytes(old.usual[d.slice(5, 7) + '-' + d.slice(11, 13)]);
    looks.push({ t, food: Array.from({ length: n }, (_, c) => (f[2 * c] + 256 * f[2 * c + 1]) / 100), eaten: r[1], paid: r[2], holds: r[3], ideas: r[4],
      p: Array.from(p, v => v === 255 ? null : v / 200), u: Array.from(u, v => v === 255 ? null : v / 200), ...tell(p, y), wrote: r[7] });
  });
  // The newest look comes from now.json, so that the scene never lags behind it when only one of the two files is new.
  const t = T(now.look), last = looks.at(-1);
  if (!last || t > last.t) {
    const p = Array(n * 8).fill(null), u = p.slice(); for (const [c, k, a, b] of now.now) { p[c * 8 + k] = Math.min(1, Math.max(0, a)); u[c * 8 + k] = b }
    looks.push({ t, food: now.cities.map(c => c.food), eaten: now.food.eaten, paid: now.food.paid, holds: now.mind.remembers, ideas: now.mind.thoughts, p, u, y: Array(n * 8).fill(0), hit: Array(n * 8).fill(0), wrote: now.wrote ? (T(now.wrote) - t) / 6e4 : null });
  }
  for (const l of looks) {
    l.total = l.food.reduce((a, b) => a + b, 0); l.n = l.closer = 0;
    for (const h of l.hit) { l.n += h > 0; l.closer += h === 2 }
  }
  return { now, looks, names: now.cities.map(c => c.name), asks: now.asks.map(a => a.id), wait: now.asks.map(a => a.wait), every: now.every, full: now.food.full, whole: same };
}
/* Fresh, late or old: judged by the time of the look, never by the time of the file. */
export function age(D) { const h = (Date.now() - T(D.now.look)) / HOUR; return h < D.every + 1.5 ? 'fresh' : h < 24 ? 'late' : 'old' }

/* Where the sun stands over the Earth at a moment: the point that has it overhead (low precision, about 0.01 degrees). */
export function sun(ms) {
  const r = Math.PI / 180, n = ms / 864e5 + 2440587.5 - 2451545, g = (357.528 + .9856003 * n) * r, l = (280.46 + .9856474 * n + 1.915 * Math.sin(g) + .02 * Math.sin(2 * g)) * r, e = 23.439 * r;
  const lat = Math.asin(Math.sin(e) * Math.sin(l)), lon = Math.atan2(Math.cos(e) * Math.sin(l), Math.cos(l)) - (18.697374558 + 24.06570982441908 * n) * 15 * r;
  return [Math.cos(lat) * Math.sin(lon), Math.sin(lat), Math.cos(lat) * Math.cos(lon)];
}
export const on = (lat, lon, r = 1) => { const k = Math.PI / 180, c = Math.cos(lat * k); return [c * Math.sin(lon * k) * r, Math.sin(lat * k) * r, c * Math.cos(lon * k) * r] };
