// An idea: what it is, how it is written in a title, and what it would have been worth to her in a year. No page, no picture here.
//   idea      { city, ask, more, when: [condition, ...] }      ask is a place in the list of questions of now.json; a hand gives one or two conditions, she herself up to three
//   condition { kind, how, h, more, cut }      kind 0..8, 'hour' or 'day';  how 'now', 'ago' or 'change';  more: above the mark or below it
import { HOUR, T } from './data.js';
export const KINDS = ['temperature', 'dew point', 'pressure', 'wind from east', 'wind from south', 'wind', 'visibility', 'sky', 'rain'], AGO = [3, 6, 12, 24, 48], STAKE = .13, DAY = .8;

/* ---------- the title: written exactly as the contest reads it ---------- */
export const tenth = x => Math.round(x * 10) / 10 || 0;
export const told = c => (typeof c.kind === 'string' ? c.kind : KINDS[c.kind] + (c.how === 'now' ? ' now' : c.how === 'ago' ? ` ${c.h}h ago` : ` change ${c.h}h`)) + (c.more ? ' > ' : ' < ') + tenth(c.cut);
export const title = (i, D) => ['Idea', D.names[i.city], D.asks[i.ask], i.more ? 'more' : 'less', i.when.map(told).join(' & ')].join(' | ');
const FORM = new RegExp(`^(?:(hour|day)|(${KINDS.join('|')}) (?:(now)|(3|6|12|24|48)h (ago)|(change) (3|6|12|24|48)h)) ([<>]) (-?\\d+(?:\\.\\d)?)$`);
export function parse(s) { const m = FORM.exec(String(s).trim()); return m && (m[1] ? { kind: m[1], how: 'now', h: 0, more: m[8] === '>', cut: +m[9] } : { kind: KINDS.indexOf(m[2]), how: m[3] || m[5] || m[6], h: +(m[4] || m[7] || 0), more: m[8] === '>', cut: +m[9] }) }

/* ---------- a year of one city ---------- */
const raw = s => Uint8Array.from(atob(s), c => c.charCodeAt(0)), NONE = -32768;
/* The eight questions stand in the files in one of two orders. A file may name its own; otherwise the temperatures in it tell which order it is, and a file that fits neither is refused. */
const JUDGE = ['rain within 6h', 'rain in 12-24h', 'warmer in 24h', 'pressure up in 12h', 'south wind in 12h', 'covered in 12h', 'windier in 6h', 'warmer in 3h'];
function columns(d, asks, now, came, s0) {
  if (d.asks) return asks.map(a => d.asks.indexOf(a));
  const fits = (col, h) => { let ok = 0, n = 0; for (let k = 0; k < d.looks; k++) { const s = s0 + 2 * k, a = now[s * 9], b = now[(s + h / 3) * 9], c = came[k * 8 + col]; if (c > 1 || a === NONE || b === NONE || b === undefined || a === b) continue; n++; ok += (b > a) === (c === 1) } return n > 100 && ok / n > .97 };
  for (const order of [asks, JUDGE]) if (fits(order.indexOf('warmer in 24h'), 24) && fits(order.indexOf('warmer in 3h'), 3)) return asks.map(a => order.indexOf(a));
  throw Error('broken');
}
export function unpack(d, asks) {
  if (d?.v !== 1 || d.kinds?.join() !== KINDS.join() || d.mean?.length !== 8 || !(d.looks > 0)) throw Error('broken');
  const now = new Int16Array(raw(d.now).buffer), says = new Int16Array(raw(d.says).buffer), came = raw(d.came), n = d.looks, s0 = (T(d.first) - T(d.start)) / HOUR / 3;
  if (says.length !== n * 8 || came.length !== n * 8 || now.length % 9 || s0 % 1 || s0 < 0 || now.length / 9 <= s0 + 2 * (n - 1)) throw Error('broken');
  const col = columns(d, asks, now, came, s0); if (col.some(c => c < 0)) throw Error('broken');
  const Y = { name: d.city, n, t0: T(d.first), mean: col.map(c => d.mean[c]), year: new Date(T(d.first)).getUTCFullYear() }, date = Array.from({ length: n }, (_, k) => new Date(Y.t0 + k * 6 * HOUR));
  Y.month = Uint8Array.from(date, t => t.getUTCMonth());
  Y.sun = Float64Array.from(date, t => ((t.getUTCHours() + d.lon / 15) % 24 + 24) % 24);
  Y.day = Int16Array.from(date, t => t.getUTCMonth() * 30 + t.getUTCDate());
  Y.says = (k, q) => says[k * 8 + col[q]] / 1000;
  Y.y = (k, q) => { const c = came[k * 8 + col[q]]; return c > 1 ? 0 : c ? 1 : -1 };      // 0: the answer is not known
  const at = (kind, s) => s < 0 ? NONE : now[s * 9 + kind];
  /* The number a condition speaks about, in tenths as in the file; NaN when an instrument was silent. */
  Y.value = (c, k) => {
    if (c.kind === 'hour') return Math.round(Y.sun[k] * 10); if (c.kind === 'day') return Y.day[k] * 10;
    const s = s0 + 2 * k, a = at(c.kind, c.how === 'ago' ? s - c.h / 3 : s); if (a === NONE) return NaN; if (c.how !== 'change') return a;
    const b = at(c.kind, s - c.h / 3); return b === NONE ? NaN : a - b;
  };
  Y.holds = (c, k) => { const v = Y.value(c, k), m = Math.round(c.cut * 10); return c.more ? v > m : v < m };
  return Y;
}
export const load = (root, i, asks) => fetch(`${root}data/year/${i}.json`).then(r => { if (!r.ok) throw Error('missing'); return r.json() }).then(d => unpack(d, asks));

/* ---------- what she ate, and what she would have eaten ---------- */
const side = x => x < 0 ? -1 : 1, clip = x => Math.min(1, Math.max(0, x));
export const ate = (Y, k, q, more = 0) => { const y = Y.y(k, q); return y ? STAKE * side(Y.says(k, q) + more) * (y - Y.mean[q]) : 0 };
/* Without an idea: the food of every look, about one question or about all eight. */
export function plain(Y, q = -1) {
  const gain = new Float32Array(Y.n); let food = 0, right = 0, n = 0;
  for (let k = 0; k < Y.n; k++) for (let j = q < 0 ? 0 : q; j <= (q < 0 ? 7 : q); j++) { const g = ate(Y, k, j); if (!Y.y(k, j)) continue; gain[k] += g; food += g; n++; right += g > 0 }
  return { gain, food, n, right, wrong: n ? 1 - right / n : 0 };
}
/* The question about which she was most often wrong in this city. */
export const worst = Y => { let b = 0, w = -1; for (let q = 0; q < 8; q++) { const p = plain(Y, q); if (p.wrong > w) { w = p.wrong; b = q } } return { ask: b, wrong: w } };
/* With an idea. It moves her words by w wherever it holds, and w is what she had missed there on the average. */
export function trial(Y, idea) {
  const q = idea.ask, on = new Uint8Array(Y.n), gain = new Float32Array(Y.n), month = new Float64Array(12); let n = 0, held = 0, miss = 0, thought = 0, came = 0;
  for (let k = 0; k < Y.n; k++) { if (!idea.when.every(c => Y.holds(c, k))) continue; on[k] = 1; held++; const y = Y.y(k, q); if (!y) continue; const s = Y.says(k, q); n++; miss += y - Y.mean[q] - s; thought += clip((Y.mean[q] + s + 1) / 2); came += y > 0 }
  const w = n ? miss / n : 0; let food = 0, up = 0, down = 0;
  for (let k = 0; k < Y.n; k++) if (on[k] && Y.y(k, q)) { const g = ate(Y, k, q, w) - ate(Y, k, q); gain[k] = g; food += g; month[Y.month[k]] += g; up += g > 0; down += g < 0 }
  return { on, gain, held, n, w, thought: n ? thought / n : 0, came: n ? came / n : 0, food, up, down, fed: month.filter(x => x > 1e-9).length, cost: month.filter(x => x < -1e-9).length, right: !n || w > 0 === idea.more };
}

/* ---------- the marks a hand can choose between, and what she missed along them ---------- */
/* Marks with about equally many looks between them, so that every step of the slider matters. A mark is a pair: the number for 'above' and the one for 'below', which part the looks at the same place. bars: how much more or less often it came than she expected. */
export function scale(Y, c, q, other, marks = 100) {
  const v = []; for (let k = 0; k < Y.n; k++) { const x = Y.value(c, k); if (!Number.isNaN(x)) v.push([x, k]) } v.sort((a, b) => a[0] - b[0]); if (v.length < 2) return null;
  let cuts = [];
  if (c.kind === 'hour') { const u = [...new Set(v.map(x => x[0]))]; for (let i = 1; i < u.length; i++) { const m = Math.round((u[i - 1] + u[i]) / 20); cuts.push([m, m]) } }
  else { const each = v.length / marks; let had = 0; for (let i = 0; i < v.length - 1; i++) { had++; if (v[i + 1][0] !== v[i][0] && had >= each) { cuts.push([v[i][0] / 10, v[i + 1][0] / 10]); had = 0 } } if (!cuts.length) for (let i = 0; i < v.length - 1; i++) if (v[i + 1][0] !== v[i][0]) { cuts.push([v[i][0] / 10, v[i + 1][0] / 10]); break } }
  if (!cuts.length) return null;
  const bars = []; if (q >= 0) {
    /* One place along the slider for every look; then neighbours are put together until there are enough of them to mean something. */
    const cell = Array.from({ length: cuts.length + 1 }, () => [0, 0]); let i = 0, all = 0; for (const [x, k] of v) { while (i < cuts.length && x > Math.round(cuts[i][0] * 10)) i++; const y = Y.y(k, q); if (!y || other && !Y.holds(other, k)) continue; cell[i][0] += (y - Y.mean[q] - Y.says(k, q)) / 2; cell[i][1]++; all++ }
    const enough = Math.max(25, all / 26); let a = 0, s = 0, m = 0; for (let j = 0; j < cell.length; j++) { s += cell[j][0]; m += cell[j][1]; if (m >= enough || j === cell.length - 1) { if (m < enough / 2 && bars.length) { const b = bars.at(-1); b.v = (b.v * b.n + s) / (b.n + m); b.n += m; b.to = j + 1 } else if (m) bars.push({ from: a, to: j + 1, v: s / m, n: m }); a = j + 1; s = m = 0 } }
  }
  return { cuts, bars };
}
