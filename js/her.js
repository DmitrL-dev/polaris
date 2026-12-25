// Zvezdochka on the planet: twenty bodies, their food, the threads to the common star, her sign over each city and in the middle,
// and the replay of the last six hours. Everything here is read from the live files; nothing is made up in between, only faded.
import { on, ASK_AT } from './data.js';
import { mix } from './stage/kit.js';
import { clamp, span } from './stage/stage.js';
const PLACE = { 'New York': [40.78, -73.9], Denver: [39.85, -104.7], Miami: [25.79, -80.3], Seattle: [47.44, -122.3], Phoenix: [33.43, -112], Fairbanks: [64.8, -147.9], Honolulu: [21.32, -157.9], Chicago: [41.96, -87.9], 'New Orleans': [30, -90.3], Boston: [42.36, -71], Atlanta: [33.63, -84.4], Dallas: [32.9, -97], Minneapolis: [44.88, -93.2], 'San Francisco': [37.62, -122.4], 'Salt Lake City': [40.77, -112], Anchorage: [61.17, -150], 'Las Vegas': [36.08, -115.2], Billings: [45.81, -108.5], 'St Louis': [38.75, -90.4], Detroit: [42.23, -83.3] };
export const MIND = on(41, -98, 1.50), UNIT = .064, BIG = .21, REPLAY = 19;
const TALL = .22, GOLD = [1, .66, .20], THREAD = [.24, .46, 1], EMBER = [1, .30, .16];
/* Below this a body is called hungry: less than ten days of food, if nothing more comes in. A day costs 0.8. */
export const LOW = 8;

export function createHer(D) {
  const n = D.names.length, known = D.names.map(c => PLACE[c]), ground = known.map(a => a && on(...a, 1)), first = known.map(a => a ? (a[1] + 71) / -87 : 0);
  const food = Array(n).fill(0), rays = D.names.map(() => Array(8).fill(0)), tips = D.names.map(() => Array(8).fill(0)), mind = Array(8).fill(0), last = () => D.looks.length - 1;
  const far = (l, i) => l.p[i] == null || l.u[i] == null ? 0 : l.p[i] - l.u[i];
  /* what the page may set: look (may stand between two looks), open city and how far it is open, hush (how far everything else steps back for the workshop), how many rays are out, whether tips are shown */
  const her = { n, ground, food, rays, tips, mind, look: last(), city: -1, open: 0, hush: 0, out: 8, showTips: true, replay: -1, breathes: false, onphase: null, press: null, D, known };

  /* The replay, t in seconds: back to the look before the last one; the weather answers and the cities eat; they look again; she says the new forecasts. */
  const steps = (t, c) => { const w = t - first[c] * 1.2; return { old: span(t, 0, 1.6) - span(w, 14.6, 16.6), eat: 1 - span(t, 0, 1.6) + span(w, 4.6, 7.4), tip: w > 2.4 && w < 14.6, up: w > 8.6 && w < 11.8 ? (w - 8.6) / 2.6 : -9, down: w > 11.8 && w < 15.2 ? (w - 11.8) / 2.6 : -9 } };
  her.phase = () => her.replay < 0 ? '' : her.replay < 2.2 ? 'back' : her.replay < 8.4 ? 'answer' : her.replay < 11.6 ? 'looks' : her.replay < 17.4 ? 'says' : 'now';
  her.change = c => { const l = D.looks, b = l[last()], a = l[last() - 1]; return a ? b.food[c] - a.food[c] : 0 };
  her.top = c => { const r = 1 + TALL * food[c] / D.full + .012; return ground[c].map(x => x * r) };
  const bend = p => p.map((x, i) => x * 1.14 + MIND[i] * .20);
  /* A point on the thread between a city and the common star, t from 0 to 1. */
  her.thread = (c, t) => { const a = her.top(c), m = bend(a); return a.map((x, i) => mix(mix(x, m[i], t), mix(m[i], MIND[i], t), t)) };
  her.play = () => { if (last() > 0 && her.look === last()) her.replay = 0 };
  her.stop = () => { her.replay = -1 };

  let phase = '';
  function fill() {
    const L = D.looks, T = clamp(her.look, 0, last()), a = L[Math.floor(T)], b = L[Math.ceil(T)], k = T % 1, near = L[Math.round(T)], play = her.replay >= 0, p = L[last() - 1]; mind.fill(0); const sum = Array(8).fill(0), wave = [];
    for (let c = 0; c < n; c++) { const s = play ? steps(her.replay, c) : null; wave[c] = s;
      food[c] = s ? mix(p.food[c], b.food[c], clamp(s.eat)) : mix(a.food[c], b.food[c], k);
      for (let q = 0; q < 8; q++) { const i = c * 8 + q, v = s ? mix(far(b, i), far(p, i), clamp(s.old)) : mix(far(a, i), far(b, i), k);
        rays[c][q] = v; tips[c][q] = s ? s.tip && s.old > .5 && D.wait[q] <= D.every ? p.hit[i] : 0 : k > .02 && k < .98 ? 0 : near.hit[i]; mind[q] += v / n; sum[q] += Math.abs(v) / n } }
    for (let q = 0; q < 8; q++) mind[q] = (mind[q] < 0 ? -1 : 1) * sum[q];       // the common star: mean distance from the usual, solid or hollow by the side that weighs more
    return wave;
  }
  her.fill = fill;
  her.frame = f => {
    if (her.replay >= 0) { her.replay += f.dt; if (her.replay >= REPLAY) her.replay = -1 }
    const wave = fill(), now = her.phase(); if (now !== phase) { phase = now; her.onphase?.(now) }
    const lamp = f.lamp * f.globe, order = [], o = ground[her.city];
    /* When a city is open, a body close beside it would stand behind its rays, so it steps back almost completely. */
    const close = c => !!o && c !== her.city && Math.hypot(...ground[c].map((x, i) => x - o[i])) < .13;
    for (let c = 0; c < n; c++) { if (!ground[c]) continue; const s = wave[c], p = her.top(c), own = her.city === c, dim = own ? mix(1, .62, her.open) : mix(1, close(c) ? .05 : .26, her.open) * mix(1, .10, her.hush), full = clamp(food[c] / D.full), stir = s && s.eat > .01 && s.eat < .99 ? Math.sin(Math.PI * s.eat) * (her.change(c) >= 0 ? 1.3 : -.6) : 0, g = (.42 + .75 * full) * lamp * dim * (1 + stir);
      f.sparks.add({ at: ground[c], color: GOLD.map(x => x * g * .62), size: .020 + .034 * full });
      f.beams.add({ from: ground[c], to: p, color: GOLD.map(x => x * g), width: 7 + 5 * full * (1 + her.open), solid: 1 });
      /* What is missing: a hollow line up to a full store. Where little is left it glows, with a ring on the ground. */
      const poor = food[c] < LOW, top = ground[c].map(x => x * (1.012 + TALL)), faint = lamp * dim;
      f.beams.add({ from: p, to: top, color: (poor ? EMBER : THREAD).map(x => x * faint * (poor ? .55 : .16)), width: poor ? 5 : 3, solid: 1 });
      if (poor) { const beat = f.calm || own && her.hush > .5 ? 0 : Math.sin(f.now / 900 + c); f.sparks.add({ at: top, color: EMBER.map(x => x * faint * .8), size: .010 }); f.sparks.add({ at: ground[c], color: EMBER.map(x => x * faint * (.85 + .15 * beat)), size: .052 + .006 * beat, ring: 1 }); f.sparks.add({ at: ground[c], color: EMBER.map(x => x * faint * .5), size: .09 + .01 * beat }) }
      f.beams.add({ from: p, to: MIND, bend: bend(p), color: THREAD.map(x => x * lamp * dim), width: 5, up: s?.up, down: s?.down, glow: s ? lamp : 0 });
      order.push([c, f.camera.to(p)[2]]); if (!close(c) || her.open < .5) f.touch({ at: p, size: UNIT * f.camera.px / f.camera.k / f.camera.to(p)[2] * .5, press: () => her.press?.(c) });
      if (her.open < .5) f.touch({ at: ground[c], size: poor ? 34 : 26, press: () => her.press?.(c) }) }      // the place itself and the ring of hunger answer to a touch too
    order.push([-1, f.camera.to(MIND)[2]]); order.sort((a, b) => b[1] - a[1]);
    for (const [c] of order) { const own = c === her.city;
      if (c < 0) f.stars.add({ at: MIND, unit: BIG, rays: mind, light: lamp * mix(1, .45, her.open) * mix(1, .06, her.hush), shade: .3 });
      else f.stars.add({ at: her.top(c), unit: UNIT, rays: own ? rays[c].map((v, q) => v * span(her.out, ASK_AT[q], ASK_AT[q] + 1)) : rays[c], tips: own && !her.showTips ? null : tips[c], light: lamp * (own ? 1 : mix(1, close(c) ? .02 : .14, her.open) * mix(1, .05, her.hush)), guide: own ? her.open : 0, shade: own ? mix(.55, .9, her.open) : .55 }) }
    return her.replay >= 0 || her.breathes && !f.calm;
  };
  return her;
}
