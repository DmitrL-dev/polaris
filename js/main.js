// The page: the living planet and who is hungry on it, a city, the workshop, her past, and the two quiet panels.
import { read, age, on, HOUR, T, ASK_AT } from './data.js';
import { createStage, clamp, span } from './stage/stage.js';
import { RING } from './stage/kinds.js';
import { createHer, UNIT, LOW } from './her.js';
import { sign, picture } from './sign.js';
import { createWorkshop } from './workshop.js';
import { createIdeas } from './ideas.js';
import { $, W, el, html, root, narrow, say, town, inside, num, pct, utc, day, long, left } from './words.js';

/* The first site had its scenes under numbers, and old links to them must lead there. */
if (/^#\d+$/.test(location.hash)) location.replace(`${root}first/${document.documentElement.lang === 'ru' ? 'ru/' : ''}${location.hash}`);
const calm = matchMedia('(prefers-reduced-motion:reduce)').matches;
/* mode: planet, city, teach (the workshop) or past */
let D, her, stage, shop, ideas, mode = 'planet', reading = -1, rays = [], names = [], gains = [], goal = 0, hush = 0, lookGoal = null, saidKey = '', wokeAt = performance.now();
const plain = t => { document.querySelector('.plain')?.remove(); if (t) document.querySelector('main').append(el('p', { class: 'plain' }, t)) };
const tell = t => { const s = $('says'); if (t === saidKey) return; saidKey = t; s.classList.toggle('off', !t); if (t) s.textContent = t };
/* Without WebGL the same page works as ordinary text and controls. */
const still = () => { const s = { flat: true, calm: true, lamp: 1, touched: () => 99, at: () => '' }; for (const k of ['place', 'fly', 'add', 'stir', 'measure', 'start']) s[k] = () => s; return s };

/* ---------- time and freshness ---------- */
function clock() {
  const box = $('live'); if (!D) return; const s = age(D), look = T(D.now.look), next = look + D.every * HOUR - Date.now(), b = el('b', {}, W[s]);
  box.className = 'live ' + s; const second = s === 'old' ? say(W.was, { date: day(look) }) : say(W.looked, { ago: say(W.ago, { t: long(Date.now() - look) }) }), third = s === 'fresh' ? (next > 6e4 ? say(W.next_in, { in: long(next) }) : W.soon) : '';
  const key = s + second + third; if (box.dataset.key !== key) { box.dataset.key = key; box.replaceChildren(b, el('span', {}, second), ...(third ? [el('span', {}, third)] : [])) }
  if (stage && her) { const lamp = { fresh: 1, late: .8, old: .34 }[s]; if (stage.lamp !== lamp) { stage.lamp = lamp; stage.stir(); hero() } }
}
function mark1() { her.fill(); $('mark').innerHTML = picture(sign(her.mind, { scale: 1.7, stroke: 2.4 }), 62); document.querySelector('link[rel=icon]').href = 'data:image/svg+xml,' + encodeURIComponent(picture('<circle r="62" fill="#0a1226"/>' + sign(her.mind, { scale: 2, stroke: 4 }), 62)) }

/* ---------- who is hungry ---------- */
const live = () => D.looks.at(-1).food, poorest = () => live().map((x, c) => [x, c]).filter(([x, c]) => x > 0 && her.ground[c]).sort((a, b) => a[0] - b[0]);
function hero() {
  const p = poorest()[0]; if (!p || age(D) === 'old') { $('hero-if').textContent = ''; return } const poor = p[0] < LOW;
  $('hero-h').textContent = say(poor ? W.hungry : W.lean, { city: inside(D.names[p[1]]), days: left(p[0]) }); $('hero-h').classList.toggle('calm', !poor); $('hero-if').textContent = W.if_none;
}
/* The names carry the days left at the moment that is shown, now or in her past. */
let shown = null; const foodShown = () => shown == null ? live() : D.looks[shown].food;
function labelNames() { const f = foodShown(); names.forEach((b, c) => { const low = f[c] < LOW && age(D) !== 'old'; b.classList.toggle('poor', low); b.replaceChildren(town(D.names[c]), ...(low || stage.flat ? [' ', el('i', {}, left(f[c]))] : [])) }) }

/* ---------- from place to place ---------- */
function go(to, c = to === 'teach' ? poorest()[0]?.[1] ?? 0 : her.city) {
  const from = mode, was = her.city; stopReading(); her.stop(); if (from === 'past' && to !== 'past') { lookGoal = D.looks.length - 1; shown = null; labelNames(); tell('') } if (from === 'teach' && to !== 'teach') shop.close();
  mode = to; html.dataset.mode = to; $('t-go').hidden = true; goal = to === 'city' ? 1 : 0; hush = to === 'teach' ? 1 : 0; her.showTips = true; wokeAt = performance.now();
  if (to === 'city' || to === 'teach') { if (was !== c) her.open = 0; her.city = c; her.out = 8; her.leaving = false } else her.leaving = true;
  if (stage.flat) { her.open = goal; her.hush = hush; if (her.leaving) her.city = -1 }
  const near = from === 'city' || from === 'teach'; stage.fly(to === 'past' ? 'planet' : to, to === 'planet' || to === 'past' ? { seconds: 1.8 } : { seconds: near ? 2 : 2.4, lift: near && was !== c ? .9 : 0 });
  if (to === 'city') words(); buttons(); if (to === 'teach') shop.open(c, from !== 'teach'); if (to === 'past') past();
  const f = to === 'city' ? $('city-name') : to === 'teach' ? (from !== 'teach' && $('teach-h')) : to === 'past' ? $('p-at') : from === 'teach' ? $('start') : from === 'city' ? names[was] : $('b-past'); if (f) f.focus({ preventScroll: true });
}
function buttons() {
  const r = reading >= 0, city = mode === 'city', planet = mode === 'planet', show = { hero: planet, start: true, city, key: city, prev: city && !r, next: city && !r, here: city && !r, close: !planet && !r && mode !== 'past', 'p-now': mode === 'past', past: mode === 'past', teach: mode === 'teach', step: r, nav: planet, replay: !stage.flat && !calm && D.looks.length > 1, 'b-past': !stage.flat && D.looks.length > 2, how: !stage.flat };
  for (const i in show) $(i).hidden = !show[i]; if (r) $('step').textContent = reading === lastStep() ? $('step').dataset.done : $('step').dataset.next; stage.measure();
}

/* ---------- a city ---------- */
function words() {
  const c = her.city, l = D.looks[Math.round(her.look)], now = l === D.looks.at(-1) && age(D) !== 'old'; $('city-name').textContent = town(D.names[c]);
  $('city-food').textContent = say(now ? W.food : W.food_then, { a: num(l.food[c], 1), b: num(D.full), days: left(l.food[c]) }); $('city-food').classList.toggle('poor', l.food[c] < LOW); $('city-when').textContent = now ? '' : say(l.wrote == null ? W.at_again : W.at_look, { date: day(l.t) });
  rays.forEach((e, q) => { const i = c * 8 + q, p = l.p[i]; e.className = p != null && p < l.u[i] ? 'less' : ''; e.replaceChildren(el('b', {}, p == null ? '–' : pct(p)), el('span', {}, W.asks[q]), ' ', el('i', {}, p == null ? W.none_said : say(W.usual, { u: pct(l.u[i]) }))); e.querySelector('i').before(el('br')) });
  stage.measure();
}
/* The eight names stand round the star, each beyond the end of its ray. */
const labels = { frame(f) {
  if (her.city >= 0 && her.open > .02) { const c = her.city, at = her.top(c), px = UNIT * f.camera.px / f.camera.k / f.camera.to(at)[2];
    for (let q = 0; q < 8; q++) { const s = ASK_AT[q], a = s * Math.PI / 4, x = Math.sin(a), y = -Math.cos(a), r = px * (RING + Math.max(.80, Math.abs(her.rays[c][q]) + .06)), sm = f.narrow, side = Math.abs(x) < .1 ? 0 : x > 0 ? 1 : -1;
      rays[q].classList.toggle('end', side < 0); rays[q].classList.toggle('mid', !side && (sm || s === 0)); rays[q].classList.toggle('over', sm && s === 4);
      f.label(rays[q], { at, dx: s === 4 ? (sm ? 0 : 16) : x * (r + (sm ? 40 : 12)), dy: y * (r + (sm ? (s === 4 ? 66 : 26) : side ? 8 : 34)), ax: sm ? .5 : side > 0 || s === 4 ? 0 : side < 0 ? 1 : .5, ay: .5, rank: 100, free: true, keep: true, light: span(her.open, .45, 1) * span(her.out, s + .3, s + 1.3) }) } }
  const eat = her.phase() === 'answer' && her.replay > 5.4, dim = 1 - Math.max(her.open, her.hush), food = foodShown();
  for (let c = 0; c < her.n; c++) { if (!her.ground[c]) continue; const bold = Math.max(...her.rays[c].map(Math.abs));
    f.label(names[c], { at: her.ground[c], dy: food[c] < LOW ? 22 : 14, rank: food[c] < LOW ? 200 - food[c] : 10 + bold, keep: food[c] < LOW && mode === 'planet', light: dim }); if (eat && Math.abs(her.change(c)) >= .05) f.label(gains[c], { at: her.top(c), dy: -(UNIT * f.camera.px / f.camera.k / f.camera.to(her.top(c))[2] * .5 + 8), rank: 50 + Math.abs(her.change(c)) }) }
  /* the open star, the hush of the workshop and the hand of time move softly */
  let busy = false; const step = (a, b, v) => Math.abs(b - a) < .002 ? b : a + (b - a) * (calm ? 1 : 1 - Math.exp(-f.dt * v));
  if (her.open !== goal || her.hush !== hush) { her.open = step(her.open, goal, 3.2); her.hush = step(her.hush, hush, 2.6); busy = true; if (her.open === 0 && her.hush === 0 && her.leaving) { her.city = -1; her.leaving = false } }
  if (lookGoal != null && her.look !== lookGoal) { her.look = step(her.look, lookGoal, mode === 'past' ? 7 : 3); busy = true; if (her.look === lookGoal) { if (her.city >= 0 && mode === 'city') words(); lookGoal = null } }
  if (reading >= 1 && her.out < 8) { her.out = calm ? 8 : Math.min(8, her.out + f.dt * 2.6); busy = true }
  /* The rings of the hungry breathe while somebody is here, and rest half a minute after the last touch. */
  her.breathes = mode !== 'teach' && Math.min(stage.touched(), (performance.now() - wokeAt) / 1000) < 30; html.classList.toggle('playing', her.replay >= 0);
  return busy } };

/* ---------- how to read it: four steps on one real star ---------- */
const best = l => { let b = 0, m = -1; for (let c = 0; c < her.n; c++) { if (!her.ground[c]) continue; const v = [...Array(8)].map((_, q) => l.p[c * 8 + q] == null ? -9 : Math.abs(l.p[c * 8 + q] - l.u[c * 8 + q])), s = Math.min(...v) < -1 ? -1 : v.reduce((x, y) => x + y); if (s > m) { m = s; b = c } } return b };
/* The last look in which the weather has answered all eight questions of a city. Without one the fourth step is left out. */
const answered = c => { let k = D.looks.length - 1; while (k >= 0 && D.looks[k].hit.slice(c * 8, c * 8 + 8).some(h => !h)) k--; return k }, lastStep = () => answered(her.city) < 0 ? 2 : 3;
function readStep(i) {
  reading = i; const c = her.city;
  if (i === 0) her.out = 0; if (i >= 1 && her.out < .01) her.out = .01;
  if (i === 3) { lookGoal = answered(c); her.showTips = true } else her.showTips = false;
  tell(say(W.read[i], { city: town(D.names[c]) })); buttons(); stage.stir();
}
function stopReading() { if (reading < 0) return; reading = -1; her.out = 8; her.showTips = true; if (her.look !== D.looks.length - 1) lookGoal = D.looks.length - 1; tell(''); stage.stir() }

/* ---------- the last six hours again ---------- */
function phase(p) { if (mode !== 'planet') return; const l = D.looks, a = l.at(-2), b = l.at(-1); if (!p) return tell(''); let up = 0, down = 0; if (a) b.food.forEach((x, i) => { const d = x - a.food[i]; d > .005 ? up++ : d < -.005 && down++ });
  tell(p === 'now' ? '' : say(W[p], { time: utc(p === 'back' ? a.t : b.t), up, down, n: b.p.filter(x => x != null).length })) }

/* ---------- her past: one bar for every look, as high as all her food was then ---------- */
function past() {
  const L = D.looks, n = L.length, most = Math.max(...L.map(l => l.total)), r = $('p-at'); r.max = n - 1; r.value = n - 1; $('p-line').setAttribute('viewBox', `0 0 ${n} 30`); $('p-line').setAttribute('preserveAspectRatio', 'none');
  $('p-line').innerHTML = L.map((l, i) => `<rect class="${l.wrote == null ? 'again' : 'wrote'}" x="${i + .12}" y="${(30 - 29 * l.total / most).toFixed(2)}" width=".76" height="${(29 * l.total / most).toFixed(2)}"/>`).join(''); turnTo(n - 1);
}
function turnTo(i) { const l = D.looks[i], t = say(l.wrote == null ? W.at_again : W.at_look, { date: day(l.t) }); lookGoal = i; shown = i; labelNames(); stage.measure(); $('p-at').setAttribute('aria-valuetext', t); $('p-at').style.setProperty('--at', i / (D.looks.length - 1)); tell(t); stage.stir() }

async function refresh() {
  try { const d = await read(root); if (D && d.now.made === D.now.made) { ideas?.read(); return clock() } D = d; plain('') } catch (e) { if (!D) { $('live').className = 'live none'; plain(W[e.message === 'broken' ? 'broken' : 'none']) } return clock() }
  if (stage && her) { Object.assign(her.D, D); D = her.D; if (mode !== 'past' && reading < 0) her.look = D.looks.length - 1; gainsText(); mark1(); labelNames(); hero(); if (mode === 'city') words(); buttons(); ideas.read(); stage.stir() } clock();
}
const gainsText = () => gains.forEach((e, c) => { const v = her.change(c); e.textContent = (v < 0 ? '−' : '+') + num(Math.abs(v), 1); e.className = v < 0 ? 'less off' : 'off'; e._on = false; e._w = undefined });

/* All twenty must be in sight, Honolulu and Fairbanks too: often they are the hungry ones. */
const PLANET = { turn: { az: 1.3, el: .5 }, sway: .045, camera: () => innerWidth < innerHeight ? { at: on(40, -117, 1.10), el: .86, d: 3.35, fov: .84, oy: .30 } : { at: on(39, -113, 1.12), el: .66, d: innerWidth < 1250 ? 2 : 1.72, fov: .70, ox: innerWidth < 1250 ? .34 : .26, oy: -.02 } };

async function begin() {
  $('step').dataset.next = $('step').textContent; html.dataset.mode = 'planet';
  for (const d of document.querySelectorAll('dialog')) if (!('closedBy' in HTMLDialogElement.prototype)) { let out = false; const past = e => { const r = d.getBoundingClientRect(); return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom }; d.addEventListener('pointerdown', e => { out = past(e) }); d.addEventListener('pointerup', e => { if (out && past(e)) d.close() }) }
  $('b-about').onclick = () => $('about').showModal(); $('nav').hidden = false;
  await refresh(); setInterval(() => document.hidden || refresh(), 6e5); setInterval(clock, 2e4); document.addEventListener('visibilitychange', () => { wokeAt = performance.now(); document.hidden || refresh() });
  await raise(); if (D) people(); else { stage.lamp = .34; const wait = setInterval(() => { if (D) { clearInterval(wait); people() } }, 1000) }
  if (location.hash === '#about') $('about').showModal();
}
/* The Earth alone. It turns with the true sun even when there is nothing to say about her. */
async function raise() {
  const get = (f, k) => fetch(root + 'data/' + f).then(r => { if (!r.ok) throw Error(f); return r[k]() });
  try { const [land, dots] = await Promise.all([get('land.json', 'json'), get('stations.bin', 'arrayBuffer')]); stage = createStage($('sky'), { land, stations: new Int16Array(dots), calm, light: narrow() }) }
  catch (e) { console.warn(e.message); stage = still(); html.classList.add('flat'); $('sky').remove(); $('hero').after(el('p', { class: 'small', id: 'nogl' }, W.nogl)) }
  stage.place('planet', PLANET); stage.start('planet'); html.classList.add('ready'); window.stage = stage;
}
function people() {
  her = createHer(D); her.leaving = false; her.press = c => c === her.city && mode !== 'planet' ? null : mode === 'teach' ? go('teach', c) : go('city', c); her.onphase = phase;
  names = D.names.map((c, i) => { const b = el('button', { type: 'button' }, town(c)); b.onclick = () => go(stage.flat ? 'teach' : 'city', i); $('names').append(b); return b }); gains = D.names.map(() => { const s = el('span', { 'aria-hidden': 'true' }); $('names').append(s); return s }); gainsText(); labelNames();
  rays = W.asks.map(() => $('rays').appendChild(el('li'))); [...ASK_AT].map((s, q) => [s, rays[q]]).sort((a, b) => a[0] - b[0]).forEach(([, e]) => $('rays').append(e));
  stage.place('city', { turn: { az: .5, el: .25 }, camera: () => { const px = narrow() ? Math.min(innerWidth * .27, innerHeight * .17) : Math.max(110, Math.min(innerWidth * .24, innerHeight * .295, innerHeight * .575 - 242)), fov = .70; return { at: her.top(her.city), el: .24, d: UNIT * innerHeight / (2 * Math.tan(fov / 2)) / px, fov, oy: narrow() ? .05 : .07 } } });
  stage.clock = () => { const L = D.looks, t = her.look, a = L[Math.floor(t)], b = L[Math.ceil(t)]; return t >= L.length - 1 ? Date.now() : a.t + (b.t - a.t) * (t % 1) };      // the sun of the look that is shown
  shop = createWorkshop({ her, stage, D, go }); ideas = createIdeas({ her, stage, D, go });
  stage.add({ order: 5, frame: her.frame }).add({ order: 6, ...labels }); mark1(); hero(); clock(); buttons(); ideas.read(); stage.stir();
  const step = k => { let c = her.city; do c = (c + k + her.n) % her.n; while (!her.ground[c]); go('city', c) };
  $('prev').onclick = () => step(-1); $('next').onclick = () => step(1); $('close').onclick = $('p-now').onclick = () => go('planet'); $('start').onclick = () => go('teach'); $('here').onclick = () => go('teach', her.city); $('b-past').onclick = () => go('past'); $('b-ideas').onclick = () => ideas.open();
  $('p-at').oninput = () => turnTo(+$('p-at').value); stage.onmiss = () => mode === 'city' && reading < 0 && go('planet');
  $('replay').onclick = () => { her.play(); stage.stir() };
  $('how').onclick = () => { her.stop(); go('city', best(D.looks.at(-1))); readStep(0) }; $('step').onclick = () => { if (reading === lastStep()) { stopReading(); buttons() } else readStep(reading + 1) };
  addEventListener('keydown', e => { if (e.key === 'Escape' && mode !== 'planet' && !document.querySelector('dialog[open]')) go('planet') });
  window.her = her; window.shop = shop; window.go = go;
}
begin();
