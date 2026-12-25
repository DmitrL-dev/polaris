// The live part of the page. It reads live/now.json, says how old it is, and draws only what the file holds.
import { drawMap } from './map.js';

const $ = id => document.getElementById(id);
const W = JSON.parse($('words').textContent), lang = document.documentElement.lang, root = document.body.dataset.root;
const HOUR = 36e5, AGAIN = 10 * 6e4, place = lang === 'ru' ? 'ru-RU' : 'en-GB', digits = lang === 'ru' ? 'ru-RU' : 'en-US';

/* ---------- words and numbers ---------- */
const say = (text, v = {}) => text.replace(/\{(\w+)\}/g, (_, k) => v[k]);
const num = (n, d = 0) => n.toLocaleString(digits, { minimumFractionDigits: d, maximumFractionDigits: d }).replace('-', '−');
const clip = p => Math.min(1, Math.max(0, p));
const pct = p => (p = clip(p), p > .995 ? '>99%' : p < .005 ? '<1%' : num(p * 100) + '%');
const part = p => num(Math.abs(p) * 100) + '%';
const day = d => d.toLocaleDateString(place, { day: 'numeric', month: 'long', timeZone: 'UTC' });
const hm = (d, zone = 'UTC') => d.toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit', timeZone: zone });
const utc = d => hm(d) + ' UTC';
const stamp = d => `${day(d)}, ${utc(d)}`;
const near = (d, to) => day(d) === day(to) ? utc(d) : lang === 'ru' ? `${utc(d)} ${day(d)}` : `${utc(d)} on ${day(d)}`;
const unit = ms => { const m = Math.abs(ms) / 6e4; return m < 90 ? [Math.round(m), 'minute'] : m < 48 * 60 ? [Math.round(m / 60), 'hour'] : [Math.round(m / 1440), 'day'] };
const ago = ms => { const [n, u] = unit(ms); return new Intl.RelativeTimeFormat(place).format(ms < 0 ? -n : n, u) };
const age = ms => { const [n, u] = unit(ms); return n.toLocaleString(place, { style: 'unit', unit: u, unitDisplay: 'long' }) };
const town = name => W.cities[name] || name;

/* ---------- small builders. Text is always set as text, never as markup. ---------- */
const el = (tag, set = {}, ...kids) => { const e = document.createElement(tag); for (const [k, v] of Object.entries(set)) if (k === 'class') e.className = v; else if (k.startsWith('--')) e.style.setProperty(k, v); else if (v === true) e.setAttribute(k, ''); else if (v !== false && v != null) e.setAttribute(k, v); e.append(...kids.filter(k => k != null)); return e };
const NS = 'http://www.w3.org/2000/svg';
const svg = (tag, set = {}, ...kids) => { const e = document.createElementNS(NS, tag); for (const k in set) e.setAttribute(k, set[k]); e.append(...kids); return e };
const star = () => svg('svg', { class: 'star', 'aria-hidden': 'true' }, svg('use', { href: '#star' }));
const at = v => (clip(v) * 100).toFixed(2) + '%';
const way = (p, u) => ({ '--p': at(p), '--u': at(u), '--a': at(Math.min(clip(p), u)), '--w': at(Math.abs(clip(p) - u)) });
const scale = (p, u, y) => el('div', { class: 'scale', 'aria-hidden': 'true', ...way(p, u), ...(y == null ? {} : { '--y': y * 100 + '%' }) }, el('i', { class: 'way' }), el('i', { class: 'ring' }), star(), y == null ? null : el('i', { class: 'truth' }));
const table = (cls, head, rows) => el('table', { class: cls }, el('thead', {}, el('tr', {}, ...head.map(h => el('th', { scope: 'col' }, h)))), el('tbody', {}, ...rows));
const options = (select, names, chosen) => { select.replaceChildren(...names.map((n, i) => el('option', { value: i, selected: i === chosen }, n))); select.value = chosen };

const tip = $('tip');
const showTip = (text, x, y) => { tip.textContent = text; tip.hidden = false; const r = tip.getBoundingClientRect(); tip.style.transform = `translate(${Math.max(8, Math.min(innerWidth - r.width - 8, x + 14))}px,${y + r.height + 22 > innerHeight ? y - r.height - 12 : y + 14}px)` };
const hideTip = () => { tip.hidden = true };

/* ---------- state ---------- */
let D = null, readAt = null, failedAt = null, problem = null, map = null, shown = '', ask = 0, city = null, flown = false;
let ledgerLook = null, ledgerAsk = 0, ideasAsk = 0;
const T = s => new Date(s);
const look = () => T(D.look);
const due = a => new Date(+look() + D.asks[a].wait * HOUR);
const cell = (c, a) => D.now.find(r => r[0] === c && r[1] === a);
/** fresh: the next look is not overdue by more than an hour and a half. late: up to a day old. old: more than a day. */
function state() { if (!D) return problem || 'wait'; const passed = Date.now() - look(); return passed < (D.every + 1.5) * HOUR ? 'fresh' : passed < 24 * HOUR ? 'late' : 'old' }

function sound(d) {
 const time = s => typeof s === 'string' && Number.isFinite(+T(s)), n = Number.isFinite;
 return d && d.v === 1 && time(d.look) && time(d.made) && +T(d.look) < Date.now() + HOUR && d.cities?.length > 0 && d.asks?.length === W.asks.length
  && d.now?.length > 0 && d.now.every(r => d.cities[r[0]] && d.asks[r[1]] && n(r[2]) && n(r[3])) && d.said?.total && d.said.rows && d.again?.days && d.food?.line?.length > 1 && d.mind?.learned;
}
// On the public site the live file lies in a repository of its own on the same host; the copy beside the page is only a spare one.
const LIVE = location.pathname.startsWith('/polaris/') && '/polaris-live/now.json';
async function read() {
 readAt = Date.now();
 try {
  const ask = url => fetch(url, { cache: 'no-cache', signal: AbortSignal.timeout?.(20000) }).then(r => { if (!r.ok) throw Error('missing'); return r });
  const answer = await (LIVE ? ask(LIVE).catch(() => ask(root + 'live/now.json')) : ask(root + 'live/now.json'));
  let d; try { d = await answer.json() } catch { throw Error('broken') }
  if (!sound(d)) throw Error('broken');
  const changed = !D || d.made !== D.made; D = d; failedAt = problem = null;
  if (changed) { const first = !shown || shown[0] === 'x'; shown = ''; drawAll(); drawTop(); if (first) keepPlace() }
 } catch (e) { failedAt = new Date(); problem = e.message === 'broken' ? 'broken' : 'none' }
 drawTop();
}

// The live sections appear after the page has been laid out. If the visitor came for a section below and has not moved, stay with it.
let moved = false; for (const e of ['wheel', 'touchstart', 'keydown', 'pointerdown']) addEventListener(e, () => { moved = true }, { once: true, passive: true });
function keepPlace() { const id = location.hash.slice(1), to = id && $(/^\d+$/.test(id) ? 'stage' : id); if (to && !moved) requestAnimationFrame(() => to.scrollIntoView({ behavior: 'instant' })) }

function answer(a) { const t = due(a), left = t - Date.now(), text = say(left > 0 ? W.due : W.past, { to: near(t, look()), rel: ago(left) }); return left > 0 || state() === 'old' ? text : `${text} ${W.past_next}` }

/* ---------- top: how old the data are, and one forecast large ---------- */
function drawTop() {
 const s = state(), box = $('reading'); if (s === 'wait') return;
 const live = !!D; document.querySelectorAll('[data-needs=live]').forEach(e => { e.hidden = !live });
 if (!live) { const key = 'x' + s; if (shown === key) return; shown = key;
  box.replaceChildren(el('div', { class: 'status' }, el('span', { class: 'state none', role: 'status' }, W.none)), el('div', { class: 'notice' }, el('p', {}, el('b', {}, W.none_h)), el('p', {}, s === 'broken' ? W.broken_p : W.none_p))); return }
 const now = Date.now(), next = new Date(+look() + D.every * HOUR), open = D.now.filter(r => +due(r[1]) > now), then = s === 'old' || !open.length, from = then ? D.now : open;
 const best = from.reduce((a, b) => Math.abs(clip(b[2]) - b[3]) > Math.abs(clip(a[2]) - a[3]) ? b : a), [c, a, p, u] = best;
 const nextText = s === 'fresh' ? `${W.next}: ${utc(next)}, ${+next > now ? ago(next - now) : W.soon}${hm(next, undefined) === hm(next) ? '' : ` (${say(W.at_you, { time: hm(next, undefined) })})`}` : null;
 const lastText = `${W.last}: ${stamp(look())}, ${ago(look() - now)}${D.wrote ? ', ' + say(W.written, { time: utc(T(D.wrote)) }) : ''}`;
 const note = s === 'late' ? say(W.late_p, { rel: ago(next - now) }) : s === 'old' ? say(W.old_p, { age: age(now - look()), date: stamp(look()) }) : null;
 const again = failedAt ? say(W.again, { time: hm(failedAt, undefined) }) : null, when = answer(a);
 const key = [s, nextText, lastText, note, again, best, when].join('|'); if (shown === key) return; shown = key;
 const word = W.sure[[.07, .25, .43, .57, .75, .93].filter(v => clip(p) >= v).length];
 const big = el('div', { class: 'big' + (flown ? '' : ' go'), 'aria-hidden': 'true', ...way(p, u), '--o': clip(p) > u ? 'left' : 'right' },
  el('i', { class: 'way' }), el('i', { class: 'ring' }), star(), el('span', { class: 't she' }, W.she_says, el('b', {}, pct(p))), el('span', { class: 't us' }, W.usual, el('b', {}, pct(u))),
  u > .35 ? el('span', { class: 'end' }, W.never) : null, u < .65 ? el('span', { class: 'end r' }, W.always) : null);
 flown = true;
 box.replaceChildren(
  el('div', { class: 'status' }, el('span', { class: 'state ' + s, role: 'status' }, W[s]), el('span', {}, lastText), nextText ? el('span', {}, nextText) : null, again ? el('span', { class: 'soft' }, again) : null),
  ...(note ? [el('p', { class: 'notice' }, note)] : []),
  el('div', { class: 'bold-head' }, el('div', {}, el('p', { class: 'soft' }, then ? W.bold_then : W.bold_now), el('p', { class: 'where' }, `${town(D.cities[c].name)}: ${W.asks[a].toLowerCase()}`)), el('p', { class: 'due' }, when)),
  el('p', { class: 'vh' }, say(W.say_row, { city: town(D.cities[c].name), p: pct(p), u: pct(u) })), big,
  el('p', { class: 'soft small' }, `${say(W.says_word, { word })} ${then ? W.bold_note_then : W.bold_note}`));
 $('now-h').textContent = s === 'fresh' ? W.now_h : say(W.now_h_old, { date: stamp(look()) });
 drawWhat();
 if (city == null) { ask = a; city = c; const radio = $('asks').querySelector(`input[value="${a}"]`); if (radio) radio.checked = true; drawNow(); drawTown() }
}

/* ---------- what she says now ---------- */
const span = a => ({ look: near(look(), look()), from: near(new Date(+look() + (a === 1 ? 12 : 1) * HOUR), look()), to: near(due(a), look()) });
function drawWhat() { $('what').textContent = `${say(W.what[ask], span(ask))} ${answer(ask)}` }
function drawNow() {
 const list = D.now.filter(r => r[1] === ask).sort((a, b) => clip(b[2]) - clip(a[2]));
 D.cities.forEach((_, i) => { const r = list.find(r => r[0] === i); map.set(i, r ? clip(r[2]) : null, r?.[3], r && pct(r[2])) });
 $('towns').replaceChildren(table('rows', [W.col_city, el('span', { class: 'vh' }, W.ask), W.col_she, W.col_usual], list.map(([c, , p, u]) => {
  const b = el('button', { type: 'button', 'aria-pressed': String(c === city), 'aria-controls': 'town' }, town(D.cities[c].name)); b.onclick = () => choose(c);
  return el('tr', { class: c === city ? 'on' : null, 'data-c': c }, el('th', { scope: 'row' }, b), el('td', { class: 'sc' }, scale(p, u)), el('td', { class: 'she-n' }, pct(p)), el('td', { class: 'us-n' }, pct(u)));
 })));
 map.on(city); drawWhat();
}
function choose(c) { city = c; $('towns').querySelectorAll('tr[data-c]').forEach(r => { const on = +r.dataset.c === c; r.classList.toggle('on', on); r.querySelector('button').setAttribute('aria-pressed', on) }); map.on(c); drawTown() }
function drawTown() {
 const c = D.cities[city]; $('town-pick').value = city;
 $('town-food').textContent = c.food > 0 ? say(W.food_of, { food: num(c.food, 1), full: num(D.food.full) }) : W.silent;
 $('town-says').replaceChildren(table('rows', [W.col_question, el('span', { class: 'vh' }, ''), W.col_she, W.col_usual], W.asks.flatMap((name, a) => { const r = cell(city, a); return r ? [el('tr', {}, el('th', { scope: 'row' }, el('span', {}, name)), el('td', { class: 'sc' }, scale(r[2], r[3])), el('td', { class: 'she-n' }, pct(r[2])), el('td', { class: 'us-n' }, pct(r[3])))] : [] })));
}
function drawTable() {
 $('all-table').replaceChildren(table('plain', [W.col_city, ...W.asks], D.cities.map((c, i) => el('tr', {}, el('th', { scope: 'row' }, town(c.name)), ...W.asks.map((_, a) => { const r = cell(i, a); return el('td', {}, ...(r ? [pct(r[2]) + ' ', el('small', {}, `(${pct(r[3])})`)] : ['–'])) })))));
}

/* ---------- did it come true ---------- */
function drawBefore() {
 const S = D.said, t = S.total, box = $('before-sum');
 if (!S.first) { box.replaceChildren(el('p', {}, W.before_none)); return }
 const parts = [el('p', {}, say(W.before_p, { date: day(T(S.first)), written: num(S.written), n: num(t.n) }))];
 if (t.n) { const e = 1 - t.she / t.usual; parts.push(el('p', {}, el('span', { class: 'share' }, part(t.closer / t.n)), say(W.closer_p, { closer: num(t.closer), n: num(t.n) })), el('p', {}, say(e >= 0 ? W.error_less : W.error_more, { share: part(e) })), el('p', { class: 'soft small' }, `${W.error_note} ${W.lead_note}`)) }
 else parts.push(el('p', {}, W.before_none));
 box.replaceChildren(...parts);
 const by = S.asks.map(k => k.n ? k.she / k.usual - 1 : null), most = Math.max(.5, ...by.map(v => Math.abs(v || 0)));
 $('before-asks').replaceChildren(el('table', { class: 'div' }, el('tbody', {}, ...by.flatMap((v, a) => v == null ? [] : [el('tr', { title: say(W.bar, { ask: W.asks[a], share: part(v), word: v < 0 ? W.less : W.more, n: num(S.asks[a].n) }) }, el('th', { scope: 'row' }, W.asks[a]), el('td', {}, el('div', { class: 'half' }, el('i', { class: v < 0 ? 'less' : 'more', '--w': Math.min(50, Math.abs(v) / most * 50).toFixed(1) + '%' }))), el('td', { class: 'n' }, (v < 0 ? '−' : '+') + part(v)))]))));
}
// On a phone the dot already shows what happened, so the last column only names who was closer.
const wideNarrow = (long, short) => el('span', {}, el('span', { class: 'wide' }, long), el('span', { class: 'narrow' }, short));
const lookRows = () => D.said.rows.filter(r => r[0] === ledgerLook && r[2] === ledgerAsk);
function freshLedger() { const L = D.said.looks; let k = L.length - 1; while (k > 0 && !D.said.rows.some(r => r[0] === k && r[2] === ledgerAsk && r[5] != null)) k--; ledgerLook = k }
function drawLedger() {
 const L = D.said.looks[ledgerLook]; if (!L) { $('ledger').replaceChildren(); return }
 const rows = lookRows(), over = +T(L.look) + D.asks[ledgerAsk].wait * HOUR < +look() + 1, done = rows.filter(r => r[5] != null);
 const miss = r => Math.abs(clip(r[3]) - r[5]) - Math.abs(clip(r[4]) - r[5]), wrote = stamp(T(L.wrote));
 $('ledger-sum').textContent = done.length ? say(W.ledger_sum, { wrote, n: num(done.length), closer: num(done.filter(r => miss(r) < 0).length) }) : say(W.ledger_wait, { wrote });
 $('ledger').replaceChildren(table('rows', [W.col_city, el('span', { class: 'vh' }, W.ask), W.col_she, W.col_usual, wideNarrow(W.col_what, W.col_mark)], rows.sort((a, b) => clip(b[3]) - clip(a[3])).map(r => {
  const [, c, , p, u, y] = r, m = y == null ? null : miss(r), text = y == null ? over ? W.missing : W.waiting : `${y ? W.happened : W.not}, ${m < 0 ? W.she_closer : m > 0 ? W.usual_closer : W.same}`;
  return el('tr', {}, el('th', { scope: 'row' }, el('span', {}, town(D.cities[c].name))), el('td', { class: 'sc' }, scale(p, u, y)), el('td', { class: 'she-n' }, pct(p)), el('td', { class: 'us-n' }, pct(u)), el('td', { class: 'end' + (m < 0 && y != null ? ' hit' : '') }, y == null ? text : wideNarrow(text, m < 0 ? W.she : m > 0 ? W.col_usual.toLowerCase() : W.same)));
 })));
}
function drawAfter() {
 const A = D.again, t = A.total; if (!t.n) return; const e = 1 - t.she / t.usual, when = d => day(T(d.day + 'T00:00:00Z'));
 $('after-sum').textContent = say(e >= 0 ? W.after_sum : W.after_sum_more, { n: num(t.n), days: num(A.days.length), share: part(t.closer / t.n), less: part(e) });
 lines($('after-chart'), { x: A.days.map(d => T(d.day + 'T00:00:00Z')), from: 0, series: [{ cls: 'usual', name: W.usual_line, v: A.days.map(d => d.usual) }, { cls: 'she', name: W.she, v: A.days.map(d => d.she) }], digits: 2, tip: i => say(W.tip_day, { day: when(A.days[i]), she: num(A.days[i].she, 3), usual: num(A.days[i].usual, 3) }) });
 $('after-table').replaceChildren(table('plain', [W.col_day, W.col_error_she, W.col_error_usual, W.col_answers], A.days.map(d => el('tr', {}, el('th', { scope: 'row' }, when(d)), el('td', {}, num(d.she, 3)), el('td', {}, num(d.usual, 3)), el('td', {}, num(d.n))))));
}

/* ---------- food ---------- */
function drawFood() {
 const F = D.food, v = [F.start, F.eaten, F.living, F.paid, F.have], most = F.start + Math.max(0, F.eaten), left = [0, F.start, most - F.living, F.have, 0], b = day(T(D.born));
 $('food-big').textContent = say(W.food_big, { have: num(F.have), eaten: num(F.eaten), paid: num(F.paid), date: b });
 $('food-note').textContent = W.sum_note;
 $('food-sum').replaceChildren(el('table', { class: 'flow' }, el('tbody', {}, ...W.sum.map((name, i) => el('tr', {}, el('th', { scope: 'row' }, name), el('td', {}, el('div', { class: 'lane' }, el('i', { class: i === 2 || i === 3 ? 'out' : null, '--a': at(left[i] / most), '--w': at(v[i] / most) }))), el('td', { class: 'n' }, (i === 1 ? '+' : i === 2 || i === 3 ? '−' : '') + num(v[i])))))));
 const have = F.line.map(r => r[1]);
 lines($('food-line'), { x: F.line.map(r => T(r[0])), from: Math.floor((Math.min(...have) - 10) / 20) * 20, series: [{ cls: 'food', name: '', v: have }], digits: 0, tip: i => say(W.tip_food, { time: stamp(T(F.line[i][0])), food: num(have[i]) }) });
 $('food-table').replaceChildren(table('plain', [W.col_when, W.col_food], F.line.map(r => el('tr', {}, el('th', { scope: 'row' }, stamp(T(r[0]))), el('td', {}, num(r[1], 1)))).reverse()));
 $('food-cities').replaceChildren(...[...D.cities].sort((a, b) => b.food - a.food).map(c => el('div', { class: 'jar' }, el('span', {}, town(c.name)), el('div', { 'aria-hidden': 'true' }, el('i', { '--w': at(c.food / F.full) })), el('b', {}, num(c.food, 1)))));
}

/* ---------- ideas ---------- */
function drawIdeas() {
 const M = D.mind; $('mind').textContent = say(W.mind, { date: day(T(D.born)), first: num(M.first), thoughts: num(M.thoughts), looks: num(M.remembers) });
 $('ideas-count').textContent = say(W.ideas_count, { n: num(M.each[ideasAsk]) });
 const curves = M.learned[ideasAsk], top = Math.max(.1, ...curves.flatMap(c => c.line.map(p => Math.abs(p[1]))));
 $('ideas').replaceChildren(...curves.map(c => {
  const kind = W.kinds[c.kind], title = c.ago == null ? kind : c.less == null ? say(W.reading, { kind, when: W.ago[c.ago] }) : say(W.change, { kind, now: W.ago[c.ago], then: W.ago[c.less] });
  const box = el('div', { class: 'chart' }), fig = el('div', { class: 'idea' }, el('h4', {}, title), box); requestAnimationFrame(() => steps(box, c, top, W.units[c.kind])); return fig;
 }));
}

/* ---------- charts ---------- */
const drawn = new Map(), watch = new ResizeObserver(list => { for (const { target, contentRect: r } of list) { const d = drawn.get(target); if (d && r.width && Math.abs(d.w - r.width) > 1) { d.w = r.width; d.draw(r.width) } } });
function chart(box, draw) { const w = box.clientWidth; drawn.forEach((_, b) => { if (!b.isConnected) { watch.unobserve(b); drawn.delete(b) } }); drawn.set(box, { w, draw }); watch.observe(box); if (w) draw(w) }
function lines(box, { x, from, series, digits: dg, tip: text }) {
 chart(box, w => {
  const h = 230, l = 40, r = series.some(s => s.name) ? 124 : 16, t = 12, b = 30, all = series.flatMap(s => s.v), span = Math.max(...all) - from, step = [.01, .02, .05, .1, .2, .5, 1, 2, 5, 10, 20, 50, 100, 200].find(s => span / s <= 5) || 500, to = Math.ceil(Math.max(...all) / step + .2) * step;
  const X = i => l + (w - l - r) * i / Math.max(1, x.length - 1), Y = v => h - b - (h - b - t) * (v - from) / (to - from), g = svg('svg', { viewBox: `0 0 ${w} ${h}`, height: h, 'aria-hidden': 'true' });
  for (let v = from; v <= to + 1e-9; v += step) g.append(svg('path', { class: 'grid', d: `M${l},${Y(v)}H${w - r}` }), svg('text', { x: l - 8, y: Y(v) + 4, 'text-anchor': 'end' }, num(v, dg)));
  const dates = x.map((d, i) => i).filter(i => !x[i].getUTCHours()), every = Math.max(1, Math.ceil(dates.length / Math.max(2, Math.floor((w - l - r) / 74))));
  dates.filter((_, k) => k % every === 0).forEach(i => g.append(svg('text', { x: X(i), y: h - 8, 'text-anchor': 'middle' }, x[i].toLocaleDateString(place, { day: 'numeric', month: 'short', timeZone: 'UTC' }))));
  const ends = series.map(s => Y(s.v.at(-1))); if (ends.length === 2 && Math.abs(ends[0] - ends[1]) < 18) { const m = (ends[0] + ends[1]) / 2, up = ends[0] <= ends[1] ? -9 : 9; ends[0] = m + up; ends[1] = m - up }
  series.forEach((s, k) => { g.append(svg('path', { class: 'l-' + s.cls, d: s.v.map((v, i) => `${i ? 'L' : 'M'}${X(i).toFixed(1)},${Y(v).toFixed(1)}`).join('') })); if (s.name) g.append(svg('text', { class: 'name', x: w - r + 12, y: ends[k] + 4 }, s.name)) });
  const cur = svg('g', { visibility: 'hidden' }, svg('path', { class: 'cur' }), ...series.map(s => svg('circle', { class: 'pt ' + s.cls, r: 5 }))); g.append(cur);
  g.addEventListener('pointermove', e => { const q = g.getBoundingClientRect(), i = Math.max(0, Math.min(x.length - 1, Math.round((e.clientX - q.left - l) / (w - l - r) * (x.length - 1)))); cur.setAttribute('visibility', 'visible'); cur.firstChild.setAttribute('d', `M${X(i)},${t}V${h - b}`); series.forEach((s, k) => { const c = cur.children[k + 1]; c.setAttribute('cx', X(i)); c.setAttribute('cy', Y(s.v[i])) }); showTip(text(i), e.clientX, e.clientY) });
  g.addEventListener('pointerleave', () => { cur.setAttribute('visibility', 'hidden'); hideTip() });
  box.replaceChildren(g);
 });
}
function steps(box, c, top, unitName) {
 chart(box, w => {
  const h = 190, l = 8, r = 8, t = 22, b = 26, lo = c.line[0][0], hi = c.to, X = v => l + (w - l - r) * (v - lo) / (hi - lo || 1), Y = v => t + (h - t - b) * (.5 - v / top / 2), d1 = hi - lo > 8 ? 0 : 1;
  const g = svg('svg', { viewBox: `0 0 ${w} ${h}`, height: h, 'aria-hidden': 'true' }), ends = [...c.line.slice(1).map(p => p[0]), hi], u = unitName ? ' ' + unitName : '';
  g.append(svg('path', { class: 'grid', d: `M${l},${Y(0)}H${w - r}` }), svg('text', { x: l, y: 12 }, '↑ ' + W.up), svg('text', { x: l, y: h - b + 2 }, '↓ ' + W.down), svg('text', { x: l, y: h - 4 }, num(lo, d1) + u), svg('text', { x: w - r, y: h - 4, 'text-anchor': 'end' }, num(hi, d1) + u));
  g.append(svg('path', { class: 'l-she', d: c.line.map(([v, s], i) => `${i ? 'V' : `M${X(v).toFixed(1)},`}${Y(s).toFixed(1)}H${X(ends[i]).toFixed(1)}`).join('') }));
  g.addEventListener('pointermove', e => { const q = g.getBoundingClientRect(), v = lo + (e.clientX - q.left - l) / (w - l - r) * (hi - lo); let i = c.line.findLastIndex(p => p[0] <= v); if (i < 0) i = 0; showTip(say(W.idea_tip, { from: num(c.line[i][0], d1), to: num(ends[i], d1) + u, shift: (c.line[i][1] > 0 ? '+' : '−') + num(Math.abs(c.line[i][1]) * 100) }), e.clientX, e.clientY) });
  g.addEventListener('pointerleave', hideTip); box.replaceChildren(g);
 });
}

/* ---------- everything that depends on the file ---------- */
function drawAll() {
 document.querySelectorAll('[data-needs=live]').forEach(e => { e.hidden = false });
 map = drawMap($('map'), W, D.cities, town, choose);
 options($('town-pick'), D.cities.map(c => town(c.name)), city ?? 0);
 if (city != null && D.cities[city]) { drawNow(); drawTown() } else city = null;
 drawTable(); drawBefore();
 freshLedger(); const L = D.said.looks; $('ledger-look').replaceChildren(...L.map((k, i) => el('option', { value: i }, stamp(T(k.look)))).reverse()); $('ledger-look').value = ledgerLook; drawLedger();
 drawAfter(); drawFood(); drawIdeas();
}

$('asks').append(...W.asks.map((name, a) => { const i = el('input', { type: 'radio', name: 'ask', value: a }); i.onchange = () => { ask = a; drawNow() }; return el('label', {}, i, el('span', {}, name)) }));
options($('ledger-ask'), W.asks, 0); options($('ideas-ask'), W.asks, 0);
$('town-pick').onchange = e => choose(+e.target.value);
$('ledger-look').onchange = e => { ledgerLook = +e.target.value; drawLedger() };
$('ledger-ask').onchange = e => { ledgerAsk = +e.target.value; drawLedger() };
$('ideas-ask').onchange = e => { ideasAsk = +e.target.value; drawIdeas() };
read();
setInterval(() => { if (document.hidden) return; if (Date.now() - readAt >= AGAIN) read(); else drawTop() }, 30e3);
document.addEventListener('visibilitychange', () => { if (!document.hidden && Date.now() - readAt >= AGAIN) read(); else if (!document.hidden) drawTop() });

/* ---------- appearance, copying, language ---------- */
const scheme = document.querySelector('meta[name="color-scheme"]'), kept = () => { try { return localStorage.getItem('color-scheme') || '' } catch { return '' } };
const radios = document.querySelectorAll('input[name=theme]'), showScheme = v => { scheme.content = v || 'light dark'; radios.forEach(r => { r.checked = r.value === v }) };
radios.forEach(r => { r.onchange = () => { try { r.value ? localStorage.setItem('color-scheme', r.value) : localStorage.removeItem('color-scheme') } catch { /* kept for this visit only */ } showScheme(r.value) } });
showScheme(kept()); addEventListener('storage', () => showScheme(kept()));
document.querySelectorAll('.copy').forEach(b => { const name = b.textContent; b.onclick = async () => { try { await navigator.clipboard.writeText(b.parentElement.querySelector('code').textContent); b.textContent = b.dataset.done } catch { getSelection().selectAllChildren(b.parentElement.querySelector('code')) } setTimeout(() => { b.textContent = name }, 2000) } });
const other = document.querySelector('.lang'); other.addEventListener('click', () => { other.hash = location.hash });

/* ---------- the 3D part is loaded only when it is near ---------- */
let life = null;
const openLife = chapter => { life ??= import('./life.js').then(m => m.start({ root, lang, words: W })); if (chapter) life.then(v => v?.go(chapter - 1)) };
new IntersectionObserver((list, me) => { if (list.some(e => e.isIntersecting)) { me.disconnect(); openLife() } }, { rootMargin: '700px' }).observe($('stage'));
// Links to the old page were #1 to #13, one for each chapter of the 3D story.
const byHash = () => { const n = +location.hash.slice(1); if (Number.isInteger(n) && n >= 1 && n <= 13) { $('stage').scrollIntoView({ behavior: 'instant' }); openLife(n) } };
addEventListener('hashchange', byHash); byHash();
