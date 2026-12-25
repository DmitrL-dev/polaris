// The workshop: a person builds one idea about one city and sees at once what it would have been worth to her in the year 2025.
// The controls are ordinary ones. The year stands in the scene as a ring of 1,460 lights: January at the top, clockwise, four looks a day from the night inside to the evening outside.
import { $, W, el, say, num, days, many, inside, relation, mark, unit, kindOf, sentence, narrow, root } from './words.js';
import { load, plain, trial, worst, scale, title, tenth, KINDS, AGO, DAY } from './idea.js';
import { on } from './data.js';
import { span } from './stage/stage.js';
const NEW = 'https://github.com/DmitrL-dev/polaris-live/issues/new', OUT = .23, STEP = .0155, GOLD = [1, .66, .20], VIOLET = [.56, .38, 1], ICE = [.62, .76, .95], DUST = [.13, .18, .30], SIZES = CSS.supports('field-sizing', 'content');

export function createWorkshop({ her, stage, D, go }) {
  let city = -1, Y = null, idea, own = false, busyWith = 0, S = null, at = 0, active = 0, result = null, view = null, ready = false, sent = false, sweep = 1, swept = -1, hear = 0, parts = [];
  const lights = { now: null, next: null }, months = Array.from({ length: 12 }, (_, m) => { const e = el('span', { class: 'off' }, new Date(Date.UTC(2025, m, 15)).toLocaleDateString(document.documentElement.lang, { month: 'short', timeZone: 'UTC' }).replace('.', '')); $('ring').append(e); return e }), store = {};
  const full = () => idea.ask >= 0 && idea.when.length > 0;

  /* ---------- the sentence ---------- */
  const pick = (id, name, list, value, change) => {
    const s = el('select', { 'aria-label': name, 'data-id': id }, ...list.map(([v, t]) => el('option', v === '' ? { value: v, disabled: '', hidden: '' } : { value: v }, t))), t = el('span', { 'aria-hidden': 'true' }), p = el('span', { class: 'pick' }, t, s);
    const show = () => { t.textContent = s.selectedOptions[0]?.textContent ?? ''; p.classList.toggle('blank', s.value === '') }; s.value = value; show(); s.onchange = () => { show(); change(s.value) };
    p.put = (texts, v) => { texts?.forEach((x, i) => s.options[i].textContent = x); s.value = v; show() }; return p;
  };
  const HOW = [['now', true], ['now', false], ['change', true], ['change', false], ['ago', true], ['ago', false]], hows = c => typeof c.kind === 'string' ? HOW.slice(0, 2) : HOW;
  const relTexts = c => hows(c).map(([how, more]) => relation(how === c.how && more === c.more ? c : { ...c, how, more, cut: more ? 1 : -1 }));
  function line() {
    const had = document.activeElement?.dataset?.id, A = W.aria, F = W.frame, out = [F[0], pick('city', A.city, D.names.map((n, i) => [i, inside(n)]), city, v => go('teach', +v)), F[1]];
    parts = []; const many2 = idea.when.length > 1;
    (idea.when.length ? idea.when : [null]).forEach((c, i) => {
      const box = el('span', { class: 'cond' }), p = {}; if (i) out.push(W.and); p.kind = pick('kind' + i, A.kind, [...(c ? [] : [['', W.pick_kind]]), ...W.kinds.map((k, j) => [j, k.name]), ['hour', W.hour_is.name], ['day', W.day_is.name]], c ? c.kind : '', v => setKind(i, v)); box.append(p.kind);
      if (c) {
        p.rel = pick('rel' + i, A.rel, hows(c).map(([h, m]) => [h + (m ? '>' : '<'), '']), c.how + (c.more ? '>' : '<'), v => setHow(i, v)); box.append(' ', p.rel, ' ');
        if (typeof c.kind === 'string') { p.num = el('button', { type: 'button', class: 'num', 'data-id': 'num' + i, 'aria-label': A.num }); p.num.onclick = () => { focusOn(i); $('t-mark').focus() } }
        else { p.num = el('input', { class: 'num', inputmode: 'decimal', autocomplete: 'off', maxlength: 7, 'data-id': 'num' + i, 'aria-label': A.num + ', ' + unit(c) }); p.num.oninput = () => { const v = parseFloat(p.num.value.replace(',', '.').replace('−', '-')); if (Number.isFinite(v)) { c.cut = tenth(c.how === 'change' && v >= 0 && (c.cut < 0 || !c.cut && !c.more) ? -v : v); update('typed') } }; p.num.onblur = () => show() }
        p.unit = el('span', {}, unit(c)); box.append(el('span', { class: 'keep' }, p.num, p.unit)); box.onfocusin = () => focusOn(i); box.onpointerdown = () => focusOn(i);
        if (c.how !== 'now') { p.h = pick('h' + i, A.hours, AGO.map(h => [h, (c.how === 'ago' ? W.ago_h : W.over_h)[h]]), c.h, v => { c.h = +v; fresh(i) }); box.append(' ', p.h) }
        if (many2) { const x = el('button', { type: 'button', class: 'drop', 'aria-label': A.drop, title: A.drop }, '×'); x.onclick = () => { idea.when.splice(i, 1); active = 0; line(); fresh(0, true) }; box.append(x) }
      }
      if (c && many2 && i === idea.when.length - 1 || !c) box.append(','); out.push(box); parts.push(p);
    });
    if (idea.when.length === 1) { const b = el('button', { type: 'button', class: 'also', 'data-id': 'and', 'aria-label': A.and, title: A.and }, W.t_and); b.onclick = () => { idea.when.push({ kind: idea.when[0].kind === 7 ? 0 : 7, how: 'now', h: 0, more: true, cut: 0 }); line(); fresh(1); parts[1].kind.querySelector('select').focus() }; out.push(' ', el('span', { class: 'keep' }, b, ',')) }
    out.push(' ', pick('event', A.event, [...(idea.ask < 0 ? [['', W.pick_event]] : []), ...W.events.map((e, i) => [i, e])], idea.ask < 0 ? '' : idea.ask, v => { idea.ask = +v; own = false; line(); fresh(active) }), F[2], pick('way', A.way, [[1, W.way[0]], [0, W.way[1]]], idea.more ? 1 : 0, v => { idea.more = v === '1'; own = true; update() }), F[3]);
    $('t-line').replaceChildren(...out); if (had) $('t-line').querySelector(`[data-id="${had}"]`)?.focus({ preventScroll: true }); words();
  }
  /* The texts that follow the mark, without touching the control in hand. */
  function words() {
    idea.when.forEach((c, i) => { const p = parts[i]; if (!p?.rel) return; p.rel.put(relTexts(c), c.how + (c.more ? '>' : '<')); const m = mark(c); if (p.num.tagName === 'BUTTON') p.num.textContent = m; else { if (document.activeElement !== p.num) p.num.value = m; if (!SIZES) p.num.style.width = Math.max(2, p.num.value.length + .6) + 'ch' } p.kind.parentNode.classList.toggle('on', i === active && idea.when.length > 1) });
    const w = $('t-line').querySelector('[data-id=way]'); if (w) { w.value = idea.more ? 1 : 0; const t = w.previousSibling, x = idea.more ? W.way[0] : W.way[1]; t.textContent = x }
  }
  function setKind(i, v) { const kind = isNaN(v) ? v : +v, c = idea.when[i]; if (!c) idea.when.push({ kind, how: 'now', h: 0, more: true, cut: 0 }); else { c.kind = kind; if (typeof kind === 'string') { c.how = 'now'; c.h = 0 } } active = i; own = false; line(); fresh(i) }
  function setHow(i, v) { const c = idea.when[i], how = v.slice(0, -1), more = v.at(-1) === '>', same = c.how === how; c.how = how; c.more = more; c.h = how === 'now' ? 0 : c.h || 24; if (same && S && active === i) { c.cut = S.cuts[at][more ? 0 : 1]; own = false; line(); update() } else { own = false; line(); fresh(i) } }
  function focusOn(i) { if (i === active || !idea.when[i]) return; active = i; tune(); words() }

  /* ---------- the slider with what she missed along it ---------- */
  function tune() {
    const c = idea.when[active]; S = c && Y ? scale(Y, c, idea.ask, idea.when[1 - active]) : null; $('t-tune').hidden = !S; if (!S) return;
    const r = $('t-mark'); r.max = S.cuts.length - 1; near(c); r.setAttribute('aria-label', W.aria.num); $('t-hint').textContent = kindOf(c).hint || ''; for (const i of ['t-up', 't-down']) $(i).style.visibility = S.bars.length ? '' : 'hidden'; bars();
  }
  const near = c => { let b = 0, d = 1e9; S.cuts.forEach((x, i) => { const e = Math.abs(x[c.more ? 0 : 1] - c.cut); if (e < d) { d = e; b = i } }); at = b; $('t-mark').value = b };
  function bars() {
    const c = idea.when[active], box = $('t-bars'), w = box.clientWidth || 400, h = box.clientHeight || 70, cells = S.cuts.length + 1, edge = Math.max(11, w / cells), x = j => j <= 0 ? 0 : j >= cells ? w : cells === 2 ? w / 2 : edge + (j - 1) / (cells - 2) * (w - 2 * edge), top = Math.max(.2, ...S.bars.map(b => Math.abs(b.v))), cut = x(at + 1);
    $('t-mark').style.marginInline = `${edge - 11}px`; $('t-mark').style.width = `${w - 2 * edge + 22}px`; $('t-mark').setAttribute('aria-valuetext', mark(c) + unit(c));
    box.setAttribute('viewBox', `0 0 ${w} ${h}`); const g = (cls, a, b, y, z) => b - a > .5 ? `<rect class="${cls}" x="${a.toFixed(1)}" y="${y.toFixed(1)}" width="${(b - a).toFixed(1)}" height="${z.toFixed(1)}"/>` : '';
    box.innerHTML = `<rect class="held" x="${c.more ? cut : 0}" y="0" width="${c.more ? w - cut : cut}" height="${h}"/>` + S.bars.map(b => { const l = x(b.from) + .75, r = x(b.to) - .75, z = Math.max(1, Math.abs(b.v) / top * (h / 2 - 2)), y = b.v > 0 ? h / 2 - z : h / 2, m = Math.min(r, Math.max(l, cut)); return g(c.more ? 'out' : 'in', l, m, y, z) + g(c.more ? 'in' : 'out', m, r, y, z) }).join('') + `<path d="M0 ${h / 2}H${w}"/><path class="cut" d="M${cut} 0V${h}"/>`;
  }
  $('t-mark').oninput = () => { const c = idea.when[active]; at = +$('t-mark').value; c.cut = S.cuts[at][c.more ? 0 : 1]; update('drag') }; $('t-mark').onchange = () => run();
  function fresh(i, keep) { active = i; const c = idea.when[i]; if (c && Y && !keep) { const s = scale(Y, c, -1); if (s) { const p = s.cuts[Math.min(s.cuts.length - 1, Math.floor(s.cuts.length * (c.more ? .75 : .25)))]; c.cut = p[c.more ? 0 : 1] } } tune(); update() }

  /* ---------- the trial ---------- */
  function update(by) {
    if (!Y) return; const c = idea.when[active]; if (by === 'typed' && S) near(c);
    result = null; if (idea.when.length) { result = trial(Y, { ...idea, ask: Math.max(0, idea.ask) }); if (idea.ask >= 0 && !own && result.n) { idea.more = result.w > 0; result.right = true } }
    view = full() ? null : plain(Y, idea.ask); words(); if (S && c) bars(); paint(); show(); if (by === 'drag') { sweep = 1; settle() } else run();
  }
  const run = () => { sweep = stage.calm || !lights.now ? 1 : 0; if (sweep === 1) settle(); stage.stir() };
  function settle() { lights.now = lights.next?.slice() }
  /* What every light of the ring should be: red, green, blue, size. */
  function paint() {
    const a = new Float32Array(Y.n * 4), put = (k, c, s, z) => { a[k * 4] = c[0] * s; a[k * 4 + 1] = c[1] * s; a[k * 4 + 2] = c[2] * s; a[k * 4 + 3] = z }, g = view ? view.gain : result.gain; let most = 0; for (const x of g) most = Math.max(most, Math.abs(x)); most ||= 1;
    for (let k = 0; k < Y.n; k++) { const e = Math.sqrt(Math.abs(g[k]) / most);
      if (view && !idea.when.length) g[k] ? put(k, g[k] > 0 ? GOLD : VIOLET, .26 + .5 * e, .0058 + .004 * e) : put(k, DUST, 1, .005);
      else if (!result.on[k]) put(k, DUST, .8, .005); else if (view || !result.right || !g[k]) put(k, ICE, .5, .0068); else put(k, g[k] > 0 ? GOLD : VIOLET, .80 + .35 * e, .0078 + .0048 * e) }
    lights.next = a; const sum = new Float64Array(Y.n); let s = 0; for (let k = 0; k < Y.n; k++) sum[k] = s += view && idea.when.length || !view && !result.right ? 0 : g[k]; lights.sum = sum; if (stage.flat) flat();
  }
  function flat() { const c = $('t-flat'), g = c.getContext('2d'), a = lights.next; g.clearRect(0, 0, 365, 4); for (let k = 0; k < Y.n; k++) { g.fillStyle = `rgb(${[0, 1, 2].map(i => Math.min(255, 330 * a[k * 4 + i])).join()})`; g.fillRect(k >> 2, k & 3, 1, 1) } }

  /* ---------- what it says about it ---------- */
  function show() {
    const what = idea.ask >= 0 ? W.events[idea.ask] : '', r = result, cent = x => num(x * 100), lead = $('t-lead'), more = $('t-more'), d = full() && r.right ? r.food / DAY : 0; let a = '', b = '', turn = false, give = false;
    if (!idea.when.length && idea.ask < 0) { const f = view.food / DAY; a = say(f < 365 ? W.t_year : W.t_year_full, { city: W.cities[Y.name] || Y.name, days: days(view.food), where: W.t_where[stage.flat ? 1 : 0] }) }
    else if (!idea.when.length) a = say(W.t_ask, { what: W.t_ask[0] === '{' ? what[0].toUpperCase() + what.slice(1) : what, n: cent(view.wrong) });
    else if (!r.held) a = W.t_never;
    else { a = say(W.t_held, { n: num(r.held), all: num(Y.n) }); if (idea.ask < 0) b = W.t_ask_you; else { a += ' ' + say(W.t_said, { e: cent(r.thought), c: cent(r.came) }); give = r.right && r.n > 0; if (!r.right) { b = W.t_wrong; turn = true } else { b = Math.abs(d) < .05 ? W.t_same : (d < 0 ? W.t_loss : '') + (d < 0 ? ' ' : '') + say(W.t_months, { a: r.fed, b: r.cost }); if (r.held < 7) b = W.t_rare } } }
    if (stage.flat && give) b = (Math.abs(d) >= .05 ? say(d > 0 ? W.t_told_plus : W.t_told_minus, { days: days(Math.abs(r.food)) }) + ' ' : '') + b + ' ' + W.t_strip;
    lead.textContent = a; more.textContent = b; $('t-turn').hidden = !turn; $('t-turn').textContent = W.t_turn; $('t-worst').hidden = idea.ask >= 0 || idea.when.length > 0;
    const t = $('t-track'); t.hidden = !(full() && r.n); if (!t.hidden) for (const [i, v, w] of [['t-said', r.thought, W.t_she], ['t-came', r.came, W.t_came]]) { $(i).style.left = `${v * 100}%`; $(i).firstChild.textContent = w; $(i).classList.toggle('end', v > .5) }
    $('t-give').hidden = !give; $('t-trial').hidden = full(); ready = give; $('t-go').hidden = !give || sent; if (give) { const s = sentence(D.names[city], idea.ask, idea.more, idea.when); $('t-send').href = NEW + '?title=' + encodeURIComponent(title({ ...idea, city }, D)) + '&body=' + encodeURIComponent(say(W.letter, { sentence: s })) } else $('t-send').removeAttribute('href');
    clearTimeout(hear); hear = setTimeout(() => { $('t-told').textContent = full() ? [sentence(D.names[city], idea.ask, idea.more, idea.when), a, give && !stage.flat && Math.abs(d) >= .05 ? say(d > 0 ? W.t_told_plus : W.t_told_minus, { days: days(Math.abs(r.food)) }) : '', b].join(' ') : a + ' ' + b }, 800); swept = -1;
  }
  $('t-go').onclick = () => { $('t-give').scrollIntoView({ block: 'end', behavior: stage.calm ? 'auto' : 'smooth' }); $('t-send').focus({ preventScroll: true }) };
  $('t-turn').onclick = () => { idea.more = !idea.more; own = true; update(); parts[0]?.kind.querySelector('select').focus({ preventScroll: true }) };
  $('t-worst').onclick = () => { idea.ask = worst(Y).ask; line(); fresh(0); parts[0].kind.querySelector('select').focus({ preventScroll: true }) };

  /* ---------- the ring in the scene ---------- */
  const middle = () => { const t = her.top(city), l = Math.hypot(...t); return t.map(x => x * (l + OUT + .07) / l) };
  stage.place('teach', { turn: { az: .25, el: .12 }, camera: () => { const s = narrow(), W1 = innerWidth, H1 = innerHeight, r = s ? Math.min(W1 * .405, H1 * .18) : Math.min(W1 * .205, H1 * .335), fov = .7, x = s ? .5 : .715, y = s ? (92 + r * 1.12) / H1 : .455; return { at: middle(), el: .16, d: OUT * H1 / (2 * Math.tan(fov / 2)) / r, fov, ox: 2 * x - 1, oy: 1 - 2 * y } } });
  const ring = { frame(f) {
    if (city < 0 || !Y || !lights.now || her.hush < .02) return false; const C = middle(), { right: R, up: U } = f.camera, on = span(her.hush, .25, 1) * f.lamp ** .3, a = lights.now, b = lights.next, n = Y.n; let busy = false;
    if (sweep < 1) { sweep = Math.min(1, sweep + f.dt / 1.15); busy = true; for (let k = 0, m = Math.floor(sweep * n); k < m; k++) for (let i = k * 4; i < k * 4 + 4; i++) a[i] += (b[i] - a[i]) * Math.min(1, f.dt * 9); if (sweep === 1) lights.left = 40 } else if (lights.left > 0) { lights.left--; busy = true; for (let i = 0; i < a.length; i++) a[i] += (b[i] - a[i]) * .16; if (!lights.left) settle() }
    for (let k = 0; k < n; k++) { const t = k / n * 2 * Math.PI, r = OUT - STEP * (3 - Y.rank[k]), x = Math.sin(t) * r, y = Math.cos(t) * r, i = k * 4; f.sparks.add({ at: [C[0] + R[0] * x + U[0] * y, C[1] + R[1] * x + U[1] * y, C[2] + R[2] * x + U[2] * y], color: [a[i] * on, a[i + 1] * on, a[i + 2] * on], size: a[i + 3] * (f.narrow ? 1.25 : 1) }) }
    if (sweep < 1) { const t = sweep * 2 * Math.PI, d = [Math.sin(t), Math.cos(t)], p = r => C.map((c, i) => c + (R[i] * d[0] + U[i] * d[1]) * r); f.beams.add({ from: p(OUT - 3.8 * STEP), to: p(OUT + .8 * STEP), color: ICE.map(x => x * on), width: 5, solid: 1 }) }
    months.forEach((e, m) => { const t = (m + .5) / 12 * 2 * Math.PI, r = OUT + (f.narrow ? .026 : .022); f.label(e, { at: C.map((c, i) => c + (R[i] * Math.sin(t) + U[i] * Math.cos(t)) * r), rank: 300, free: true, light: on * .75 }) });
    const k = Math.min(n - 1, Math.floor(sweep * n)); if (k !== swept) { swept = k; worth(lights.sum[k]) } f.label($('worth'), { at: C, rank: 400, free: true, light: on }); return busy } };
  function worth(food) { const w = $('worth'), idle = view && idea.when.length > 0, d = food / DAY, sure = full(); w.className = sure && result.right ? d < -.05 ? 'less' : d > .05 ? 'more' : 'none' : idle || sure ? 'none' : 'year'; const b = idle ? '?' : sure && (!result.right || Math.abs(d) < .05) ? W.t_none : days(food, sure); if (w._t !== b) { w._t = b; w.replaceChildren(el('b', {}, b), ...(idle || sure && b === W.t_none ? [] : [el('span', {}, W.t_got)])); w._w = w._h = undefined } }
  stage.add({ order: 7, ...ring });

  /* ---------- coming and going ---------- */
  async function open(c, start) {
    const turn = ++busyWith; if (c !== city || !idea) { city = c; Y = null; S = null; result = view = null; lights.now = lights.next = null; idea = { ask: idea?.ask ?? -1, more: idea?.more ?? true, when: idea?.when || [] }; active = 0 } if (start) { idea = { ask: -1, more: true, when: [] }; own = false }
    line(); $('t-tune').hidden = $('t-give').hidden = $('t-track').hidden = $('t-turn').hidden = $('t-worst').hidden = true; $('t-more').textContent = ''; $('t-lead').textContent = W.t_wait; $('t-flat').hidden = !stage.flat;
    try { const y = await (store[c] ??= load(root, c, D.asks).catch(e => { delete store[c]; throw e })); if (turn !== busyWith) return; Y = y } catch { if (turn === busyWith) $('t-lead').textContent = W.t_missing; return }
    if (!Y.rank) { const u = [...new Set(Y.sun)].sort((a, b) => a - b); Y.rank = Uint8Array.from(Y.sun, x => u.indexOf(x)) }
    own = false; tune(); lights.now = new Float32Array(Y.n * 4).map((_, i) => i % 4 === 3 ? .005 : DUST[i % 4]); update();
  }
  /* The shortcut in the bottom bar is there only while the real button is out of sight. */
  new IntersectionObserver(e => { sent = e.at(-1).isIntersecting; if (her.hush || stage.flat) $('t-go').hidden = !ready || sent }, { threshold: .6 }).observe($('t-send'));
  new ResizeObserver(() => { if (S && idea.when[active] && $('t-bars').clientWidth) bars() }).observe($('t-bars'));
  return { open, close() { busyWith++; clearTimeout(hear) }, get idea() { return idea }, get result() { return result }, get year() { return Y } };
}
