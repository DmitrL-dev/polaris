// The ideas of people that live in her: read from ideas.json, shown as small universes on the threads and as a list, with the last contest and the time to the next.
import { $, W, el, say, num, days, some, long, date, sentence, root, town } from './words.js';
import { get, HOUR, T, on } from './data.js';
import { parse } from './idea.js';
const LETTER = 'https://github.com/DmitrL-dev/polaris-live/issues/', LIGHT = [1, .86, .55], CHILD = [.62, .82, 1], good = d => d?.v === 1 && Array.isArray(d.living);

export function createIdeas({ her, stage, D, go }) {
  let data = null, bad = false, all = [];
  /* An entry that this page cannot read is left out of the picture instead of being guessed. */
  const known = e => { const ask = typeof e.ask === 'string' ? D.asks.indexOf(e.ask) : e.ask, when = (e.when || []).map(parse), n = String(e.n); return /^\d+(\.\d+)*$/.test(n) && ask >= 0 && ask < 8 && D.names[e.city] && when.length && when.every(Boolean) ? { ...e, n, ask, when, root: n.split('.')[0] } : null };
  async function read() {
    try { data = await get(root, 'ideas.json', good); bad = false } catch { bad = !data }
    const by = new Map(), order = n => n.split('.').map(Number); for (const e of (data?.living || []).map(known).filter(Boolean).sort((a, b) => { const x = order(a.n), y = order(b.n); return x[0] - y[0] || (x[1] || 0) - (y[1] || 0) })) by.set(e.root, [...(by.get(e.root) || []), e]);
    all = [...by].map(([n, list]) => ({ n, first: list.find(e => e.n === n) || list[0], list })); marks(); show(); stage.stir();
  }

  /* ---------- in the scene: a light on the thread between its city and her star, and round it what has grown from it ---------- */
  let names = []; function marks() { names.forEach(e => e.remove()); names = all.map(u => { const e = el('span', { class: 'idea off', 'aria-hidden': 'true' }, say(W.i_letter, { n: u.n })); $('names').append(e); return e }) }
  stage.add({ order: 8, frame(f) {
    const seat = {}, moment = stage.clock(), quiet = f.lamp * (1 - her.hush * .92);
    all.forEach((u, i) => { const c = u.first.city; if (!her.ground[c] || T(u.first.since) > moment) return; const light = quiet * (c === her.city ? 1 : 1 - her.open * .85), j = seat[c] = (seat[c] ?? -1) + 1, p = her.thread(c, .26 + .11 * j), { right: R, up: U } = f.camera, press = () => setTimeout(open, 0, u.n);      // after the tap is over, or the same tap would count as one outside the panel and close it
      f.sparks.add({ at: p, color: LIGHT.map(x => x * light), size: .024 }); f.sparks.add({ at: p, color: LIGHT.map(x => x * light * .55), size: .017, ring: 1 });
      u.list.forEach((e, k) => { if (e === u.first || T(e.since) > moment) return; const a = k * 2.399963, r = .015 + .0062 * Math.sqrt(k); f.sparks.add({ at: p.map((x, m) => x + (R[m] * Math.cos(a) + U[m] * Math.sin(a)) * r), color: CHILD.map(x => x * light * .95), size: .009 }) });
      f.touch({ at: p, size: 14, press }); if (f.place === 'planet') f.label(names[i], { at: p, dx: 12, ax: 0, rank: 60, light: 1 - her.open - her.hush }) });
    return false } });

  /* ---------- the list ---------- */
  const said = e => sentence(D.names[e.city], e.ask, e.more, e.when), link = n => el('a', { href: LETTER + n, target: '_blank', rel: 'noopener noreferrer' }, say(W.i_letter, { n })), p = (cls, ...k) => el('p', cls ? { class: cls } : {}, ...k);
  const nine = e => say(W.i_nine, { a: days(e.promise) }) + ' ' + say(e.fed < -.04 ? W.i_took : W.i_since, { date: date(T(e.since)), b: some(Math.abs(e.fed)) });
  function show() {
    const out = [];
    if (bad) out.push(p('big', W.i_bad));
    else if (data) {
      if (!all.length) { const b = el('button', { type: 'button', class: 'main' }, $('start').textContent); b.onclick = () => { $('ideas').close(); go('teach') }; out.push(p('big', W.i_none), b) }
      for (const u of all) { const kids = u.list.filter(e => e !== u.first), a = el('article', { id: 'u' + u.n, tabindex: -1 }, p('big', said(u.first)), p('', W.i_from + ' ', link(u.n), '. ', nine(u.first)));
        if (kids.length) a.append(el('details', kids.length < 4 ? { open: '' } : {}, el('summary', {}, `${W.i_grew}: ${num(kids.length)}`), el('ul', {}, ...kids.map(e => el('li', {}, said(e), ' ', el('span', { class: 'small' }, nine(e))))))); out.push(a) }
      if (all.length) { if (data.with != null && data.without != null) out.push(p('', say(W.i_total, { a: num(data.with), b: num(data.without) }))); out.push(p('small', W.i_grew_note)) }
      const l = data.last, next = T(D.now.look) + D.every * HOUR - Date.now(), box = el('section', { class: 'contest' }, p('big', next > 6e4 ? say(W.i_next, { t: long(next) }) : W.i_soon));
      if (!l) box.append(p('', W.i_no_last)); else { box.append(p('', say(W.i_last, { date: date(T(l.look)), n: num(l.came) }), ' ', l.won ? say(W.i_won, { n: l.won }) : l.came ? W.i_nowin : '')); if (l.fell?.length) box.append(el('ul', {}, ...l.fell.map(x => el('li', {}, /^\d+$/.test(x.n) ? link(x.n) : String(x.n), ': ', W.i_why[x.why] || x.why)))), box.append(p('small', W.i_fell)) }
      out.push(box);
    }
    out.push(p('small', say(W.i_own, { n: num(D.now.mind.thoughts) }))); $('i-all').replaceChildren(...out);
  }
  function open(n) { show(); $('ideas').showModal(); const u = n && $('u' + n); if (u) { u.scrollIntoView({ block: 'start' }); u.focus() } }
  return { read, open, show, get all() { return all } };
}
