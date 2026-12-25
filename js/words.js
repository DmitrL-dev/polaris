// Words, numbers and dates in the language of the page, and an idea said as a sentence.
export const $ = i => document.getElementById(i), html = document.documentElement, root = html.dataset.root, lang = html.lang, W = JSON.parse($('words').textContent);
export const narrow = () => innerWidth < 760;
export const say = (s, v = {}) => s.replace(/\{(\w+)\}/g, (_, k) => v[k]), town = c => W.cities[c] || c, inside = c => W.inside[c] || town(c), local = lang === 'ru' ? 'ru-RU' : 'en-GB';
export const num = (x, d = 0, most = d) => x.toLocaleString(local, { minimumFractionDigits: d, maximumFractionDigits: most }).replace('-', '−'), signed = (x, d = 0) => (x < 0 ? '−' : '+') + num(Math.abs(x), d), pct = p => p > .995 && p < 1.01 ? '>99%' : p < .005 ? '<1%' : num(p * 100) + '%';
export const utc = t => new Date(t).toISOString().slice(11, 16), date = t => new Date(t).toLocaleDateString(local, { day: 'numeric', month: 'long', timeZone: 'UTC' }), day = t => date(t) + ', ' + utc(t) + ' UTC';
const plural = new Intl.PluralRules(lang), form = (list, n) => list.length === 1 ? list[0] : list.length === 2 ? list[n === 1 ? 0 : 1] : list[{ one: 0, few: 1, many: 2 }[plural.select(n)] ?? 1];
export const many = (list, n, d = 0, sign) => say(form(list, Math.abs(d ? +n.toFixed(d) : Math.round(n))), { n: sign ? signed(n, d) : num(n, d) });
export const long = ms => { const m = Math.max(1, Math.round(ms / 6e4)); return m < 60 ? many(W.min, m) : m < 48 * 60 ? many(W.hour, Math.floor(m / 60)) + (m < 600 && m % 60 ? ' ' + many(W.min, m % 60) : '') : many(W.day, Math.round(m / 1440)) };
export const el = (tag, attrs = {}, ...kids) => { const e = document.createElement(tag); for (const k in attrs) if (attrs[k] != null) e.setAttribute(k, attrs[k]); e.append(...kids); return e };
/* Food said as days of life: a day costs a body 0.8. */
export const days = (food, sign) => { const d = food / .8; return many(W.day, d, Math.abs(d) < 9.95 && Math.abs(d % 1) > .05 && sign ? 1 : 0, sign) };
/* The same for what an idea has brought so far, which may be little, nothing or a loss. */
export const some = food => { const d = food / .8; return Math.abs(d) < .05 ? W.i_nothing : many(W.day, d, Math.abs(d) < 9.95 && Math.abs(d % 1) > .05 ? 1 : 0) };
export const left = food => food <= 0 ? W.silent : food < .8 ? W.last_day : many(W.day, Math.max(1, Math.round(food / .8)));

/* ---------- a condition in words ---------- */
const by = (s, g) => s.replace(/\[([^\]]*)\]/g, (_, f) => { const p = f.split('|'); return p[g] ?? p[0] });
export const kindOf = c => typeof c.kind === 'string' ? W[c.kind + '_is'] : W.kinds[c.kind];
/* How the number stands to the mark. A change speaks of rising or falling, whichever the mark means. */
export function relation(c, how = c.how, more = c.more) {
  const k = kindOf(c); if (typeof c.kind === 'string') return more ? k.above : k.below;
  if (how !== 'change') return by(how === 'ago' ? W.were : W.is, k.g) + (more ? k.above || W.above : k.below || W.below);
  const up = k.up || W.up, down = k.down || W.down, not = more ? c.cut < 0 : c.cut > 0; return by(say(not ? W.not_by : W.by, { how: more !== not ? up : down }), k.g);
}
export const mark = c => { if (c.kind === 'hour') { const m = Math.round(c.cut * 60); return `${Math.floor(m / 60)}:${String(m % 60).padStart(2, '0')}` } if (c.kind === 'day') { const v = Math.max(1, Math.round(c.cut)) - 1, m = Math.min(11, Math.floor(v / 30)); return new Date(Date.UTC(2025, m, 1 + v - 30 * m)).toLocaleDateString(local, { day: 'numeric', month: 'long', timeZone: 'UTC' }) } return num(c.how === 'change' ? Math.abs(c.cut) : c.cut, 0, 1) };
export const unit = c => typeof c.kind === 'string' ? kindOf(c).unit || '' : W.kinds[c.kind].unit;
export const hours = c => c.how === 'now' || !c.h ? '' : (c.how === 'ago' ? W.ago_h : W.over_h)[c.h];
export const spell = c => [kindOf(c).name, relation(c), mark(c) + unit(c), hours(c)].filter(Boolean).join(' ');
export const sentence = (city, ask, more, when) => say(W.sentence, { city: inside(city), when: when.map(spell).join(W.and), what: W.events[ask], way: more ? W.more : W.less });
