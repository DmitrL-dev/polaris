// The map of 20 cities: a conic projection, a hand-drawn outline of the country, two insets. Star = what she says, ring = the usual.
const AT = { 'New York': [40.7794, -73.9], Denver: [39.8467, -104.7], Miami: [25.7881, -80.3], Seattle: [47.4447, -122.3], Phoenix: [33.4278, -112], Chicago: [41.9603, -87.9], 'New Orleans': [29.9975, -90.3], 'San Francisco': [37.6197, -122.4], Minneapolis: [44.8853, -93.2], Boston: [42.3606, -71], Atlanta: [33.6297, -84.4], Dallas: [32.8975, -97], 'Las Vegas': [36.0719, -115.2], 'Salt Lake City': [40.7706, -112], Detroit: [42.2311, -83.3], 'St Louis': [38.7525, -90.4], Billings: [45.8072, -108.5] };
const INSET = { Fairbanks: [58, 442], Anchorage: [58, 502], Honolulu: [246, 502] };
// Where the name stands: to the right unless it would run into a neighbour.
const SIDE = { Minneapolis: -1, Chicago: -1, Miami: -1, 'New Orleans': -1, 'Las Vegas': -1, 'St Louis': -1, Denver: 1 };
const LAND = [[-124.7, 48.4], [-123, 48.2], [-122.8, 49], [-116, 49], [-109, 49], [-102, 49], [-95.2, 49], [-94.6, 48.7], [-93, 48.6], [-91.5, 48.1], [-89.6, 48], [-92, 46.7], [-90.5, 46.6], [-88.2, 47.4], [-87.5, 46.5], [-84.8, 46.5], [-84.6, 45.8], [-83.4, 45.2], [-83.3, 44.3], [-83.9, 43.7], [-82.6, 43.9], [-82.5, 43], [-83.2, 42], [-82.7, 41.5], [-81.2, 41.8], [-79, 42.7], [-79, 43.3], [-76.8, 43.3], [-76.2, 44], [-75, 45], [-71.5, 45], [-70.8, 45.4], [-70.3, 46.2], [-69.2, 47.4], [-68.3, 47.3], [-67.8, 47], [-67.8, 45.7], [-67, 44.9], [-68.8, 44.4], [-70, 43.8], [-70.7, 43], [-70.8, 42.4], [-70, 41.8], [-71.4, 41.5], [-73.7, 40.9], [-74, 40.5], [-74.2, 39.6], [-74.9, 38.9], [-75.5, 39.4], [-75.1, 38.4], [-75.9, 37.2], [-76, 36.8], [-75.5, 35.3], [-76.6, 34.7], [-77.9, 33.9], [-79.2, 33.2], [-81.1, 32], [-81.4, 30.7], [-80.6, 28.4], [-80.1, 26.8], [-80.4, 25.2], [-81.2, 25.2], [-81.8, 26.1], [-82.8, 27.8], [-82.7, 28.9], [-84, 30.1], [-85.3, 29.7], [-86.5, 30.4], [-88.1, 30.3], [-89.4, 30.3], [-89.3, 29.2], [-90.5, 29.1], [-91.8, 29.5], [-93.8, 29.7], [-94.8, 29.3], [-96.5, 28.4], [-97.3, 27.4], [-97.2, 25.9], [-99.1, 26.4], [-99.5, 27.5], [-100.6, 28.9], [-101.4, 29.8], [-102.4, 29.8], [-103.1, 29], [-104.5, 29.6], [-106.5, 31.8], [-108.2, 31.8], [-108.2, 31.3], [-111.1, 31.3], [-114.8, 32.5], [-117.1, 32.5], [-118.4, 33.8], [-120.6, 34.6], [-121.9, 36.6], [-122.5, 37.6], [-123.8, 39.3], [-124.4, 40.4], [-124.1, 41.9], [-124.5, 42.8], [-124, 44.8], [-124, 46.2]];
const R = Math.PI / 180, N = (Math.sin(29.5 * R) + Math.sin(45.5 * R)) / 2, C = Math.cos(29.5 * R) ** 2 + 2 * N * Math.sin(29.5 * R);
const far = lat => Math.sqrt(C - 2 * N * Math.sin(lat * R)) / N;
const at = (lat, lon) => { const t = N * (lon + 96) * R; return [508 + 1130 * far(lat) * Math.sin(t), 292 - 1130 * (far(38) - far(lat) * Math.cos(t))] };
const NS = 'http://www.w3.org/2000/svg';
const el = (tag, set = {}, ...kids) => { const e = document.createElementNS(NS, tag); for (const k in set) e.setAttribute(k, set[k]); e.append(...kids); return e };
// On a phone the map is small: marks grow, and only the chosen city is named.
// The same condition hides the other names in site.css.
const phone = matchMedia('(max-width:620px)'), small = () => phone.matches;
const size = (v, svg) => (4 + 20 * v) * (small(svg) ? 1.7 : 1);

export function drawMap(box, words, cities, name, pick) {
 const svg = el('svg', { viewBox: '24 22 936 518' });
 svg.append(el('path', { class: 'land', d: 'M' + LAND.map(([lo, la]) => at(la, lo).map(v => v.toFixed(1))).join('L') + 'Z' }),
  el('rect', { class: 'inset', x: 26, y: 392, width: 178, height: 146, rx: 6 }), el('text', { class: 'faint', x: 36, y: 412 }, words.alaska),
  el('rect', { class: 'inset', x: 214, y: 452, width: 168, height: 86, rx: 6 }), el('text', { class: 'faint', x: 224, y: 472 }, words.hawaii));
 const marks = cities.map((c, i) => {
  const xy = INSET[c.name] || (AT[c.name] && at(...AT[c.name])); if (!xy) return null;
  const [x, y] = xy, side = SIDE[c.name] || 1, tx = x + side * 28, end = side < 0 ? 'end' : 'start';
  const ring = el('circle', { class: 'ring', cx: x, cy: y }), star = el('use', { class: 'star', href: '#star' }), num = el('text', { class: 'num', x: tx, y: y + 17, 'text-anchor': end });
  const label = el('text', { class: 'name', x: tx, y: y - 1, 'text-anchor': end }, name(c.name));
  const g = el('g', { class: 'city' }, el('circle', { class: 'halo', cx: x, cy: y, r: 27 }), ring, star, label, num, el('circle', { class: 'hit', cx: x, cy: y, r: 27 }));
  g.addEventListener('click', () => pick(i)); svg.append(g);
  return { g, place() { const left = small(svg) ? x > 480 : side < 0; label.setAttribute('x', x + (left ? -1 : 1) * (small(svg) ? 44 : 28)); label.setAttribute('text-anchor', left ? 'end' : 'start') }, set(p, u, text) { g.toggleAttribute('hidden', p == null); if (p == null) return; const r = size(p, svg); ring.setAttribute('r', size(u, svg).toFixed(1)); for (const [k, v] of [['x', x - r], ['y', y - r], ['width', 2 * r], ['height', 2 * r]]) star.setAttribute(k, v.toFixed(1)); num.textContent = text } };
 });
 box.replaceChildren(svg);
 return { set(i, ...v) { marks[i]?.set(...v) }, on(i) { marks.forEach((m, j) => m?.g.classList.toggle('on', i === j)); if (marks[i]) { marks[i].place(); svg.append(marks[i].g) } } };
}
