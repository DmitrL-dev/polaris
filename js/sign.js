// Her sign as a flat drawing: the mark in the corner, the icon of the tab, the key. The same rules as in stage/kinds.js.
import { ASK_AT } from './data.js';
const RING = .13;
export function sign(rays, { tips, size = 100, scale = 1, stroke = 1.2, say = '#eef6ff', less = '#a79bff', ring = '#8fa6c8', gold = '#ffb845' } = {}) {
  const f = x => x.toFixed(2), out = [`<circle r="${f(RING * size)}" fill="none" stroke="${ring}" stroke-width="${stroke}"/>`];
  rays.forEach((v, q) => { const n = Math.min(1, Math.abs(v) * scale); if (n < .01) return; const b = 4.6 * size / 100 * Math.min(1, .45 + n * 2.2), a = RING * size, e = a + n * size, m = a + n * size * .45;
    out.push(`<g transform="rotate(${ASK_AT[q] * 45})"><path d="M${f(-b)} ${f(-a)}Q${f(-b * .55)} ${f(-m)} 0 ${f(-e)}Q${f(b * .55)} ${f(-m)} ${f(b)} ${f(-a)}Z" ${v > 0 ? `fill="${say}"` : `fill="${less}" fill-opacity=".14" stroke="${less}" stroke-width="${stroke}" stroke-linejoin="round"`}/>${tips?.[q] ? `<circle cy="${f(-e)}" r="${f(3.4 * size / 100)}" ${tips[q] > 1 ? `fill="${gold}"` : `fill="#0a1020" stroke="#8c96ad" stroke-width="${stroke}"`}/>` : ''}</g>`) });
  return out.join('');
}
export const picture = (inner, half = 100, style = '') => `<svg xmlns="http://www.w3.org/2000/svg" viewBox="${-half} ${-half} ${2 * half} ${2 * half}"${style}>${inner}</svg>`;
