// The stage: one canvas, one clock, places for the camera, flights between them, labels, touch. It knows nothing about her.
//
//   const stage = createStage(canvas, { land, stations, calm, light })
//   stage.place('name', { camera: f => ({ at, el, az, d, fov, ox, oy }), turn: { az: 1, el: .4 } })   a new place
//        turn: how far a hand may turn it; sway: a very slow drift that comes to rest 25 seconds after the last touch
//   stage.fly('name')                                                                                a flight there, without a cut
//   stage.add({ order, frame(f) { ... return busy }, draw(f) })                                      a new kind of thing on the planet
//        in frame(f) use f.sparks.add(), f.beams.add(), f.stars.add() (kinds.js), f.label(), f.touch()
//   stage.lamp, stage.globe                                                                          brightness of the picture, amount of globe
//   stage.clock = () => ms                                                                           the moment whose sun is shown
import { camera, mix, unit, len, add, HIDE } from './kit.js';
import { globe } from './globe.js';
import { sparks, beams, stars } from './kinds.js';
import { sun } from '../data.js';
export const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
export const ease = k => { k = clamp(k); return k * k * k * (k * (k * 6 - 15) + 10) }, span = (t, a, b) => ease((t - a) / (b - a));

export function createStage(canvas, { land, stations, calm = false, light = false }) {
  const gl = canvas.getContext('webgl2', { antialias: true, alpha: false, powerPreference: 'high-performance' });
  if (!gl) throw Error('no WebGL 2');
  const kinds = { sparks: sparks(gl), beams: beams(gl), stars: stars(gl) }, layers = [globe(gl, land, stations, light), ...Object.values(kinds)], places = {}, labels = new Map();
  let place = null, from = null, k = 1, takes = 1, hop = 0, turn = [0, 0], zoom = 1, speed = [0, 0], held = false, dirty = true, running = false, last = 0, quality = Math.min(devicePixelRatio || 1, light ? 2 : 2), slow = 0, count = 0, stirred = 0, targets = [], view = null, swing = 0;
  const stage = { gl, canvas, calm, lamp: 1, globe: 1, clock: () => Date.now(), onframe: null };

  /* ---------- places and flights ---------- */
  stage.place = (name, p) => { places[name] = p; return stage };
  stage.at = () => place;
  stage.flying = () => k < 1;
  const base = f => { const s = { ox: 0, oy: 0, az: 0, el: .6, ...places[place].camera(f) }, t = places[place].turn || { az: 1, el: .45 }; s.az += turn[0]; s.el = clamp(s.el + turn[1], .03, 1.5); s.d *= zoom; swing = calm ? 0 : (places[place].sway || 0) * (1 - span(stage.touched(), 18, 25)); s.az += swing * Math.sin(f.now / 6000); turn[0] = clamp(turn[0], -t.az, t.az); turn[1] = clamp(turn[1], -t.el, t.el); return s };
  const between = (a, b, e) => { const ra = len(a.at), rb = len(b.at), at = unit([0, 1, 2].map(i => mix(a.at[i] / ra, b.at[i] / rb, e))).map(x => x * mix(ra, rb, e)); return { at, el: mix(a.el, b.el, e), az: mix(a.az, b.az, e), d: Math.exp(mix(Math.log(a.d), Math.log(b.d), e) + hop * Math.sin(Math.PI * e)), fov: mix(a.fov, b.fov, e), ox: mix(a.ox, b.ox, e), oy: mix(a.oy, b.oy, e) } };
  stage.fly = (name, { seconds = 2.2, lift = 0 } = {}) => {
    if (place && view) { from = view.state; k = calm ? 1 : 0; takes = seconds; hop = lift } else k = 1;
    place = name; turn = [0, 0]; speed = [0, 0]; zoom = 1; stage.stir();
  };

  /* ---------- things ---------- */
  stage.add = layer => { layers.push({ order: 9, ...layer, frame: layer.frame && (f => layer.frame(f)) }); layers.sort((a, b) => a.order - b.order); return stage };
  stage.stir = () => { dirty = true; stirred = performance.now(); wake() };

  /* ---------- labels: ordinary elements that follow a point. The more important ones win when two would overlap ---------- */
  function lay(C) {
    const used = []; for (const [el, l] of [...labels].sort((a, b) => b[1].rank - a[1].rank)) {
      let show = l.show !== false && l.light !== 0, q; if (show) { q = C.to(l.at); show = q[2] > 0 && C.seen(l.at) }
      if (show) { const w = el._w ??= el.offsetWidth, h = el._h ??= el.offsetHeight; let x = q[0] + (l.dx || 0) - w * (l.ax ?? .5), y = q[1] + (l.dy || 0) - h * (l.ay ?? .5);
        if (l.keep) { x = clamp(x, 10, innerWidth - w - 10); y = clamp(y, 8, innerHeight - h - 8) }
        else if (x < 4 || x + w > innerWidth - 4 || y < 4 || y + h > innerHeight - 4) show = false;
        if (show && !l.free) { if (used.some(u => x < u[2] + 3 && x + w > u[0] - 3 && y < u[3] && y + h > u[1])) show = false; else used.push([x, y, x + w, y + h]) }
        if (show) { el.style.transform = `translate(${x.toFixed(1)}px,${y.toFixed(1)}px)`; el.style.opacity = l.light ?? 1 } }
      if (el._on !== show) { el._on = show; el.classList.toggle('off', !show) } }
    for (const el of stage.had || []) if (!labels.has(el) && el._on !== false) { el._on = false; el.classList.add('off') }
    stage.had = [...labels.keys()];
  }
  stage.measure = () => { for (const el of [...labels.keys(), ...(stage.had || [])]) el._w = el._h = undefined; dirty = true };

  /* ---------- one frame ---------- */
  function size() { const w = Math.round(innerWidth * quality), h = Math.round(innerHeight * quality); if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; stage.measure() } }
  function paint(now, dt) {
    size(); const f = { now, dt, calm, lamp: stage.lamp, globe: stage.globe, sun: sun(stage.clock()), ...kinds, W: innerWidth, H: innerHeight, narrow: innerWidth < 760, place, flight: k, label(el, l) { labels.set(el, l) }, touch(t) { targets.push(t) } };
    if (k < 1) k = Math.min(1, k + dt / takes);
    if (!held) { turn[0] += speed[0]; turn[1] += speed[1]; speed = speed.map(v => Math.abs(v) < 1e-4 ? 0 : v * .92) }
    const s = k < 1 ? between(from, base(f), ease(k)) : base(f); f.camera = camera(s, canvas.width, canvas.height, quality); f.camera.state = s; view = f.camera;
    for (const q of Object.values(kinds)) q.clear(); labels.clear(); targets = [];
    let busy = k < 1 || held || swing > 0 || speed[0] || speed[1]; for (const l of layers) if (l.frame) busy = l.frame(f) || busy;
    gl.viewport(0, 0, canvas.width, canvas.height); gl.disable(gl.DEPTH_TEST); gl.depthMask(false); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    for (const l of layers) l.draw?.(f);
    lay(f.camera); stage.onframe?.(f); return busy;
  }
  /* The loop runs while something moves. Otherwise the picture stands and is drawn anew once a second, for the sun and the clock. */
  function tick(now) {
    if (document.hidden) { running = false; return }
    const gap = now - last, dt = Math.min(.05, gap / 1000); last = now;
    if (gap < 200) { slow = slow * .95 + gap * .05; if (++count > 50 && slow > 24 && quality > .9) { quality = Math.max(.85, quality * .8); count = 0; slow = 16 } }
    dirty = false; const busy = paint(now, dt);
    if (busy || dirty) requestAnimationFrame(tick); else { running = false; clearTimeout(stage.idle); stage.idle = setTimeout(wake, 1000) }
  }
  function wake() { if (running || document.hidden || !place) return; running = true; last = performance.now() - 16; count = 0; slow = 16; requestAnimationFrame(tick) }
  document.addEventListener('visibilitychange', wake); addEventListener('resize', () => { stage.measure(); stage.stir() }); document.fonts?.ready.then(() => { stage.measure(); stage.stir() });
  stage.start = name => { stage.fly(name); wake() };
  /* For measuring: draws n frames at once and waits for the graphics card after each. Returns milliseconds per frame. */
  stage.time = (n = 60) => { const p = new Uint8Array(4), all = []; for (let i = 0; i < n; i++) { const a = performance.now(); paint(a, .016); gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, p); all.push(performance.now() - a) } all.sort((a, b) => a - b); return { middle: +all[n >> 1].toFixed(2), worst: +all[n - 1].toFixed(2), size: [canvas.width, canvas.height] } };

  /* ---------- hand and keys ---------- */
  const fingers = new Map(); let pinch = 0, went = 0;
  canvas.addEventListener('pointerdown', e => { fingers.set(e.pointerId, [e.clientX, e.clientY]); canvas.setPointerCapture(e.pointerId); held = true; went = 0; pinch = 0; speed = [0, 0]; stage.stir() });
  canvas.addEventListener('pointermove', e => { const o = fingers.get(e.pointerId); if (!o) { if (e.pointerType === 'mouse') canvas.style.cursor = pick(e.clientX, e.clientY) ? 'pointer' : 'grab'; return }
    const dx = e.clientX - o[0], dy = e.clientY - o[1]; went += Math.abs(dx) + Math.abs(dy); fingers.set(e.pointerId, [e.clientX, e.clientY]);
    if (fingers.size === 1 && went > 6) { const g = 2.6 / innerHeight; turn[0] -= dx * g; turn[1] += dy * g; speed = [clamp(-dx * g, -.03, .03), clamp(dy * g, -.03, .03)] }
    if (fingers.size === 2) { const [a, b] = [...fingers.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]); if (pinch) zoom = clamp(zoom * pinch / d, .55, 1.7); pinch = d } stage.stir() });
  const lift = e => { if (!fingers.delete(e.pointerId)) return; held = fingers.size > 0; if (e.type === 'pointerup' && went <= 6) { const t = pick(e.clientX, e.clientY); t ? t.press() : stage.onmiss?.() } if (calm) speed = [0, 0]; stage.stir() };
  canvas.addEventListener('pointerup', lift); canvas.addEventListener('pointercancel', lift);
  function pick(x, y) { let best = null, d = 1e9; if (!view) return; for (const t of targets) { const q = view.to(t.at); if (q[2] <= 0 || !view.seen(t.at)) continue; const l = Math.hypot(q[0] - x, q[1] - y); if (l < Math.max(26, t.size || 0) && l < d) { d = l; best = t } } return best }
  canvas.addEventListener('wheel', e => { if (!e.ctrlKey && !e.metaKey) return; e.preventDefault(); zoom = clamp(zoom * Math.exp(e.deltaY * .008), .55, 1.7); stage.stir() }, { passive: false });
  canvas.addEventListener('keydown', e => { const t = { ArrowLeft: [-.12, 0], ArrowRight: [.12, 0], ArrowUp: [0, .08], ArrowDown: [0, -.08] }[e.key]; if (t) { turn[0] += t[0]; turn[1] += t[1] } else if (e.key === '+' || e.key === '=') zoom = clamp(zoom * .88, .55, 1.7); else if (e.key === '-') zoom = clamp(zoom / .88, .55, 1.7); else return; e.preventDefault(); stage.stir() });
  stage.touched = () => (performance.now() - stirred) / 1000;
  return stage;
}
