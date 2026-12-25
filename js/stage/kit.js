// Small tools for WebGL 2 by hand: vectors, programs, attributes, the camera.
export const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], add = (a, b, k = 1) => [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k], dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], len = a => Math.hypot(...a), unit = a => { const l = len(a) || 1; return a.map(x => x / l) }, cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], mix = (a, b, k) => a + (b - a) * k;

export function program(gl, v, f) {
  const p = gl.createProgram();
  for (const [kind, s] of [[gl.VERTEX_SHADER, v], [gl.FRAGMENT_SHADER, f]]) { const o = gl.createShader(kind); gl.shaderSource(o, '#version 300 es\nprecision highp float;\n' + s); gl.compileShader(o); if (!gl.getShaderParameter(o, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(o)); gl.attachShader(p, o) }
  gl.linkProgram(p); if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(p));
  const u = {}; for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) { const q = gl.getActiveUniform(p, i).name; u[q] = gl.getUniformLocation(p, q) } return { p, u };
}
/* attributes: [data or byte length, place, size, per instance?, kind] */
export function shape(gl, list) {
  const o = gl.createVertexArray(), b = []; gl.bindVertexArray(o);
  for (const [d, at, n, each, kind = gl.FLOAT, stride = 0, from = 0, share] of list) { const q = share != null ? b[share] : gl.createBuffer(); b.push(q); gl.bindBuffer(gl.ARRAY_BUFFER, q); if (share == null) gl.bufferData(gl.ARRAY_BUFFER, d, each ? gl.DYNAMIC_DRAW : gl.STATIC_DRAW); gl.enableVertexAttribArray(at); gl.vertexAttribPointer(at, n, kind, false, stride, from); if (each) gl.vertexAttribDivisor(at, 1) }
  gl.bindVertexArray(null); return { o, b };
}
/* Is the globe in the way between the eye E and a point? 1 = in sight, 0 = behind the globe. For vertex shaders. */
export const HIDE = `uniform vec3 E;float seen(vec3 p){vec3 d=p-E;float k=clamp(-dot(E,d)/dot(d,d),0.,1.);if(k>=1.||k<=0.)return 1.;return smoothstep(.994,1.0005,length(E+d*k));}\n`;

/* A camera given by what it looks at: a point, how high it stands over the ground there, from which side, and how far away. */
export function camera(s, W, H, k) {
  const n = unit(s.at), north = unit(sub([0, 1, 0], n.map(x => x * n[1]))), east = cross(north, n), ce = Math.cos(s.el), se = Math.sin(s.el), ca = Math.cos(s.az), sa = Math.sin(s.az);
  const back = [0, 1, 2].map(i => n[i] * se + (-north[i] * ca + east[i] * sa) * ce), eye = add(s.at, back, s.d), fwd = back.map(x => -x);
  const u0 = [0, 1, 2].map(i => n[i] * ce + (north[i] * ca - east[i] * sa) * se), right = unit(cross(fwd, u0)), up = cross(right, fwd);
  const ty = Math.tan(s.fov / 2), tx = ty * W / H, ox = s.ox || 0, oy = s.oy || 0;
  // clip = projection * view, written out in double precision; w is the distance along the view
  const row = (a, s1, o) => [...a.map((x, i) => x * s1 + fwd[i] * o), -(dot(a, eye) * s1 + dot(fwd, eye) * o)];
  const X = row(right, 1 / tx, ox), Y = row(up, 1 / ty, oy), w = [...fwd, -dot(fwd, eye)], vp = new Float32Array(16);
  for (let i = 0; i < 4; i++) { vp[i * 4] = X[i]; vp[i * 4 + 1] = Y[i]; vp[i * 4 + 2] = 0; vp[i * 4 + 3] = w[i] }
  const at4 = (r, p) => r[0] * p[0] + r[1] * p[1] + r[2] * p[2] + r[3];
  return { eye, right, up, fwd, tx, ty, ox, oy, vp, W, H, k, px: H / (2 * ty),
    to(p) { const q = at4(w, p); return [(at4(X, p) / q + 1) * W / 2 / k, (1 - at4(Y, p) / q) * H / 2 / k, q] },
    seen(p) { const d = sub(p, eye), t = -dot(eye, d) / dot(d, d); return t <= 0 || t >= 1 || len(add(eye, d, t)) > .999 } };
}
