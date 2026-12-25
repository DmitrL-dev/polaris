// The Earth: a sphere solved in the fragment shader, day and night by the true place of the sun, land, coast, a plain grid,
// the places of the weather stations, and far stars that are only a background.
import { program, shape, HIDE } from './kit.js';
import { on } from '../data.js';

export function globe(gl, land, stations, light) {
  const quad = shape(gl, [[new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), 0, 2]]);
  /* The land is painted once into a picture that the shader reads: longitude -180..-10, latitude -57..84. */
  const W = light ? 2048 : 4096, H = W / 2, c = Object.assign(document.createElement('canvas'), { width: W, height: H }), g = c.getContext('2d', { willReadFrequently: true });
  g.fillStyle = '#000'; g.fillRect(0, 0, W, H);
  const fill = (p, s) => { g.beginPath(); for (let i = 0; i < p.length; i += 2) g.lineTo((p[i] / 20 + 180) / 170 * W, (84 - p[i + 1] / 20) / 141 * H); g.closePath(); g.fillStyle = s; g.fill() };
  land.land.forEach(p => fill(p, '#fff')); land.lakes.forEach(p => fill(p, '#000'));
  const tex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, tex); gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true); gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, gl.RED, gl.UNSIGNED_BYTE, c); gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false); gl.generateMipmap(gl.TEXTURE_2D);
  for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
  c.width = c.height = 1;

  const ball = program(gl, `layout(location=0) in vec2 a;out vec2 q;void main(){q=a;gl_Position=vec4(a,0,1);}`, `
in vec2 q;out vec4 o;uniform vec3 E,R,U,F,S;uniform vec2 K,O;uniform float P,D,A;uniform sampler2D M;
float line(float v,float w){float f=fwidth(v);return 1.-smoothstep(w,w+1.,abs(fract(v-.5)-.5)/max(f,1e-6));}
void main(){
 vec3 d=normalize(F+R*(q.x-O.x)*K.x+U*(q.y-O.y)*K.y);
 float b=dot(E,d),h=b*b-dot(E,E)+1.,t=-b-sqrt(max(h,0.));
 bool hit=h>0.&&t>0.;
 vec3 sky=mix(vec3(.010,.015,.034),vec3(.020,.030,.072),pow(1.-abs(d.y),3.)),col=sky;
 vec3 near=E+d*max(-b,0.),n=hit?E+d*t:normalize(near);
 float lat=degrees(asin(clamp(n.y,-1.,1.))),lon=degrees(atan(n.x,n.z)),grid=max(line(lon/15.,0.),line(lat/15.,0.));
 vec2 uv=vec2((lon+180.)/170.,(lat+57.)/141.);
 float face=max(dot(n,-d),.06),lod=log2(max(t*P/face*57.3/(141./float(textureSize(M,0).y)),1.));
 float m=uv.x<0.||uv.x>1.||uv.y<0.||uv.y>1.?0.:textureLod(M,uv,max(lod-.5,0.)).r,rows=lat/.8,fine=fwidth(rows);
 if(hit){
  float s=dot(n,S),day=smoothstep(-.09,.34,s),dusk=exp(-pow((s-.02)/.045,2.)),ground=smoothstep(.35,.65,m),shore=1.-smoothstep(.0,.40,abs(m-.5));
  vec3 sea=mix(vec3(.016,.036,.090),vec3(.030,.160,.290),day),soil=mix(vec3(.034,.066,.132),vec3(.110,.250,.330),day);
  soil+=mix(vec3(.022,.046,.085),vec3(.085,.150,.170),day)*line(rows,mix(0.,.55,day))*smoothstep(.32,.10,fine);
  col=mix(sea,soil,ground);
  col+=vec3(.11,.21,.36)*grid*(1.-ground)*mix(.30,.42,day)*face;
  col+=mix(vec3(.13,.30,.55),vec3(.34,.54,.60),day)*shore*.62;
  col+=mix(vec3(.30,.13,.30),vec3(.62,.34,.24),smoothstep(-.03,.06,s))*dusk*.20;
  col+=vec3(.75,.88,1.)*pow(max(dot(reflect(d,n),S),0.),60.)*day*(1.-ground)*.28;
  float rim=pow(1.-face,3.4),sun=smoothstep(-.22,.35,s);
  col=mix(col,vec3(.14,.40,.80)*(.16+.95*sun)+vec3(.42,.20,.22)*dusk*.4,rim*.78);
 }else{
  float s=dot(normalize(near),S),air=exp(-max(length(near)-1.,0.)*20.)*step(0.,-b),thin=exp(-max(length(near)-1.,0.)*90.)*step(0.,-b);
  float sun=smoothstep(-.26,.40,s),dusk=exp(-pow((s+.03)/.10,2.));
  col+=(vec3(.08,.27,.66)*(.16+sun)+vec3(.55,.20,.12)*dusk*.6)*air*.72+vec3(.35,.62,1.)*thin*(.10+.55*sun);
 }
 float z=fract(sin(dot(gl_FragCoord.xy,vec2(12.9898,78.233)))*43758.5453);
 o=vec4(mix(sky,col*mix(.42,1.,D),A)+(z-.5)/255.,1);
}`);
  const pts = new Float32Array(stations.length / 2 * 3); for (let i = 0; i < stations.length / 2; i++) pts.set(on(stations[2 * i + 1] / 180, stations[2 * i] / 180, 1.0008), i * 3);
  const spots = shape(gl, [[pts, 0, 3]]), dot = program(gl, HIDE + `layout(location=0) in vec3 a;uniform mat4 V;uniform vec3 S;uniform float Z,X;out vec4 k;
void main(){vec3 d=normalize(E-a);float f=dot(a,d);gl_Position=V*vec4(a,1);if(f<.03)gl_Position=vec4(2,2,2,1);
 float day=smoothstep(-.10,.25,dot(a,S)),z=clamp(Z/gl_Position.w,1.1,5.);gl_PointSize=z+1.;
 k=vec4(mix(vec3(.50,.70,1.)*.72,vec3(.62,.86,.92)*.40,day)*X*smoothstep(.03,.3,f)*min(1.,z*.62),z);}`,
    `in vec4 k;out vec4 o;void main(){float r=length(gl_PointCoord-.5)*(k.w+1.);o=vec4(k.rgb*smoothstep(k.w*.5+.5,k.w*.5-.5,r),0);}`);
  let seed = 7; const rnd = () => (seed = seed * 16807 % 2147483647) / 2147483647, far = [];
  for (let i = 0; i < (light ? 220 : 460); i++) { const a = rnd() * 6.2832, z = rnd() * 2 - 1, q = Math.sqrt(1 - z * z); far.push(q * Math.cos(a), z, q * Math.sin(a), .1 + .4 * rnd() ** 3) }
  const deep = shape(gl, [[new Float32Array(far), 0, 4]]), fars = program(gl, HIDE + `layout(location=0) in vec4 a;uniform mat4 V;uniform float Z;out float k;void main(){vec3 p=E+a.xyz*60.;gl_Position=V*vec4(p,1);k=a.w*seen(p);gl_PointSize=Z*(1.+a.w);}`, `in float k;out vec4 o;void main(){o=vec4(vec3(.62,.76,1.)*k*smoothstep(.5,.1,length(gl_PointCoord-.5)),0);}`);

  return { order: 0,
    /* f.globe: how much of the globe is there, 0..1. f.lamp: how bright the picture is, 1 while the data are fresh. */
    draw(f) { const C = f.camera; let u = ball.u; gl.useProgram(ball.p); gl.disable(gl.BLEND);
      gl.uniform3fv(u.E, C.eye); gl.uniform3fv(u.R, C.right); gl.uniform3fv(u.U, C.up); gl.uniform3fv(u.F, C.fwd); gl.uniform3fv(u.S, f.sun); gl.uniform2f(u.K, C.tx, C.ty); gl.uniform2f(u.O, C.ox, C.oy); gl.uniform1f(u.P, 1 / C.px); gl.uniform1f(u.D, f.lamp); gl.uniform1f(u.A, f.globe);
      gl.bindTexture(gl.TEXTURE_2D, tex); gl.bindVertexArray(quad.o); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4); gl.enable(gl.BLEND);
      u = fars.u; gl.useProgram(fars.p); gl.uniformMatrix4fv(u.V, false, C.vp); gl.uniform3fv(u.E, C.eye); gl.uniform1f(u.Z, 1.5 * C.k); gl.bindVertexArray(deep.o); gl.drawArrays(gl.POINTS, 0, far.length / 4);
      const x = f.globe * (.5 + .5 * f.lamp); if (x < .01) return;
      u = dot.u; gl.useProgram(dot.p); gl.uniformMatrix4fv(u.V, false, C.vp); gl.uniform3fv(u.E, C.eye); gl.uniform3fv(u.S, f.sun); gl.uniform1f(u.Z, .0021 * C.px); gl.uniform1f(u.X, x); gl.bindVertexArray(spots.o); gl.drawArrays(gl.POINTS, 0, pts.length / 3) } };
}
