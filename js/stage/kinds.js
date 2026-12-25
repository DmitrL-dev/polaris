// The three kinds of light that anything in the scene is made of. A producer calls add() in its frame(); the list is drawn and emptied every frame.
import { program, shape, HIDE } from './kit.js';
import { ASK_AT } from '../data.js';

/* A list of equal records for one instanced drawing call. It grows when needed. */
function pile(gl, size, room) { let a = new Float32Array(size * room), n = 0; return { get n() { return n }, clear() { n = 0 }, slot() { if ((n + 1) * size > a.length) { const b = new Float32Array(a.length * 2); b.set(a); a = b } return [a, n++ * size] }, send(b) { gl.bindBuffer(gl.ARRAY_BUFFER, b); if (this.sent !== a) { gl.bufferData(gl.ARRAY_BUFFER, a, gl.DYNAMIC_DRAW); this.sent = a } else gl.bufferSubData(gl.ARRAY_BUFFER, 0, a, 0, n * size) }, get data() { return a } } }

/* sparks.add({ at, color, size, ring }) : a soft round light. size is a radius on the globe's scale (the globe is 1). */
export function sparks(gl) {
  const P = pile(gl, 8, 64), v = shape(gl, [[P.data, 0, 4, 0, gl.FLOAT, 32, 0], [0, 1, 4, 0, gl.FLOAT, 32, 16, 0]]);
  const q = program(gl, HIDE + `layout(location=0) in vec4 a;layout(location=1) in vec4 b;uniform mat4 V;uniform float Z,X;out vec4 k;out float s;void main(){gl_Position=V*vec4(a.xyz,1);s=min(2.*a.w*Z/gl_Position.w,X);gl_PointSize=s;k=vec4(b.rgb*seen(a.xyz),b.w);if(gl_Position.w<.001)gl_Position=vec4(2,2,2,1);}`,
    `in vec4 k;in float s;out vec4 o;void main(){float r=length(gl_PointCoord-.5)*2.,g=pow(max(1.-r,0.),2.4),h=1.-smoothstep(1.,2.6,abs(r-.86)*s*.5);o=vec4(k.rgb*mix(g,h,k.w),0);}`);
  const most = gl.getParameter(gl.ALIASED_POINT_SIZE_RANGE)[1];
  return { order: 1, clear: P.clear,
    add({ at, color, size, ring = 0 }) { const [a, i] = P.slot(); a.set(at, i); a[i + 3] = size; a.set(color, i + 4); a[i + 7] = ring },
    draw(f) { if (!P.n) return; const C = f.camera, u = q.u; P.send(v.b[0]); gl.useProgram(q.p); gl.uniformMatrix4fv(u.V, false, C.vp); gl.uniform3fv(u.E, C.eye); gl.uniform1f(u.Z, C.px); gl.uniform1f(u.X, most); gl.bindVertexArray(v.o); gl.drawArrays(gl.POINTS, 0, P.n) } };
}

/* beams.add({ from, to, bend, color, width, solid, up, down, glow }) : a line of light, straight or bent.
   width in css pixels. solid = a column that is bright all along; otherwise a thin thread.
   up and down are places of a pulse on its way from the start or from the end, 0..1; glow is how strong the pulse is. */
export function beams(gl) {
  const SEG = 40, N = 18, strip = new Float32Array((SEG + 1) * 4); for (let i = 0; i <= SEG; i++) strip.set([i / SEG, -1, i / SEG, 1], i * 4);
  const P = pile(gl, N, 64), B = N * 4, v = shape(gl, [[strip, 0, 2], [P.data, 1, 3, 1, gl.FLOAT, B, 0], [0, 2, 3, 1, gl.FLOAT, B, 12, 1], [0, 3, 3, 1, gl.FLOAT, B, 24, 1], [0, 4, 4, 1, gl.FLOAT, B, 36, 1], [0, 5, 4, 1, gl.FLOAT, B, 52, 1], [0, 6, 1, 1, gl.FLOAT, B, 68, 1]]);
  const q = program(gl, HIDE + `layout(location=0) in vec2 a;layout(location=1) in vec3 A;layout(location=2) in vec3 B;layout(location=3) in vec3 M;layout(location=4) in vec4 K;layout(location=5) in vec4 Q;layout(location=6) in float G;
uniform mat4 V;uniform vec2 W;uniform float Z;out vec2 c;out vec4 k,p;out float e;
vec3 at(float t){return mix(mix(A,M,t),mix(M,B,t),t);}
void main(){vec3 s=at(a.x);vec4 x=V*vec4(s,1),y=V*vec4(at(a.x+.01),1);vec2 d=normalize((y.xy/y.w-x.xy/x.w)*W+1e-6);x.xy+=vec2(-d.y,d.x)*a.y*K.w*Z/W*x.w;gl_Position=x.w<.001?vec4(2,2,2,1):x;c=a;k=K;p=vec4(Q.xyz,G);e=seen(s);}`,
    `in vec2 c;in vec4 k,p;in float e;out vec4 o;
float wave(float w){return exp(-pow(w*(w>0.?26.:8.),2.));}
void main(){float r=abs(c.y),halo=exp(-r*3.2)*(1.-r);
 if(p.x>.5){float g=exp(-r*r*40.)*1.3+halo*.55;g*=mix(.62,1.,c.x);o=vec4(k.rgb*g*e,g*.3*e);}
 else{float core=exp(-r*r*22.),g=core*(.16+.34*smoothstep(0.,.6,c.x));vec3 u=k.rgb*g+(vec3(.45,.74,1.)*wave(c.x-p.y)+vec3(.92,.97,1.)*wave(1.-c.x-p.z))*p.w*(core*1.7+halo*.6);o=vec4(u*e,0);}}`);
  return { order: 2, clear: P.clear,
    add({ from, to, bend, color, width = 5, solid = 0, up = -9, down = -9, glow = 0 }) { const [a, i] = P.slot(); a.set(from, i); a.set(to, i + 3); a.set(bend || from.map((x, j) => (x + to[j]) / 2), i + 6); a.set(color, i + 9); a[i + 12] = width; a[i + 13] = solid ? 1 : 0; a[i + 14] = up; a[i + 15] = down; a[i + 16] = 0; a[i + 17] = glow },
    draw(f) { if (!P.n) return; const C = f.camera, u = q.u; P.send(v.b[1]); gl.useProgram(q.p); gl.uniformMatrix4fv(u.V, false, C.vp); gl.uniform3fv(u.E, C.eye); gl.uniform2f(u.W, C.W, C.H); gl.uniform1f(u.Z, C.k); gl.bindVertexArray(v.o); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, (SEG + 1) * 2, P.n) } };
}

/* stars.add({ at, unit, rays, tips, light, guide, shade }) : her sign, a ring with eight rays, always turned to the viewer.
   rays[question] from -1 to 1: how far the forecast stands from the usual. Above zero the ray is solid, below zero hollow. Length is exactly proportional.
   tips[question]: 2 a gold tip, she was closer than the usual; 1 an empty tip, the usual was closer; 0 no answer yet.
   unit: the length of a whole ray (100 points) on the globe's scale. guide: how much of the measuring lines is shown, 0..1. */
export const RING = .13;
export function stars(gl) {
  const N = 24, P = pile(gl, N, 32), v = shape(gl, [[new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), 0, 2], [P.data, 1, 4, 1, gl.FLOAT, N * 4, 0], ...[1, 2, 3, 4, 5].map(i => [0, i + 1, 4, 1, gl.FLOAT, N * 4, i * 16, 1])]);
  const q = program(gl, HIDE + `layout(location=0) in vec2 a;layout(location=1) in vec4 P;layout(location=2) in vec4 L;layout(location=3) in vec4 M;layout(location=4) in vec4 X;layout(location=5) in vec4 Y;layout(location=6) in vec4 G;
uniform mat4 V;uniform vec3 R,U;uniform float Z;out vec2 c;flat out vec4 l,m,x,y,g;flat out float px;
void main(){vec4 v=V*vec4(P.xyz,1);px=Z/v.w*P.w;vec4 q=max(abs(L),abs(M));float far=.13+max(max(q.x,q.y),max(q.z,q.w)),big=max(max(far+.14,G.x>0.?1.:0.),.34)+7./px;c=a*big;l=L;m=M;x=X;y=Y;g=G;g.y*=seen(P.xyz);
 gl_Position=v.w<.0005||px<2.?vec4(2,2,2,1):V*vec4(P.xyz+(R*c.x+U*c.y)*P.w,1);}`,
    `in vec2 c;flat in vec4 l,m,x,y,g;flat in float px;out vec4 o;
float at(vec4 a,vec4 b,int i){return i<4?a[i]:b[i-4];}
void main(){
 float r=length(c),aa=1./px,w=atan(c.x,c.y)/.785398163,th=(w-floor(w+.5))*.785398163,along=r*cos(th),side=abs(r*sin(th)),line=max(.0045,.62*aa),a=0.;
 int i=int(mod(floor(w+.5)+8.,8.));float v=at(l,m,i),h=at(x,y,i),n=abs(v),end=${RING}+n;
 vec3 say=vec3(.88,.955,1.),less=vec3(.64,.58,1.),gold=vec3(1.,.72,.27),col=vec3(0);
 float ring=1.-smoothstep(line,line+aa,abs(r-${RING}));col+=vec3(.56,.68,.86)*ring*(.75+.25*g.z);a+=ring*.5;
 if(n>.004){
  float k=(along-${RING})/n,b=.046*pow(max(1.-k,0.),.82)*min(1.,.45+n*2.2),in1=step(${RING}-aa,along)*step(along,end+aa),d=side-b;
  if(v>0.){float s=(1.-smoothstep(-aa*.5,aa,d))*in1;col+=say*s*(.80+.35*k);a+=s*.9;col+=vec3(.30,.55,1.)*exp(-max(d,0.)*34.)*exp(-max(max(${RING}-along,along-end),0.)*26.)*.34*step(.06,r);}
  else{float s=(1.-smoothstep(line*1.1,line*1.1+aa,abs(d+line*.6)))*in1,f=(1.-smoothstep(-aa,aa,d))*in1;col+=less*(s*.95+f*.12);a+=s*.75+f*.35;}
  if(h>.5){vec2 q=vec2(side,along-end);float t=length(q),z=max(.030,2.4*aa);
   if(h>1.5){float s=1.-smoothstep(z-aa,z+aa*.5,t);col=mix(col,gold,s);a=max(a,s);col+=gold*exp(-max(t-z,0.)*24.)*.55*(1.-s);}
   else{float s=1.-smoothstep(line,line+aa,abs(t-z*.72)),f=1.-smoothstep(z-aa,z,t);col=mix(col,vec3(.03,.04,.08),f*.9);col=mix(col,vec3(.55,.60,.72),s);a=max(a,f);}}
 }
 if(g.x>0.){float rule=(1.-smoothstep(line*.35,line*.35+aa,side))*step(${RING},along),tick=0.;for(int j=1;j<4;j++)tick+=(1.-smoothstep(line*.4,line*.4+aa,abs(along-${RING}-.25*float(j))))*step(side,.014);
  float s=(rule*.20+tick*.45)*step(along,.88)*g.x*(1.-min(a,1.));col+=vec3(.55,.70,.95)*s;a+=s*.3;}
 float shade=smoothstep(.36,0.,r-.05)*.45*g.z;col+=vec3(.35,.60,1.)*exp(-r*r*46.)*.14*g.z;
 o=vec4(col*g.y,min(max(a,shade),1.)*g.y);}`);
  return { order: 3, clear: P.clear,
    add({ at, unit, rays, tips, light = 1, guide = 0, shade = .55 }) { const [a, i] = P.slot(); a.set(at, i); a[i + 3] = unit; for (let k = 0; k < 8; k++) { a[i + 4 + ASK_AT[k]] = rays[k]; a[i + 12 + ASK_AT[k]] = tips ? tips[k] : 0 } a[i + 20] = guide; a[i + 21] = light; a[i + 22] = shade; a[i + 23] = 0 },
    draw(f) { if (!P.n) return; const C = f.camera, u = q.u; P.send(v.b[1]); gl.useProgram(q.p); gl.uniformMatrix4fv(u.V, false, C.vp); gl.uniform3fv(u.E, C.eye); gl.uniform3fv(u.R, C.right); gl.uniform3fv(u.U, C.up); gl.uniform1f(u.Z, C.px); gl.bindVertexArray(v.o); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, P.n) } };
}
