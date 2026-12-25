// The recorded life and the body in 3D. Raw WebGL 2, no libraries. The story, the buttons and the timeline also work without it.
// Shapes and positions are a drawing; the moves, the states and the links come from data/life.json.
export async function start({root,lang,words}){
const $=i=>document.getElementById(i),stage=$('stage'),pane=$('view'),note=$('life-note'),calm=matchMedia('(prefers-reduced-motion:reduce)').matches;
const get=async f=>{const a=await fetch(root+'data/'+f);if(!a.ok)throw Error(f);return a.json()};
let D,L;try{[D,L]=await Promise.all([get('life.json'),get(`life.${lang}.json`)])}catch{note.textContent=words.life_error;return null}
const U=L.ui,say=(s,v)=>s.replace(/\{(\w+)\}/g,(_,k)=>v[k]),place=lang=='ru'?'ru-RU':'en-US';
const fmt=n=>Math.round(n).toLocaleString(place),dec=n=>n.toLocaleString(place);
const Y=1.9,P=D.pos.map(p=>[p[0]*1.12,p[1]*Y,p[2]*1.12]),SPLIT=2837,END=3092,DEATH=3208,LAST=3492;
const KNOWN=[0,1,2,3,5,6,7,8,10,11,13,15,16,17,19,20,21,22,23,25,27];
const firstSeen=Array(32).fill(1e9);KNOWN.forEach(n=>firstSeen[n]=0);D.life.forEach((r,t)=>{if(firstSeen[r[0]]>t)firstSeen[r[0]]=t});
/* ---------- state ---------- */
let ch=0,t=0,playing=false,stopAt=null,rate=6,layerOff=false,fork=null,forkT=0,arm='Full',bt=0;
const row=i=>{i=Math.max(0,i);if(layerOff&&i>=SPLIT)return D.alt[Math.min(i,LAST)-SPLIT];return D.life[Math.min(i,DEATH)]};
const altRow=i=>D.alt[Math.min(Math.max(i,SPLIT),LAST)-SPLIT];
const maxT=()=>layerOff?LAST:DEATH;
function poison(i){let k=0;for(const[a,b]of D.swaps)if(a<=i)k=b;if(layerOff)for(const[a,b]of D.swapsLater)if(a<=i)k=b;return k}
/* What each chapter shows. Its words are in data/life.*.json. */
const SET=[
{from:0,to:34,rate:4,cam:[.7,.5,11.5]},
{from:0,to:210,rate:22,cam:[1.5,.75,11]},
{from:219,to:236,rate:1.6,cam:[2.3,.5,8],on:5},
{from:653,to:653,rate:2,cam:[.2,.62,8.2],on:2,acts:[()=>doFork(9),()=>doFork(14)]},
{from:3010,to:END,rate:9,cam:[.9,.55,9]},
{from:END,to:DEATH,rate:13,cam:[1.6,.5,8]},
{from:3029,to:LAST,rate:26,off:true,cam:[2.4,.6,10]},
{births:true,cam:[.4,.85,16.5],acts:['Full','NoDates','NoHeritage','NoMap','NoPoisonMemory']},
{body:0,cam:[.5,.22,15],show:['field_heart','metabolism','hippocampus','conscience','insula','global_workspace','immune','time_crystals']},
{body:1,cam:[.95,.26,14.5],show:['field_heart','cell','concept_layer','pcl','immune','eureka_cal'],acts:[()=>wake(0),()=>wake(1)],press:1},
{body:1,fresh:1,cam:[.3,.2,14],show:['own_health','soul_qec','conscience','honesty','meta_reflection','metacog'],acts:[()=>gauge(0),()=>gauge(1)]},
{body:1,fresh:1,cam:[-.5,.2,12],show:['own_life','field_heart','cell']},
{body:1,fresh:1,lives:true,cam:[.42,.24,16],show:['own_meals','cell'],acts:['cut','organ','last_meal','whole']}
];
const CH=SET.map((s,i)=>({...s,h:L.chapters[i].h,p:L.chapters[i].p,acts:s.acts?.map((f,j)=>[L.chapters[i].acts[j],f])}));
/* ---------- inside: words ---------- */
/* An organ: key, system, name, purpose, state asleep, state awake. */
const BD=D.body,ORG=BD.organs.concat([['own_life','sense'],['own_health','self'],['own_meals','memory']].map(o=>[...o,'absent','new'])).map(([k,s,a,b])=>[k,s,...L.organs[k],a,b]),AT=Object.fromEntries(ORG.map((o,i)=>[o[0],i]));
const BUILT=[['own_life','field_heart'],['field_heart','cell'],['cell','own_meals'],['own_life','own_meals'],['field_heart','own_health']].map(e=>e.map(k=>AT[k]));
const SAID=L.said;
const SYS={core:[.5,.8,1],thought:[.42,.62,1],memory:[.72,.5,1],energy:[1,.64,.2],sense:[1,.42,.46],self:[1,.9,.7],guard:[.3,.85,.55],rhythm:[.3,.85,.95]};for(const k in SYS)SYS[k]=[L.systems[k],SYS[k]];
const LIFE=L.lives;
let awake=0,wk=0,sel=-1,lifeArm='organ';
const press=i=>[...$('acts').children].forEach((b,j)=>b.setAttribute('aria-pressed',i==j));
function wake(v){awake=v;press(v);ui();about()}
function gauge(v){press(v);$('result').textContent=v?U.gauge_new:U.gauge_old}
function lives(a){lifeArm=a;press(CH[ch].acts.findIndex(x=>x[1]==a));$('result').textContent=LIFE[a];chart()}
function pick(i){sel=i;$('organ').value=i;about()}
function about(){const o=ORG[sel],A=$('about');if(!o){A.replaceChildren();return}
 const w=awake?'awake':'asleep',to=BD.links[w].filter(e=>e[0]==sel).map(e=>ORG[e[1]][2]),more=BD.more[w][sel]||0,n=to.length+more,add=t=>Object.assign(document.createElement('p'),{textContent:t});
 const first=to.length?to.slice(0,3).join(', ')+(n>3||more?say(U.more,{n:n-Math.min(3,to.length)}):''):say(U.unnamed,{n});
 A.replaceChildren(add(o[3]),add(o[5]=='new'?U.new:say(U.measured,{a:SAID[o[4]],b:SAID[o[5]]})+(n?say(awake?U.reach_awake:U.reach_asleep,{list:first}):'')))}
{const s=$('organ');s.append(new Option(U.choose,-1));for(const k in SYS){const g=document.createElement('optgroup');g.label=SYS[k][0];ORG.forEach((o,i)=>o[1]==k&&g.append(new Option(o[2],i)));s.append(g)}s.onchange=()=>pick(+s.value)}
function doFork(n){fork=n;forkT=0;playing=false;t=653;ui();$('result').textContent=n==9?U.to9:U.to14;
 [...$('acts').children].forEach((b,i)=>b.setAttribute('aria-pressed',(i==0)==(n==9)))}
function setArm(a){arm=a;bt=0;playing=true;stopAt=1200;[...$('acts').children].forEach((b,i)=>b.setAttribute('aria-pressed',CH[ch].acts[i][1]==a));chart();ui()}
function go(i){
 ch=Math.min(CH.length-1,Math.max(0,i));const c=CH[ch],I=c.body!=null;fork=null;layerOff=!!c.off;stage.classList.toggle('inside',I);stage.classList.toggle('lives',!!c.lives);$('card').hidden=!I;$('to-life').setAttribute('aria-pressed',!I);$('to-body').setAttribute('aria-pressed',I);if(I){awake=c.body;pick(-1)}
 $('title').textContent=c.h;$('text').replaceChildren(...c.p.map(s=>Object.assign(document.createElement('p'),{textContent:s})));
 $('result').textContent='';$('acts').replaceChildren(...(c.acts||[]).map(([n,f])=>{const b=document.createElement('button');b.type='button';b.textContent=n;b.setAttribute('aria-pressed','false');b.onclick=()=>typeof f=='string'?(c.lives?lives(f):setArm(f)):f();return b}));
 $('where').textContent=say(U.where,{n:ch+1,all:CH.length});$('prev').disabled=ch==0;$('next').disabled=ch==CH.length-1;
 $('key').style.visibility=c.births?'hidden':'';
 aim=c.cam.slice();if(c.on!=null)aim.push(...P[c.on]);rate=c.rate||120;
 if(I){playing=false;if(c.lives)lives('organ');else if(c.press)press(c.press)}
 else if(c.births){setArm('Full');if(calm){bt=1200;playing=false}}
 else{t=calm?c.to:c.from;stopAt=c.to;playing=!calm&&c.to>c.from}
 chart();ui()}
const RATES=[2,6,25,100];
function ui(){const c=CH[ch];
 if(c.body!=null){const w=awake?'awake':'asleep';$('energy').textContent=BD.all[w];$('energyL').textContent=awake?U.links_awake:U.links_asleep;$('tick').textContent=BD.parts;$('tickL').textContent=U.parts;return}
 if(c.births){const v=D.births[arm],al=v.filter(x=>x>bt).length;$('energy').textContent=say(U.of256,{n:al});$('energyL').textContent=U.alive;$('tick').textContent=fmt(bt);$('tickL').textContent=U.tick}
 else{const i=Math.floor(t),r=row(i);let e=r[1];if(fork&&forkT>=1)e=185.5;$('energy').textContent=e<=0?'0':dec(e);$('energyL').textContent=U.energy_of;$('tick').textContent=fmt(fork&&forkT>=1?654:i);
  $('tickL').textContent=i>=DEATH&&!layerOff?U.dead:i>END?U.after:U.tick}
 $('play').textContent=playing?U.pause:U.play;$('speed').textContent=say(U.speed,{n:dec(c.births?120:rate)});$('speed').title=U.speed_label;$('speed').disabled=!!c.births;
 const s=$('seek');s.max=c.births?1200:LAST;s.value=c.births?bt:t;s.setAttribute('aria-valuetext',U.tick+' '+fmt(c.births?bt:t))}
$('prev').onclick=()=>go(ch-1);$('next').onclick=()=>go(ch+1);
$('play').onclick=()=>{fork=null;$('result').textContent='';if(CH[ch].births){if(bt>=1200)bt=0;playing=!playing}else{if(t>=maxT()){t=CH[ch].from}playing=!playing;if(playing&&t>=stopAt)stopAt=null}ui()};
$('speed').onclick=()=>{rate=RATES.find(r=>r>rate)||RATES[0];ui()};
$('seek').oninput=e=>{fork=null;$('result').textContent='';playing=false;stopAt=null;if(CH[ch].births)bt=+e.target.value;else t=Math.min(+e.target.value,maxT());ui()};
$('to-life').onclick=()=>go(0);$('to-body').onclick=()=>go(8);
/* ---------- timeline ---------- */
let base=null;
function chart(){const c=$('chart'),k=Math.min(devicePixelRatio||1,2),w=c.clientWidth,h=c.clientHeight;if(!w)return;base=document.createElement('canvas');base.width=c.width=w*k;base.height=c.height=h*k;
 const g=base.getContext('2d');g.scale(k,k);const top=22,H=h-top-4;g.font='13px Onest,system-ui';
 if(CH[ch].lives){const all=BD.lives,cu=(a,hot)=>{const v=all[a];g.beginPath();for(let x=0;x<=w;x++){const T=x/w*1200,y=top+H-H*v.filter(q=>q>T).length/64;g[x?'lineTo':'moveTo'](x,y)}g.strokeStyle=hot?(a=='organ'?'#c9a4ff':'#eef4ff'):'#a9b6cc66';g.lineWidth=hot?3:1.25;g.stroke()};for(const a in all)if(a!=lifeArm)cu(a);cu(lifeArm,true);g.fillStyle='#a9b6cc';g.fillText(U.chart_lives,0,11);g.textAlign='right';g.fillText(U.tick+' '+fmt(1200),w,11);g.textAlign='left';return}
 if(CH[ch].births){const v=D.births[arm];g.beginPath();g.moveTo(0,top+H);for(let x=0;x<=w;x++){const T=x/w*1200;g.lineTo(x,top+H-H*v.filter(q=>q>T).length/256)}g.lineTo(w,top+H);g.fillStyle='#8fd0ff55';g.fill();g.fillStyle='#a9b6cc';g.fillText(U.chart_alive,0,11);return}
 const X=i=>i/LAST*w,line=(get,a,b,fill,stroke,dash)=>{g.beginPath();for(let i=a;i<=b;i+=1)g[i==a?'moveTo':'lineTo'](X(i),top+H-H*Math.max(0,get(i))/200);g.strokeStyle=stroke;g.lineWidth=1.25;g.setLineDash(dash||[]);g.stroke();g.setLineDash([]);if(fill){g.lineTo(X(b),top+H);g.lineTo(X(a),top+H);g.fillStyle=fill;g.fill()}};
 if(layerOff){line(i=>D.life[i][1],0,SPLIT,'#8fd0ff33','#8fd0ff');line(i=>altRow(i)[1],SPLIT,LAST,'#8fd0ff33','#8fd0ff');line(i=>D.life[i][1],SPLIT,DEATH,null,'#ff8d9b',[3,3])}
 else line(i=>D.life[i][1],0,DEATH,'#8fd0ff33','#8fd0ff');
 g.fillStyle='#ff5a6e';for(const[i]of(layerOff?D.altBites.concat(D.bites.filter(b=>b[0]<SPLIT)):D.bites))g.fillRect(X(i)-1,top+H-1,2,5);
 g.fillStyle='#ffffff66';g.fillRect(X(END),top-4,1,H+4);
 g.fillStyle='#a9b6cc';g.fillText(U.chart_energy,0,11);if(w>620){g.textAlign='right';g.fillText(U.chart_end,X(END)-6,11);g.textAlign='left'}}
function head(){const c=$('chart');if(!base)return;const g=c.getContext('2d');g.clearRect(0,0,c.width,c.height);g.drawImage(base,0,0);if(CH[ch].body!=null)return;const x=(CH[ch].births?bt/1200:t/LAST)*c.width,k=Math.min(devicePixelRatio||1,2);g.fillStyle='#fff';g.fillRect(Math.min(x,c.width-2*k),12*k,2*k,c.height)}
/* ---------- WebGL ---------- */
const cv=$('gl'),gl=cv.getContext('webgl2',{antialias:true,alpha:false});
let aim=[.7,.5,11.5],cam=[.7,.35,17,0,0,0],drag=0,draw3d=null,deadAt=null,trail=[];
const zoom=k=>{aim[2]=Math.min(24,Math.max(3.5,aim[2]*k))};
function scene(){
const prog=(v,f)=>{const p=gl.createProgram();for(const[k,s]of[[gl.VERTEX_SHADER,v],[gl.FRAGMENT_SHADER,f]]){const o=gl.createShader(k);gl.shaderSource(o,'#version 300 es\nprecision highp float;\n'+s);gl.compileShader(o);if(!gl.getShaderParameter(o,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(o));gl.attachShader(p,o)}gl.bindAttribLocation(p,0,'a');gl.bindAttribLocation(p,1,'n');gl.linkProgram(p);const u={};for(let i=0;i<gl.getProgramParameter(p,gl.ACTIVE_UNIFORMS);i++){const q=gl.getActiveUniform(p,i).name;u[q]=gl.getUniformLocation(p,q)}return{p,u}};
const solid=prog(`in vec3 a,n;uniform mat4 V,M;uniform vec3 S;out vec3 w,m;void main(){vec4 q=M*vec4(a,1);w=q.xyz;m=mat3(M)*(n/(S*S));gl_Position=V*q;}`,
`in vec3 w,m;uniform vec3 E,C,G,L;uniform float K,A;out vec4 o;void main(){vec3 N=normalize(m),v=normalize(E-w),l=normalize(vec3(.4,1.,.3));float d=.5+.5*dot(N,l),r=pow(1.-max(dot(N,v),0.),2.5),s=pow(max(dot(N,normalize(l+v)),0.),K);
vec3 q=L-w;float z=1.2/(1.+dot(q,q)*.9),b=max(dot(N,normalize(q)),0.);vec3 c=C*(d*d*.85+.12+b*z*1.6)+vec3(.55,.78,1.)*(r*.35+s*.6)+G;float f=smoothstep(9.,30.,length(E-w));o=vec4(mix(c,vec3(.03,.055,.115),f),A);}`);
const glow=prog(`in vec3 a;uniform mat4 V;uniform vec3 Q,R,U;uniform float Z;out vec2 c;void main(){c=a.xy;gl_Position=V*vec4(Q+(R*a.x+U*a.y)*Z,1);}`,
`in vec2 c;uniform vec3 C;uniform float H;out vec4 o;void main(){float r=length(c);float g=pow(max(1.-r,0.),2.6);float h=smoothstep(.1,.0,abs(r-.62));o=vec4(C*mix(g,h,H),1);}`);
const sky=prog(`in vec3 a;out vec2 c;void main(){c=a.xy;gl_Position=vec4(a.xy,.9999,1);}`,
`in vec2 c;uniform vec2 F;out vec4 o;void main(){vec2 q=(c-vec2(F.x,.05))*vec2(1.,.9);float d=length(q);vec3 k=mix(vec3(.066,.13,.275),vec3(.02,.028,.052),smoothstep(0.,1.15,d));float n=fract(sin(dot(gl_FragCoord.xy,vec2(12.9898,78.233)))*43758.5453);o=vec4(k+(n-.5)/200.,1);}`);
const dots=prog(`in vec3 a;uniform mat4 V;uniform float k;out float b;void main(){gl_Position=V*vec4(a,1);b=.25+.6*fract(a.x*7.13);gl_PointSize=k*(1.+1.4*fract(a.y*3.7));}`,`in float b;out vec4 o;void main(){vec2 p=gl_PointCoord-.5;o=vec4(vec3(.62,.78,1.)*b*smoothstep(.5,.1,length(p)),1);}`);
const mesh=(p,ix)=>{const n=new Float32Array(p.length);for(let i=0;i<ix.length;i+=3){const[a,b,c]=[ix[i]*3,ix[i+1]*3,ix[i+2]*3],u=[0,1,2].map(k=>p[b+k]-p[a+k]),v=[0,1,2].map(k=>p[c+k]-p[a+k]),x=[u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]];for(const q of[a,b,c])for(let k=0;k<3;k++)n[q+k]+=x[k]}
 const o=gl.createVertexArray();gl.bindVertexArray(o);[[p,0],[n,1]].forEach(([d,l])=>{gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer());gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(d),gl.STATIC_DRAW);gl.enableVertexAttribArray(l);gl.vertexAttribPointer(l,3,gl.FLOAT,false,0,0)});gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,gl.createBuffer());gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,new Uint16Array(ix),gl.STATIC_DRAW);return{o,c:ix.length}};
/* A ball is |x|^e+|y|^e+|z|^e=1 with e=2. With e<1 the same surface becomes a star with a point on every axis. */
const ball=(R,S,e)=>{const p=[],ix=[],f=v=>Math.sign(v)*Math.abs(v)**(2/e);for(let i=0;i<=R;i++)for(let j=0;j<=S;j++){const a=Math.PI*i/R,b=2*Math.PI*j/S;p.push(f(Math.sin(a))*f(Math.cos(b)),f(Math.cos(a)),f(Math.sin(a))*f(Math.sin(b)))}
 for(let i=0;i<R;i++)for(let j=0;j<S;j++){const a=i*(S+1)+j,b=a+S+1;ix.push(a,a+1,b,b,a+1,b+1)}return mesh(p,ix)};
const flat=(v,fs)=>{const p=[],ix=[];fs.forEach(f=>f.forEach(i=>{ix.push(p.length/3);p.push(...v[i])}));return mesh(p,ix)};
const sphere=ball(16,24,2),star=ball(64,128,.56),starS=ball(16,32,.6);
const octa=flat([[1,0,0],[-1,0,0],[0,1.35,0],[0,-1.35,0],[0,0,1],[0,0,-1]],[[2,4,0],[2,0,5],[2,5,1],[2,1,4],[3,0,4],[3,5,0],[3,1,5],[3,4,1]]);
const tube=(()=>{const p=[],ix=[];for(let j=0;j<=10;j++){const a=j/10*2*Math.PI;p.push(Math.cos(a),0,Math.sin(a),Math.cos(a),1,Math.sin(a))}for(let j=0;j<10;j++){const a=j*2;ix.push(a,a+1,a+2,a+2,a+1,a+3)}return mesh(p,ix)})();
const quad=mesh([-1,-1,0,1,-1,0,-1,1,0,1,1,0],[0,1,2,2,1,3]);
const field=(()=>{const p=[];let s=7;const r=()=>(s=(s*16807)%2147483647)/2147483647;for(let i=0;i<700;i++){const a=r()*6.283,z=r()*2-1,q=Math.sqrt(1-z*z),d=30+r()*14;p.push(q*Math.cos(a)*d,z*d,q*Math.sin(a)*d)}const o=gl.createVertexArray();gl.bindVertexArray(o);gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer());gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(p),gl.STATIC_DRAW);gl.enableVertexAttribArray(0);gl.vertexAttribPointer(0,3,gl.FLOAT,false,0,0);return o})();
const glass=prog(`in vec3 a,n;uniform mat4 V,M;uniform vec3 S;out vec3 w,m;void main(){vec4 q=M*vec4(a,1);w=q.xyz;m=mat3(M)*(n/(S*S));gl_Position=V*q;}`,
`in vec3 w,m;uniform vec3 E,C;out vec4 o;void main(){vec3 N=normalize(m),v=normalize(E-w);float f=pow(1.-abs(dot(N,v)),2.2);float s=pow(max(dot(gl_FrontFacing?N:-N,normalize(normalize(vec3(.4,1.,.3))+v)),0.),60.);o=vec4(C*(f*.55+.018)+vec3(.8,.9,1.)*s*.22,1);}`);
const nerve=prog(`layout(location=2) in vec3 c;in vec3 a,n;uniform mat4 V;uniform float T,X;out vec3 k;void main(){float p=fract(n.x*.9-T*.32+fract(n.y*.37+n.z*.73));float hit=X<0.?1.:(abs(n.y-X)<.5||abs(n.z-X)<.5?2.4:.1);k=c*(.2+1.5*exp(-pow((p-.5)*9.,2.)))*hit;gl_Position=V*vec4(a,1);}`,`in vec3 k;uniform float A;out vec4 o;void main(){o=vec4(k*A,1);}`);
const tissue=prog(`layout(location=2) in vec4 i;in vec3 a,n;uniform mat4 V;uniform float T,K,Z;out vec3 k;void main(){float d=i.w,q=fract(T*.28);float w=exp(-pow((d-q*1.35)*7.,2.))*(1.-q*.55);float f=.5+.5*dot(normalize(n),normalize(vec3(.4,1.,.3)));k=mix(vec3(.06,.09,.16),vec3(.1,.24,.4)+vec3(.55,.85,1.)*w*1.25+vec3(.05,.12,.2)*sin(T*1.7+d*9.+i.x*5.),K)*(.45+.75*f);gl_Position=V*vec4(i.xyz+a*Z,1);}`,`in vec3 k;out vec4 o;void main(){o=vec4(k,1);}`);
const sub=(a,b)=>a.map((x,i)=>x-b[i]),nrm=a=>{const l=Math.hypot(...a)||1;return a.map(x=>x/l)},cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]],dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2],mix=(a,b,k)=>a.map((x,i)=>x+(b[i]-x)*k),mix1=(a,b,k)=>a+(b-a)*k;
const mul=(a,b)=>{const o=new Float32Array(16);for(let c=0;c<4;c++)for(let r=0;r<4;r++)for(let k=0;k<4;k++)o[c*4+r]+=a[k*4+r]*b[c*4+k];return o};
let VP,eye,right,up,W=1,H=1;
function view(){const k=Math.min(devicePixelRatio||1,2);W=pane.clientWidth||1;H=pane.clientHeight||1;if(cv.width!=(W*k|0)||cv.height!=(H*k|0)){cv.width=W*k;cv.height=H*k}gl.viewport(0,0,cv.width,cv.height);
 const c=CH[ch],[y,p,d0,X,Yy,Z]=cam,d=d0*Math.max(1,(c.body!=null?1.12:1.3)/(W/H))*(c.lives?1.08:1);eye=[X+d*Math.cos(p)*Math.sin(y),Yy+d*Math.sin(p),Z+d*Math.cos(p)*Math.cos(y)];const f=nrm(sub([X,Yy,Z],eye));right=nrm(cross(f,[0,1,0]));up=cross(right,f);
 const L=new Float32Array([right[0],up[0],-f[0],0,right[1],up[1],-f[1],0,right[2],up[2],-f[2],0,-dot(right,eye),-dot(up,eye),dot(f,eye),1]),s=1/Math.tan(.36),n=.1,F=90;
 const Pm=new Float32Array([s/(W/H),0,0,0,0,s,0,0,0,.04,(F+n)/(n-F),-1,0,0,2*F*n/(n-F),0]);VP=mul(Pm,L)}
const proj=p=>{const w=VP[3]*p[0]+VP[7]*p[1]+VP[11]*p[2]+VP[15];return[(1+(VP[0]*p[0]+VP[4]*p[1]+VP[8]*p[2]+VP[12])/w)*W/2,(1-(VP[1]*p[0]+VP[5]*p[1]+VP[9]*p[2]+VP[13])/w)*H/2,w]};
const M=(p,s,ry=0,ax)=>{const S=Array.isArray(s)?s:[s,s,s];let X=[Math.cos(ry),0,-Math.sin(ry)],Yy=[0,1,0],Z=[Math.sin(ry),0,Math.cos(ry)];if(ax){Yy=ax;X=nrm(cross(Math.abs(ax[1])>.9?[1,0,0]:[0,1,0],ax));Z=cross(X,ax)}return[new Float32Array([...X.map(v=>v*S[0]),0,...Yy.map(v=>v*S[1]),0,...Z.map(v=>v*S[2]),0,...p,1]),S]};
const draw=(m,[mat,S],C,G=[0,0,0],K=30,A=1)=>{const u=solid.u;gl.uniformMatrix4fv(u.M,false,mat);gl.uniform3fv(u.S,S);gl.uniform3fv(u.C,C);gl.uniform3fv(u.G,G);gl.uniform1f(u.K,K);gl.uniform1f(u.A,A);gl.bindVertexArray(m.o);gl.drawElements(gl.TRIANGLES,m.c,gl.UNSIGNED_SHORT,0)};
const lit=(p,c,z,h=0)=>{const u=glow.u;gl.uniform3fv(u.Q,p);gl.uniform3fv(u.C,c);gl.uniform1f(u.Z,z);gl.uniform1f(u.H,h);gl.drawElements(gl.TRIANGLES,quad.c,gl.UNSIGNED_SHORT,0)};
const COL=[[.22,.78,.57],[.95,.64,.2]],BAD=[1,.24,.34],HOVER=.62,ease=k=>k<.5?2*k*k:1-2*(1-k)**2;
const above=(n,h=HOVER)=>[P[n][0],P[n][1]+h,P[n][2]];
const where=(get,T)=>{const i=Math.floor(T),a=get(i),b=get(i+1);if(a[0]==b[0])return above(a[0]);const k=ease(T-i),p=mix(above(a[0]),above(b[0]),k);p[1]+=Math.sin(k*Math.PI)*.22;return p};
const spots=[...Array(256)].map((_,i)=>{const a=i*2.39996,r=.42*Math.sqrt(i+.6);return[r*Math.cos(a),Math.sin(i*1.7)*.18,r*Math.sin(a)]});
const tags=[...Array(32)].map((_,i)=>{const s=document.createElement('span');s.textContent=i;$('labels').append(s);return s}),me=document.createElement('span'),gh=document.createElement('span');me.className='hot';gh.textContent=U.layer_off;$('labels').append(me,gh);
const put=(el,p,show,dx=0,dy=0)=>{if(!show){el.style.display='none';return}const q=proj(p);el.style.display='';el.style.transform=`translate(${q[0]+dx}px,${q[1]+dy}px) translate(-50%,-50%)`};
/* Labels that would cover each other move up or down to the nearest free place, and stay there while it is free. */
const tidy=list=>{const used=[],off=(x,y,w)=>x-w<2||x+w>W-2||y<12||y>H-10||x+w>W-62&&y>H-160;for(const el of list){if(el.style.display=='none')continue;const m=el.style.transform.match(/translate\(([-\d.e]+)px,\s*([-\d.e]+)px\)/),x=+m[1],y=+m[2],w=(el.w||=el.offsetWidth)/2+5,h=11,free=d=>!off(x,y+d,w)&&!used.some(u=>Math.abs(u[0]-x)<u[2]+w&&Math.abs(u[1]-y-d)<h*2-2);
 const d=[el.d||0,0,-19,19,-38,38,-57,57,-76,76].find(free);if(d==null){el.style.display='none';continue}el.d=d;used.push([x,y+d,w]);el.style.transform=`translate(${x}px,${y+d}px) translate(-50%,-50%)`}};
/* ---------- inside: shapes. A place in the star is a system; who touches whom is measured. ---------- */
const RB=[4.5,5.1,4.5],EXP=.72,shell=ball(72,144,EXP),bead=ball(8,12,2),box=ball(12,20,7),wire=(f,n,r,sd=8)=>{const p=[],ix=[];for(let i=0;i<=n;i++){const A=f(i/n),b=nrm(sub(f(i/n+1e-3),f(i/n-1e-3))),u=nrm(cross(Math.abs(b[1])>.9?[1,0,0]:[0,1,0],b)),v=cross(b,u);for(let j=0;j<=sd;j++){const q=j/sd*6.2832;p.push(...A.map((x,k)=>x+(u[k]*Math.cos(q)+v[k]*Math.sin(q))*r))}}
 for(let i=0;i<n;i++)for(let j=0;j<sd;j++){const a=i*(sd+1)+j,b=a+sd+1;ix.push(a,b,a+1,a+1,b,b+1)}return[p,ix]};
const W3=(...a)=>mesh(...wire(...a)),TAU=6.2832,cs=(a,r=1,y=0)=>[Math.cos(a)*r,y,Math.sin(a)*r];
const ring=W3(t=>cs(t*TAU),40,.13),thin=W3(t=>cs(t*TAU),44,.055),curl=W3(t=>{const a=t*TAU*1.55,r=1-.72*t;return[Math.cos(a)*r,(t-.5)*.5,Math.sin(a)*r]},52,.2,10),coil=W3(t=>[Math.cos(t*TAU*4)*.55,(t-.5)*2,Math.sin(t*TAU*4)*.55],110,.12,7),knot=W3(t=>{const a=t*TAU;return[(Math.sin(a)+2*Math.sin(2*a))*.33,-Math.sin(3*a)*.42,(Math.cos(a)-2*Math.cos(2*a))*.33]},110,.15,8),helixA=W3(t=>[Math.cos(t*TAU*1.6)*.5,(t-.5)*2.3,Math.sin(t*TAU*1.6)*.5],60,.12,7),helixB=W3(t=>[Math.cos(t*TAU*1.6+3.14)*.5,(t-.5)*2.3,Math.sin(t*TAU*1.6+3.14)*.5],60,.12,7),twig=[0,1,2,3,4].map(i=>W3(t=>{const a=i*1.2566,r=t*1.05;return[Math.cos(a+t*.7)*r,(i%2?.55:-.45)*t*t*1.4,Math.sin(a+t*.7)*r]},14,.09,6));
const fib=(n,r)=>[...Array(n)].map((_,i)=>{const y=1-2*(i+.5)/n,q=Math.sqrt(1-y*y),a=i*2.39996;return[Math.cos(a)*q*r,y*r,Math.sin(a)*q*r]}),O=[0,0,0];
const lobes=(n,r=.55,z=.52)=>fib(n,r).map(p=>[sphere,p,z]),net=n=>[[sphere,O,.42],...fib(n,.92).map(p=>[bead,p,.19]),...fib(n,.45).map(p=>[bead,p,.1])],plates=n=>[...Array(n)].map((_,i)=>[sphere,[0,(i-(n-1)/2)*.42,0],[1-.1*Math.abs(i-(n-1)/2),.13,1-.1*Math.abs(i-(n-1)/2)]]),slots=n=>[...Array(n)].map((_,i)=>[box,[(i-(n-1)/2)*.38,0,0],[.15,.62,.5]]),gem=n=>[[octa,O,.62],...fib(n,.95).map(p=>[octa,p,.24])],
 dial=[[ring,O,.95],[sphere,O,[.82,.12,.82]],[box,[.25,.16,0],[.36,.05,.06]],[box,[0,.16,-.18],[.05,.05,.26]],[bead,[0,.18,0],.13]],cage=[[thin,O,1],[thin,O,1,[1,0,0]],[thin,O,1,[0,0,1]],[sphere,O,.5]],halves=[[sphere,[-.38,0,0],[.52,.7,.85]],[sphere,[.38,0,0],[.52,.7,.85]],[ring,O,[.5,.5,.5],[1,0,0]]],lens=[[sphere,O,.72],[ring,O,.98,[0,0,1]],[bead,[0,0,.74],.24]],drop=[[sphere,[0,-.2,0],.72],[sphere,[0,.45,0],[.38,.6,.38]],[thin,[0,-.2,0],.86]];
const FORM={global_workspace:cage,concept_layer:plates(4),deep_thinking:[[curl,O,1],[bead,O,.3]],active_inference:halves,hypothesis_cycle:[[ring,O,1],[ring,O,.62,[1,0,.4]],[bead,O,.24]],open_questions:net(9),active_imagination:lobes(7),dmn_counterfactual:[[curl,[-.3,0,0],.75],[curl,[.4,.2,0],.6,[1,.4,0]]],parallel_cognition:slots(4),sparse_coding:net(5),cell_assemblies:lobes(5,.62,.42),
 working_memory:slots(6),attractor_memory:net(14),bump_attractor:lens,hippocampus:[[curl,O,1.05],[sphere,[.75,-.1,.1],[.5,.3,.34]]],episodic_recall:plates(6),autobiography:[[coil,O,1]],continuity:[[ring,[-.4,0,0],.62],[ring,[.4,0,0],.62,[1,0,0]]],consolidation_engine:drop,last_awake_h:lens,
 metabolism:[[sphere,[-.35,.18,0],[.66,.78,.6]],[sphere,[.38,.12,.05],[.6,.7,.56]],[sphere,[0,-.42,0],[.52,.7,.5]],[ring,[-.1,.78,0],.26],[ring,[.42,.72,0],.2,[.5,1,0]]],hypothalamus:drop,allostatic_brake:dial,mortality_clock:dial,eureka_cal:gem(4),cep:[[box,O,[.7,.5,.5]],[ring,[0,.5,0],.4]],dynamic_shrink:[[coil,O,1]],
 insula:[[curl,O,1],[sphere,O,.42]],felt_body:halves,qualia:lobes(8,.66,.4),qualia_density:net(8),body_predictive:lens,substrate_sensor:[[coil,O,[.8,.8,.8]],[bead,[0,.95,0],.26]],pcl:plates(5),cig:lobes(4,.55,.5),curiosity_decay:drop,topology_self_awareness:cage,
 conscience:[0,1,2,3,4].map(i=>[ring,[0,(i-2)*.34,0],1-.13*Math.abs(i-2)]).concat([[bead,O,.34]]),soul_qec:gem(5),honesty:lens,metacog:dial,meta_reflection:[[ring,O,1],[ring,O,.66],[bead,O,.28]],strange_loop:[[knot,O,1]],sanctum:[[box,O,[.62,.56,.5]],[ring,[0,.6,0],[.34,.34,.34],[0,0,1]],[bead,[0,0,.5],.14]],cryptic_substrate:gem(7),bequest:[[sphere,[-.3,.2,0],.5],[sphere,[.3,.2,0],.5],[sphere,[0,-.3,0],[.5,.6,.46]]],
 immune:[[sphere,O,.62],...fib(16,.78).map(p=>[bead,p,.17])],health_monitor:[[ring,O,.9],[coil,O,.55,[1,0,0]]],topo_safeguard:cage,provenance_ledger:plates(5),self_mod:twig.map(t=>[t,O,1]).concat([[octa,O,.3]]),meiosis_gate:halves,genotype:[[helixA,O,1],[helixB,O,1],...[...Array(7)].map((_,i)=>[bead,[0,(i-3)*.32,0],[.42*Math.abs(Math.cos(i*1.45))+.08,.07,.1]])],
 time_crystals:gem(3),theta_gamma:[[thin,O,1],[thin,O,.74,[1,.3,0]],[thin,O,.5,[0,.4,1]],[bead,O,.2]],time_dilation:dial,rhythm_signature:[[coil,O,1]],astrocyte:twig.map(t=>[t,O,1.1]).concat([[sphere,O,.34]]),snn_stdp:twig.map(t=>[t,O,1.05]).concat([[bead,O,.36]]),crystal_density:gem(6),
 own_life:[[curl,O,1.1],[ring,[0,.1,0],1.15],[bead,O,.36]],own_health:dial.concat([[thin,O,1.25]]),own_meals:[[sphere,O,.5],...fib(8,.95).map(p=>[sphere,p,.24]),[thin,O,1.2,[1,.5,0]]],cell:[[sphere,O,1]]};
const AX={thought:[0,1,0],memory:[1,0,0],energy:[0,-1,0],sense:[-1,0,0],self:[0,0,1],guard:[0,0,-1]},LK={};
const BP=ORG.map(o=>{const g=ORG.filter(q=>q[1]==o[1]),i=(LK[o[1]]=(LK[o[1]]??-1)+1),n=g.length;if(o[0]=='field_heart')return[O,.8];if(o[0]=='cell')return[O,.34];
 if(o[1]=='rhythm'){const a=i/n*TAU+.4;return[[Math.cos(a)*1.72,Math.sin(a*2)*.34,Math.sin(a)*1.72],.2]}
 const ax=AX[o[1]],fresh=o[5]=='new',k=fresh?.15:(i+.6)/n,s=.27+.42*k,c=(1-s**EXP)**(1/EXP),a=fresh?4.4:i*2.39996,u=nrm(cross(Math.abs(ax[1])>.9?[1,0,0]:[0,1,0],ax)),v=cross(ax,u),R=Math.max(...ax.map((x,j)=>Math.abs(x)*RB[j]));
 return[ax.map((x,j)=>x*s*R+(u[j]*Math.cos(a)+v[j]*Math.sin(a))*c*4.5*.56),(fresh?.36:.37)*(1-.45*k)]});
const CHOICE=[5.2,2.9,.2],mapAt=p=>p.map((x,i)=>x*.2+CHOICE[i]);
const specks=BD.rest.map((r,i)=>{const ax=Object.values(AX)[i%6],s=.2+.6*((i*.618)%1),c=(1-s**EXP)**(1/EXP),a=i*2.39996,u=nrm(cross(Math.abs(ax[1])>.9?[1,0,0]:[0,1,0],ax)),v=cross(ax,u);return[ax.map((x,j)=>x*s*RB[j]+(u[j]*Math.cos(a)+v[j]*Math.sin(a))*c*4.5*.62*Math.sqrt((i*.755)%1)),r]});
const vao=(at,ix)=>{const o=gl.createVertexArray();gl.bindVertexArray(o);at.forEach(([d,l,n,div])=>{gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer());gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(d),gl.STATIC_DRAW);gl.enableVertexAttribArray(l);gl.vertexAttribPointer(l,n,gl.FLOAT,false,0,0);if(div)gl.vertexAttribDivisor(l,1)});gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,gl.createBuffer());gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,new Uint16Array(ix),gl.STATIC_DRAW);return{o,c:ix.length}};
const bundle=(list,r=.013)=>{const P0=[],N0=[],C0=[],I0=[];list.forEach(([a,b,A,B2,col],j)=>{const m=A.map((x,k)=>(x+B2[k])*.5*(.62+.2*((j*.618)%1))+[.3,.4,.3][k]*Math.sin(j*2.4+k*2)),f=t=>A.map((x,k)=>x*(1-t)**2+2*m[k]*t*(1-t)+B2[k]*t*t),[p,ix]=wire(f,22,r,5),b0=P0.length/3;P0.push(...p);for(let i=0;i<=22;i++)for(let q=0;q<=5;q++){N0.push(i/22,a,b);C0.push(...col)}ix.forEach(q=>I0.push(q+b0))});return vao([[P0,0,3],[N0,1,3],[C0,2,3]],I0)};
const tie=l=>bundle(l.map(([a,b])=>[a,b,BP[a][0],BP[b][0],SYS[ORG[a][1]][1]]));
const NV={asleep:tie(BD.links.asleep),awake:tie(BD.links.awake),built:tie(BUILT),out:bundle([[AT.own_meals,-9,BP[AT.own_meals][0],CHOICE,[.85,.7,1]],[AT.own_meals,-9,BP[AT.own_meals][0],mapAt(P[2]),[.85,.7,1]]],.022)};
const CELLS=(()=>{const p=[],q=[],ix=[];const R=6,S=8;for(let i=0;i<=R;i++)for(let j=0;j<=S;j++){const a=Math.PI*i/R,b=TAU*j/S,v=[Math.sin(a)*Math.cos(b),Math.cos(a),Math.sin(a)*Math.sin(b)];p.push(...v);q.push(...v)}for(let i=0;i<R;i++)for(let j=0;j<S;j++){const a=i*(S+1)+j,b=a+S+1;ix.push(a,a+1,b,b,a+1,b+1)}
 const inst=[];for(let y=0;y<24;y++)for(let x=0;x<24;x++){const a=(x-11.5)/11.5*1.45,b=(y-11.5)/11.5*1.12,z=.98;inst.push(Math.sin(a)*Math.cos(b)*z,Math.sin(b)*z,Math.cos(a)*Math.cos(b)*z,Math.hypot(x-11.5,y-11.5)/16.3)}return vao([[p,0,3],[q,1,3],[inst,2,4,1]],ix)})();
const LEVEL={works:1,vital:.85,unheard:.66,constant:.4,still:.13,unseen:.13,empty:.05,absent:0,new:1};
const otag=ORG.map(o=>{const s=document.createElement('span');s.textContent=o[2];s.className='org'+(o[5]=='new'?' new':'');$('labels').append(s);return s}),stag=Object.entries(SYS).filter(([k])=>AX[k]).map(([k,v])=>{const s=document.createElement('span');s.textContent=v[0];s.className='sys';s.style.setProperty('--c',`rgb(${v[1].map(x=>Math.round(120+135*x)).join()})`);$('labels').append(s);return[s,AX[k].map((x,j)=>x*(RB[j]*.86))]}),ctag=document.createElement('span');ctag.className='sys';ctag.textContent=U.choices;$('labels').append(ctag);
function inside(now,c){const T=calm?1.1:now/1000,fresh=!!c.fresh,near=new Set(c.show.map(k=>AT[k]).filter(i=>fresh||ORG[i][5]!='new'));wk+=((awake?1:0)-wk)*(calm?1:.06);
 const L=BD.links[awake?'awake':'asleep'],on=i=>sel<0||i==sel||L.some(e=>e[0]==sel&&e[1]==i||e[1]==sel&&e[0]==i)||fresh&&BUILT.some(e=>e.includes(sel)&&e.includes(i)),G=[];
 ORG.forEach((o,i)=>{const isNew=o[5]=='new';if(isNew&&!fresh||o[0]=='field_heart')return;const e=mix1(LEVEL[o[4]],LEVEL[o[5]],isNew?1:wk),dim=on(i)?1:.22,C=SYS[o[1]][1],[p,z]=BP[i],beat=1+(e>.5&&!calm?Math.sin(T*2+i)*.035:0),col=mix([.17,.21,.32],C.map(x=>x*1.12),Math.min(1,.15+e*1.15))
   .map(x=>x*dim),g=C.map(x=>x*e*dim*(i==sel?.55:isNew?.42:.24)),th=i*.7+(calm?0:T*.12*(i%2?1:-1));
  for(const[m,q,s,ax]of FORM[o[0]]||[[sphere,O,1]]){const S=(Array.isArray(s)?s:[s,s,s]).map(x=>x*z*beat),co=Math.cos(th),si=Math.sin(th),r=[q[0]*co+q[2]*si,q[1],-q[0]*si+q[2]*co].map(x=>x*z*beat);let A=ax&&nrm(ax);if(A)A=[A[0]*co+A[2]*si,A[1],-A[0]*si+A[2]*co];draw(m,M(p.map((x,j)=>x+r[j]),S,th,A),col,g,40)}
  if(e>.3&&dim==1)G.push([p,C.map(x=>x*.2*e*(i==sel||isNew?2.4:1)),z*2.6])});
 for(const[p,r]of specks){const e=mix1(LEVEL[r[0]],LEVEL[r[1]],wk);draw(bead,M(p,.022+.03*e),mix([.16,.2,.3],[.6,.75,1],e),[.05*e,.08*e,.13*e])}
 for(const[a,b]of D.edges){const A=mapAt(P[a]),q=sub(mapAt(P[b]),A),l=Math.hypot(...q);draw(tube,M(A,[.011,l,.011],0,nrm(q)),[.3,.5,.78],[.05,.1,.18])}P.forEach((p,n)=>{const k=D.food[n];draw(bead,M(mapAt(p),k!=null?.07:.045),k!=null?COL[k]:[.55,.76,1],k!=null?COL[k].map(x=>x*.3):[.06,.1,.17])});
 gl.useProgram(tissue.p);gl.uniformMatrix4fv(tissue.u.V,false,VP);gl.uniform1f(tissue.u.T,T);gl.uniform1f(tissue.u.K,wk*(on(0)?1:.35));gl.uniform1f(tissue.u.Z,.036);gl.bindVertexArray(CELLS.o);gl.drawElementsInstanced(gl.TRIANGLES,CELLS.c,gl.UNSIGNED_SHORT,0,576);
 gl.enable(gl.BLEND);gl.blendFunc(gl.ONE,gl.ONE);gl.depthMask(false);gl.useProgram(nerve.p);gl.uniformMatrix4fv(nerve.u.V,false,VP);gl.uniform1f(nerve.u.T,T);gl.uniform1f(nerve.u.X,sel);
 const nv=(m,a)=>{if(a<.02)return;gl.uniform1f(nerve.u.A,a);gl.bindVertexArray(m.o);gl.drawElements(gl.TRIANGLES,m.c,gl.UNSIGNED_SHORT,0)};nv(NV.asleep,(1-wk)*.5);nv(NV.awake,wk*(fresh?.42:.8));if(fresh)nv(NV.built,1.5);if(c.lives)nv(NV.out,lifeArm=='organ'?2:.12);
 const u=glass.u;gl.useProgram(glass.p);gl.uniformMatrix4fv(u.V,false,VP);gl.uniform3fv(u.E,eye);const[mt,ms]=M(O,RB);gl.uniformMatrix4fv(u.M,false,mt);gl.uniform3fv(u.S,ms);gl.uniform3fv(u.C,mix([.16,.22,.36],[.34,.58,.95],wk));gl.bindVertexArray(shell.o);gl.drawElements(gl.TRIANGLES,shell.c,gl.UNSIGNED_SHORT,0);
 G.push([O,mix([.03,.05,.1],[.16,.3,.5],wk),2.2]);
 const small=W<620;ORG.forEach((o,i)=>{const s=sel>=0?i==sel||!small&&on(i):!small&&near.has(i);otag[i].classList.toggle('on',i==sel||sel<0&&near.has(i));put(otag[i],BP[i][0],s&&(fresh||o[5]!='new'),0,i<2?(i?30:-74):-(16+BP[i][1]*70))});
 stag.forEach(([s,p])=>put(s,p,sel<0,0,p[1]>1?-26:p[1]<-1?26:-22));put(ctag,[CHOICE[0],CHOICE[1]+.62,CHOICE[2]],true,0,-14);tidy([ctag,...stag.map(q=>q[0]),...otag]);return G}
function paint(now,dt){const c=CH[ch],B=!!c.births,I=c.body!=null;
 const pos=fork?(()=>{const k=ease(forkT),p=mix(above(2),above(fork),k);p[1]+=Math.sin(k*Math.PI)*.22;return p})():where(row,t);
 const tgt=[aim[0],aim[1],aim[2],...(aim.length>3?aim.slice(3,6):I?(c.lives?[1.7,.1,0]:[.35,0,0]):B?[0,-1.5,0]:mix([0,0,0],pos,.25))],k=calm?1:1-Math.exp(-dt*2.4);
 if(!drag&&!calm&&aim.length<9)aim[0]+=dt*.035;for(let i=0;i<6;i++)cam[i]=mix1(cam[i],tgt[i],drag&&i<2?1:k);
 view();gl.enable(gl.DEPTH_TEST);gl.disable(gl.BLEND);gl.depthMask(false);
 gl.useProgram(sky.p);gl.uniform2f(sky.u.F,0,0);gl.bindVertexArray(quad.o);gl.drawElements(gl.TRIANGLES,6,gl.UNSIGNED_SHORT,0);
 gl.enable(gl.BLEND);gl.blendFunc(gl.ONE,gl.ONE);gl.useProgram(dots.p);gl.uniformMatrix4fv(dots.u.V,false,VP);gl.uniform1f(dots.u.k,Math.min(devicePixelRatio||1,2)*1.3);gl.bindVertexArray(field);gl.drawArrays(gl.POINTS,0,700);
 gl.disable(gl.BLEND);gl.depthMask(true);gl.clear(gl.DEPTH_BUFFER_BIT);gl.useProgram(solid.p);gl.uniformMatrix4fv(solid.u.V,false,VP);gl.uniform3fv(solid.u.E,eye);gl.uniform3fv(solid.u.L,I?[0,0,0]:B?[0,40,0]:pos);
 let G=[];const spin=calm?.35:now/2600;
 if(!I){otag.forEach(s=>s.style.display='none');stag.forEach(s=>s[0].style.display='none');ctag.style.display='none'}
 if(I){G=inside(now,c);tags.forEach(s=>s.style.display='none');me.style.display=gh.style.display='none'}
 else if(B){const v=D.births[arm];spots.forEach((s,i)=>{const a=Math.min(1,Math.max(0,(bt-v[i])/26)),alive=v[i]>bt,p=[s[0],s[1]-a*1.5,s[2]],z=mix1(.34,.15,a);
   draw(starS,M(p,[z*.72,z,z*.45],cam[0]+Math.sin(spin*.8+i)*.5),mix([.75,.88,1],[.12,.15,.24],a),mix([.28,.38,.5],[0,0,0],a),18);if(a<1)G.push([p,mix([.3,.5,.8],[.5,.05,.08],Math.min(1,a*3)).map(x=>x*(1-a)),.42])});tags.forEach(s=>s.style.display='none');me.style.display=gh.style.display='none'}
 else{const i=Math.floor(t),r=row(i),bad=poison(i),nx=row(i+1),f=t-i,E=Math.max(0,fork?186:mix1(r[1],nx[1],f)),dead=!layerOff&&t>=DEATH,e=dead?0:.12+.88*Math.min(1,E/200);
  for(const[a,b]of D.edges){const A=P[a],q=sub(P[b],A),l=Math.hypot(...q),kn=firstSeen[a]<=t&&firstSeen[b]<=t;draw(tube,M(A,[kn?.022:.012,l,kn?.022:.012],0,nrm(q)),kn?[.3,.5,.78]:[.14,.2,.33],kn?[.03,.06,.11]:[0,0,0])}
  P.forEach((p,n)=>{const kn=firstSeen[n]<=t;draw(sphere,M(p,kn?.105:.07),kn?[.55,.76,1]:[.2,.27,.42],kn?[.05,.09,.15]:[0,0,0]);const k=D.food[n];
   if(k!=null){const hit=!fork&&i>0&&r[2]==2&&r[0]==n?1-f:0,isBad=k==bad,C=COL[k];for(let j=0;j<3;j++){const a=j*2.094+spin*.5,q=[p[0]+Math.cos(a)*.17,p[1]+.17+j*.07,p[2]+Math.sin(a)*.17],z=(k?.1:.105)*(1-hit*.7);draw(k?octa:sphere,M(q,z,a),C,C.map(x=>x*.22),50)}
    if(isBad)G.push([[p[0],p[1]+.24,p[2]],BAD.map(x=>x*.75),.62,1]);if(hit)G.push([[p[0],p[1]+.3,p[2]],(isBad?BAD:C).map(x=>x*hit*1.3),1.2])}
   const lab=k!=null||(fork==14&&n==14)||(ch==3&&n==14);tags[n].className=k!=null&&k==bad?'bad':'';const tx=n==9&&fork==14?U.erased:String(n);if(tags[n].textContent!=tx)tags[n].textContent=tx;put(tags[n],p,lab,0,18)});
  const fall=dead&&!calm?Math.min(1,(now-(deadAt??=now))/1400):dead?1:0;if(!dead)deadAt=null;
  const sp=[pos[0],pos[1]+(calm||dead?0:Math.sin(now/620)*.04)-fall*.5,pos[2]],z=.68*(.82+.18*e),face=Math.atan2(eye[0]-sp[0],eye[2]-sp[2])+(calm?.35:Math.sin(now/1500)*.55),away=nrm(sub(sp,eye));
  draw(star,M(sp,[z*.72,z,z*.4],face),mix([.13,.15,.2],[.8,.9,1],e),[.2*e,.3*e,.46*e],24);
  G.push([sp.map((x,i)=>x+away[i]*.45),[.3*e*e,.5*e*e,.85*e*e],1.4+e*.5]);
  if(playing){trail.push(pos);if(trail.length>46)trail.shift()}else if(trail.length&&!fork)trail.shift();if(Math.hypot(...sub(pos,trail.at(-1)||pos))>4)trail=[];trail.forEach((q,j)=>G.push([q,[.1,.17,.28].map(x=>x*j/trail.length*e),.2]));
  const ghost=!layerOff&&t>3029&&ch>=4;if(ghost){const q=where(altRow,t);draw(starS,M(q,[.27,.38,.17],cam[0]+.3),[.35,.6,.55],[.05,.16,.12]);G.push([q,[.08,.3,.22],.6]);put(gh,q,Math.hypot(...sub(q,pos))>.5,0,-34)}else gh.style.display='none';
  me.textContent=dead?U.dies:({1:U.moves,2:row(i)[1]<row(i-1)[1]?U.poison:U.eats,3:U.inspects,4:U.tends,5:U.thinks})[(fork?0:r[2])]||U.waits;put(me,[sp[0],sp[1]+z*1.15,sp[2]],ch!=3&&(rate<=30||!playing),0,-12)}
 gl.enable(gl.BLEND);gl.depthMask(false);gl.useProgram(glow.p);gl.uniformMatrix4fv(glow.u.V,false,VP);gl.uniform3fv(glow.u.R,right);gl.uniform3fv(glow.u.U,up);gl.bindVertexArray(quad.o);G.forEach(g=>lit(...g));gl.depthMask(true)}
/* ---------- camera by hand ---------- */
const pts=new Map();let pinch=0;
let tap=null;cv.onpointerdown=e=>{tap=[e.clientX,e.clientY];cv.setPointerCapture(e.pointerId);pts.set(e.pointerId,[e.clientX,e.clientY]);drag=pts.size;pinch=0};
cv.onpointermove=e=>{const o=pts.get(e.pointerId);if(!o)return;if(pts.size==1){aim[0]-=(e.clientX-o[0])*.007;aim[1]=Math.min(1.45,Math.max(.08,aim[1]+(e.clientY-o[1])*.006))}pts.set(e.pointerId,[e.clientX,e.clientY]);if(pts.size==2){const[a,b]=[...pts.values()],d=Math.hypot(a[0]-b[0],a[1]-b[1]);if(pinch)zoom(pinch/d);pinch=d}};
cv.onpointerup=cv.onpointercancel=e=>{if(CH[ch].body!=null&&tap&&Math.hypot(e.clientX-tap[0],e.clientY-tap[1])<6){let b=-1,d=30;ORG.forEach((o,i)=>{if(o[5]=='new'&&!CH[ch].fresh)return;const q=proj(BP[i][0]),l=Math.hypot(q[0]-tap[0],q[1]-tap[1]);if(l<d){d=l;b=i}});pick(b)}pts.delete(e.pointerId);drag=pts.size;pinch=0};
cv.addEventListener('wheel',e=>{if(!e.ctrlKey&&!e.metaKey&&!document.fullscreenElement)return;e.preventDefault();zoom(Math.exp(e.deltaY*(e.ctrlKey?.01:.001)))},{passive:false});
cv.onkeydown=e=>{const k={ArrowLeft:[-.18,0],ArrowRight:[.18,0],ArrowUp:[0,.12],ArrowDown:[0,-.12]}[e.key];if(k){aim[0]+=k[0];aim[1]=Math.min(1.45,Math.max(.08,aim[1]+k[1]))}else if(e.key=='+'||e.key=='=')zoom(.85);else if(e.key=='-')zoom(1.18);else return;e.preventDefault()};
return paint}
/* ---------- one clock for the story and the picture; it stands still while nobody can see it ---------- */
let last=0,uiAt=0,seen=false,ticking=false;
function frame(now){
 if(!seen||document.hidden){ticking=false;return}
 const dt=Math.min(.05,(now-last)/1000);last=now;
 if(playing){if(CH[ch].births){bt=Math.min(1200,bt+dt*(bt<100?22:130));if(bt>=1200){playing=false;ui()}}else{t+=dt*rate;const e=Math.min(stopAt??1e9,maxT());if(t>=e){t=e;playing=false;ui()}}}
 if(fork){const before=forkT;forkT=Math.min(1,forkT+dt*(calm?9:.8));if(forkT==1&&before<1)ui()}
 if(playing&&now-uiAt>60){uiAt=now;ui()}
 if(draw3d){draw3d(now,dt);$('labels').classList.remove('blank')}head();requestAnimationFrame(frame)}
const wake3d=()=>{if(seen&&!document.hidden&&!ticking){ticking=true;last=performance.now();requestAnimationFrame(frame)}};
new IntersectionObserver(l=>{seen=l.at(-1).isIntersecting;wake3d()}).observe(stage);
document.addEventListener('visibilitychange',wake3d);
new ResizeObserver(chart).observe($('wrap'));
const still=text=>{draw3d=null;cv.hidden=true;$('labels').replaceChildren();$('still').hidden=false;$('zoom-in').hidden=$('zoom-out').hidden=true;note.textContent=text};
note.textContent='';stage.classList.remove('waiting');
if(gl)try{draw3d=scene()}catch(e){console.warn(e);still(words.life_nogl)}else still(words.life_nogl);
cv.addEventListener('webglcontextlost',()=>still(words.life_nogl));
$('zoom-in').onclick=()=>zoom(.8);$('zoom-out').onclick=()=>zoom(1.25);
const full=$('full'),fullName=full.title;if(!stage.requestFullscreen)full.hidden=true;
full.onclick=()=>document.fullscreenElement?document.exitFullscreen():stage.requestFullscreen();
document.addEventListener('fullscreenchange',()=>{const n=document.fullscreenElement?full.dataset.exit:fullName;full.title=n;full.setAttribute('aria-label',n)});
go(0);
return{go}}
