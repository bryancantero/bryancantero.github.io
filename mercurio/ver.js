// Ver el mercurio: orbitales, espectro y gota. Los datos vienen de orbitales-datos.js, que escribe orbitales_hg.py.
{
const D=self.HG_ORBITALES;
const $=i=>document.getElementById('vm-'+i),vista=$('v'),raiz=document.documentElement,T=(es,en)=>`<span lang="es">${es}</span><span lang="en">${en}</span>`,TX=(at,es,en)=>`<text ${at} lang="es">${es}</text><text ${at} lang="en">${en}</text>`,
// Los colores viven en el estilo de la página, uno para cada modo; aquí se leen para WebGL.
col=n=>getComputedStyle(vista).getPropertyValue(n).trim(),oscuro=()=>raiz.dataset.theme==='dark',still=matchMedia('(prefers-reduced-motion:reduce)').matches;
const N=26000,G=D.r.length,occ=D.names.filter(n=>n!='6p'),shellE=[2,8,18,32,18,2];
const pretty=n=>n=='todo'?T('Átomo completo','Whole atom'):n;
const M={0:[['s',()=>1,1]],1:[['p z',(x,y,z)=>y,1],['p x',(x,y,z)=>x,1],['p y',(x,y,z)=>z,1]],
2:[['d z²',(x,y,z)=>(3*y*y-1)/2,1],['d x²−y²',(x,y,z)=>x*x-z*z,1],['d xz',(x,y,z)=>2*x*y,1]],
3:[['f z³',(x,y,z)=>(5*y*y*y-3*y)/2,1],['f xyz',(x,y,z)=>x*y*z*5.196,1],['f x³−3xy²',(x,y,z)=>x*x*x-3*x*z*z,1]]};
// CDF inversa a partir de P(r)
const cdf={};for(const s of[0,1])for(const n of D.names){const p=D.o[n].P[s],c=[0];for(let i=1;i<G;i++)c[i]=c[i-1]+(p[i]*p[i]+p[i-1]*p[i-1])/2*(D.r[i]-D.r[i-1]);cdf[n+s]=c.map(v=>v/c[G-1])}
const quant=(n,s,u)=>{const c=cdf[n+s];let a=0,b=G-1;while(b-a>1){const m=a+b>>1;c[m]<u?a=m:b=m}return D.r[a]+(D.r[b]-D.r[a])*(u-c[a])/((c[b]-c[a])||1)};
const sgn=(n,s,r)=>D.o[n].nodes[s].filter(q=>q<r).length%2?-1:1;
let cur='6s',mode=1,t=1,cut=0,W=1,rx=.35,ry=.6;
const cv=$('orb'),gl=cv.getContext('webgl',{antialias:true});
const prog=(g,v,f)=>{const p=g.createProgram();for(const[k,s]of[[g.VERTEX_SHADER,v],[g.FRAGMENT_SHADER,f]]){const h=g.createShader(k);g.shaderSource(h,s);g.compileShader(h);if(!g.getShaderParameter(h,g.COMPILE_STATUS))console.error(g.getShaderInfoLog(h));g.attachShader(p,h)}g.linkProgram(p);g.useProgram(p);return p};
let P,buf;const U={};
if(gl){P=prog(gl,`attribute vec3 a,b,ca,cb;uniform float t,W,asp,px,cut,lav;uniform vec2 rot;varying vec3 c;varying float al;
void main(){vec3 p=mix(a,b,t)/W;float s=sin(rot.y),k=cos(rot.y);p=vec3(k*p.x+s*p.z,p.y,k*p.z-s*p.x);s=sin(rot.x);k=cos(rot.x);p=vec3(p.x,k*p.y-s*p.z,s*p.y+k*p.z);
float w=1.-p.z*.22;c=t<.5?ca:cb;al=cut>.5?(abs(p.z)<.07?.95:0.):clamp(.42+p.z*.25,.12,.75);
gl_Position=vec4(p.x*.92/max(asp,1.)/w,p.y*.92*min(asp,1.)/w,0.,w>.1&&al>0.?1.:-1.);gl_PointSize=lav>.5?px*26./max(w,.4):px*(cut>.5?1.7:1.)/max(w,.4);if(lav>.5)al=cut>.5?0.:1.;}`,
`precision mediump float;uniform mediump float tenue;varying vec3 c;varying float al;void main(){float d=length(gl_PointCoord-.5);if(d>.5||al<=0.)discard;float a=tenue>0.?tenue*smoothstep(.5,.05,d):al*smoothstep(.5,.3,d);gl_FragColor=vec4(c*a,a);}`);
buf=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,buf);['a','b','ca','cb'].forEach((n,i)=>{const l=gl.getAttribLocation(P,n);gl.enableVertexAttribArray(l);gl.vertexAttribPointer(l,3,gl.FLOAT,false,48,i*12)});
for(const n of['t','W','asp','px','cut','rot','lav','tenue'])U[n]=gl.getUniformLocation(P,n);gl.enable(gl.BLEND);gl.blendFunc(gl.ONE,gl.ONE_MINUS_SRC_ALPHA)}
else cv.parentNode.insertAdjacentHTML('beforeend',`<p style="position:absolute;top:40%">${T('Este navegador no tiene WebGL activo, así que no puede mostrar la vista 3D. Lo demás funciona.','WebGL is off in this browser, so the 3D view cannot be shown. The rest works.')}</p>`);
const hex=h=>[1,3,5].map(i=>parseInt(h.slice(i,i+2),16)/255);
let base=1;
function build(){const A=new Float32Array(N*12),all=cur=='todo',cP=hex(col('--pos')),cN=hex(col('--neg')),capa=shellE.map((_,i)=>hex(col('--s'+(i+1)))),Y=all?null:M[D.o[cur].l][$('mSel').value|0][1];
 const bag=[];if(all)for(const n of occ)for(let i=0;i<2*(2*D.o[n].l+1);i++)bag.push(n);
 for(let i=0;i<N;i++){let x,y,z,f=1;for(;;){z=2*Math.random()-1;const h=6.2832*Math.random(),q=Math.sqrt(1-z*z);x=q*Math.cos(h);y=q*Math.sin(h);if(all)break;f=Y(x,y,z);if(Math.random()<f*f)break}
  const n=all?bag[i%80]:cur,u=Math.random();
  for(const s of[0,1]){const r=quant(n,s,u);A.set([x*r,y*r,z*r],i*12+s*3);A.set(all?capa[n[0]-1]:f*sgn(n,s,r)>0?cP:cN,i*12+6+s*3)}}
 if(gl)gl.bufferData(gl.ARRAY_BUFFER,A,gl.STATIC_DRAW);
 base=all?quant('5d',0,.9):Math.max(quant(cur,0,.97),quant(cur,1,.97))}
function draw(){W=base/2**(+$('zoom').value);const d=Math.min(devicePixelRatio||1,2),w=cv.clientWidth,h=cv.clientHeight;if(!w)return;
 if(cv.width!=(w*d|0)||cv.height!=(h*d|0)){cv.width=w*d|0;cv.height=h*d|0}
 if(gl){gl.viewport(0,0,cv.width,cv.height);gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT);gl.uniform1f(U.t,t);gl.uniform1f(U.W,W);gl.uniform1f(U.asp,w/h);gl.uniform1f(U.px,(d>1?1.9:2.5)*d);gl.uniform1f(U.cut,cut);gl.uniform2f(U.rot,rx,ry);if(!cut){gl.uniform1f(U.lav,1);gl.uniform1f(U.tenue,.028);gl.drawArrays(gl.POINTS,0,N/8)}gl.uniform1f(U.lav,0);gl.uniform1f(U.tenue,0);gl.drawArrays(gl.POINTS,0,N)}
 const per=Math.min(w,h)/2*.92/W;let b=10**Math.floor(Math.log10(110/per));for(const k of[5,2])if(b*k*per<=130){b*=k;break}
 $('barI').style.width=b*per+'px';$('barT').textContent=(b<.01?(b*100).toPrecision(1)+' pm':+b.toPrecision(1)+' Å')}
let raf=0,last=0,vis=true,touched=still;
function loop(ts){const dt=Math.min(50,ts-last||16);last=ts;let go=false;if(t!=mode){const k=dt/(still?1:900);t=mode?Math.min(1,t+k):Math.max(0,t-k);go=true}
 if(!touched&&vis){ry+=dt*.00022;go=true}draw();raf=go?requestAnimationFrame(loop):0}
const kick=()=>{if(!raf){last=0;raf=requestAnimationFrame(loop)}};
const io=new IntersectionObserver(e=>{vis=e[0].isIntersecting;if(vis)kick()});io.observe(cv);
let drag=null;cv.onpointerdown=e=>{drag=[e.clientX,e.clientY];touched=true;cv.setPointerCapture(e.pointerId)};
cv.onpointermove=e=>{if(!drag)return;ry+=(e.clientX-drag[0])*.008;rx+=(e.clientY-drag[1])*.008;drag=[e.clientX,e.clientY];kick()};cv.onpointerup=cv.onpointercancel=()=>drag=null;
const say={'6s':T('El orbital externo. Aquí van los dos electrones con los que el Hg podría enlazarse. Sin relatividad se hincha: compara los dos botones.','The outer orbital. It holds the two electrons Hg could bond with. Without relativity it swells: compare the two buttons.'),
'5d':T('La capa llena que queda justo debajo del 6s. Con relatividad se estira un poco, porque el 6s y los demás s, más pegados al núcleo, lo apantallan mejor.','The filled shell just below 6s. With relativity it stretches a little, because 6s and the other s orbitals sit closer to the nucleus and shield it better.'),
'6p':T('Está vacío en el átomo en reposo. Cuando la lámpara excita al Hg, un electrón 6s sube aquí, y al bajar emite luz.','Empty in the atom at rest. When a lamp excites Hg, a 6s electron jumps here, and it emits light on the way down.'),
'1s':T('El más cercano al núcleo. Es el orbital que más se encoge en porcentaje.','The closest to the nucleus. It is the orbital that shrinks most in percentage.'),
'4f':T('Catorce electrones escondidos muy adentro.','Fourteen electrons hidden deep inside.'),
todo:T('Los 80 electrones juntos, coloreados por capa. Casi todos viven muy cerca del núcleo; la capa externa es apenas un velo.','All 80 electrons together, coloured by shell. Almost all of them live very close to the nucleus; the outer shell is barely a veil.')};
const fmt=(v,d)=>v.toFixed(d).replace('-','−'),sig=v=>fmt(v,v<.1?4:v<1?3:2);
function text(){const all=cur=='todo',o=D.o[cur];$('name').innerHTML=all?T('Átomo completo','Whole atom'):T('Orbital '+cur,cur+' orbital');$('blurb').innerHTML=say[cur]||T('Un orbital interno, ya lleno. No participa en los enlaces.','An inner orbital, already full. It takes no part in bonding.');
 $('mWrap').style.display=all||!o.l?'none':'';
 $('key').innerHTML=all?shellE.map((e,i)=>`${T('capa','shell')} ${i+1}: ${e} e⁻<b style="background:var(--s${i+1})"></b>`).join('<br>'):`${T('signo','sign')} +<b style="background:var(--pos)"></b><br>${T('signo','sign')} −<b style="background:var(--neg)"></b>`;
 if(all)$('nums').innerHTML=`<div><b>80</b>${T('electrones','electrons')}</div><div><b>6</b>${T('capas','shells')}</div><div><b class="cfg">[Xe] 4f¹⁴ 5d¹⁰ 6s²</b>${T('configuración','configuration')}</div>`;
 else{const s=mode;$('nums').innerHTML=`<div><b>${sig(o.rm[s])} Å</b>${T('radio medio','mean radius')}</div><div><b>${fmt(o.e[s],Math.abs(o.e[s])<100?2:0)} eV</b>${T('energía del orbital','orbital energy')}</div><div><b>${o.nodes[s].length} + ${o.l}</b>${T('nodos radiales + angulares','radial + angular nodes')}</div>`}
 for(const b of vista.querySelectorAll('[data-o]'))b.setAttribute('aria-pressed',b.dataset.o==cur);
 $('rel').setAttribute('aria-pressed',!!mode);$('nr').setAttribute('aria-pressed',!mode);radial()}
function radial(){const n=cur=='todo'?'6s':cur,o=D.o[n],sv=$('rad'),w=sv.clientWidth,H=270,L=38,B=228,X=Math.max(quant(n,0,.995),quant(n,1,.995));if(!w)return;let mx=0;for(const s of[0,1])for(const p of o.P[s])mx=Math.max(mx,p*p);
 const tick=(m,k)=>{const q=10**Math.floor(Math.log10(m/k)),st=[1,2,5,10].map(z=>z*q).find(z=>m/z<=k+1);return Array.from({length:Math.floor(m/st+1e-9)+1},(_,i)=>+(i*st).toPrecision(4))};
 const x=r=>L+r/X*(w-L-4),y=v=>B-v/mx*(B-12),path=s=>{let d='';for(let i=0;i<G&&D.r[i]<=X;i++)d+=(d?'L':'M')+x(D.r[i]).toFixed(1)+' '+y(o.P[s][i]**2).toFixed(1);return d};
 $('radT').innerHTML=T(`Dónde está el electrón ${n}`,`Where the ${n} electron is`);
 sv.innerHTML=tick(mx,4).map(v=>`<line x1="${L}" x2="${w}" y1="${y(v)}" y2="${y(v)}" style="stroke:var(--line)"/><text x="${L-6}" y="${y(v)+4}" text-anchor="end">${v}</text>`).join('')+tick(X,5).map(v=>`<text x="${x(v)}" y="${B+18}" text-anchor="middle">${v}</text>`).join('')+TX(`x="${w}" y="${B+37}" text-anchor="end"`,"distancia al núcleo (Å); eje vertical en 1/Å","distance from the nucleus (Å); vertical axis in 1/Å")+`<path d="${path(0)}" fill="none" style="stroke:var(--grow)" stroke-width="2" stroke-dasharray="6 5"/><path d="${path(1)}" fill="none" style="stroke:var(--ink)" stroke-width="2.5"/>`}
function choose(n){cur=n;const o=D.o[n];$('mSel').innerHTML=o?M[o.l].map((m,i)=>`<option value="${i}">${m[0]}</option>`).join(''):'';$('zoom').value=0;build();text();kick()}
$('pick').innerHTML=['6s','5d','6p','4f','1s','todo'].map(n=>`<button data-o="${n}">${pretty(n)}</button>`).join('');
const pc=n=>100*(D.o[n].rm[1]/D.o[n].rm[0]-1),worst=Math.max(...occ.map(n=>-pc(n)));
$('cmp').innerHTML=D.names.map(n=>{const v=pc(n),w=Math.abs(v)/worst*76;return`<button data-o="${n}"><span>${n}</span><span class="trk"><i style="width:${w}%;${v<0?`left:${78-w}%;background:var(--ink)`:'left:78%;background:var(--grow)'}"></i></span><span>${v>0?'+':''}${fmt(v,1)} %</span></button>`}).join('');
for(const b of vista.querySelectorAll('[data-o]'))b.onclick=()=>{choose(b.dataset.o);if(b.closest('#cmp')&&cv.getBoundingClientRect().bottom<80)$('radT').scrollIntoView({block:'center',behavior:still?'auto':'smooth'})};
$('rel').onclick=()=>{mode=1;text();kick()};$('nr').onclick=()=>{mode=0;text();kick()};
$('cut').onclick=()=>{cut=1-cut;$('cut').setAttribute('aria-pressed',!!cut);kick()};$('zoom').oninput=kick;$('mSel').onchange=()=>{build();kick()};
$('ie').innerHTML=[[T('Calculado sin relatividad','Calculated without relativity'),6.82,''],[T('Calculado con relatividad','Calculated with relativity'),8.51,''],[T('Medido','Measured'),10.44,'background:var(--grow)']].map(([a,v,c])=>`<div><p><span>${a}</span><b>${v.toFixed(2)} eV</b></p><i style="width:${v/10.44*100}%;${c}"></i></div>`).join('');
// espectro
const rgb=l=>{let r=0,g=0,b=0;if(l<440){r=(440-l)/60;b=1}else if(l<490){g=(l-440)/50;b=1}else if(l<510){g=1;b=(510-l)/20}else if(l<580){r=(l-510)/70;g=1}else if(l<645){r=1;g=(645-l)/65}else r=1;const k=l<420?.4+.6*(l-380)/40:l>700?.35+.65*(780-l)/80:1;return`rgb(${[r,g,b].map(v=>Math.round(255*(Math.max(0,v)*k)**.8))})`};
const all=[[253.65,1000],[265.20,25],[265.37,40],[296.73,250],[302.15,70],[312.57,90],[313.15,80],[313.18,80],[365.02,600],[365.48,70],[366.33,50],[404.66,400],[433.92,60],[434.75,100],[435.83,1000],[546.07,500],[576.96,50],[579.07,60],[708.19,25]];
const sx=l=>(l-240)/500*100;
$('spec').innerHTML=`<em style="left:0">${T("ultravioleta","ultraviolet")}</em><em style="left:${sx(380)}%">visible</em>`+all.map(([l,I])=>l<380?`<i class="uv" style="left:${sx(l)}%;top:44px;opacity:${.35+.65*Math.sqrt(I/1000)}"></i>`:`<i style="left:${sx(l)}%;top:44px;background:${rgb(l)};opacity:${.4+.6*Math.sqrt(I/1000)};box-shadow:0 0 ${4+I/60}px ${rgb(l)}"></i>`).join('')+[300,400,500,600,700].map(l=>`<span style="left:${sx(l)}%">${l}${l==700?' nm':''}</span>`).join('');
const lv={g:[0,0,'6s² ¹S₀'],p0:[4.6674,1,'³P₀'],p1:[4.8865,1,'³P₁'],p2:[5.4606,1,'³P₂'],s1:[6.7037,4,'6s6p ¹P₁'],t:[7.7305,2,'6s7s ³S₁'],d1:[8.8445,3,''],d3:[8.8563,3,''],d2a:[8.8441,3,'6s6d'],d2b:[8.8520,3,'']};
const L=[[253.65,4.8865,'p1','g',1000,['La famosa línea germicida, en el ultravioleta. Junta un estado triplete con uno singlete, algo casi prohibido: el Hg lo permite por su fuerte acoplamiento espín-órbita.','The well-known germicidal line, in the ultraviolet. It joins a triplet state to a singlet one, which is almost forbidden: Hg allows it because of its strong spin-orbit coupling.']],[296.73,4.1771,'d1','p0',250,['','']],[365.02,3.3957,'d3','p2',600,['','']],[404.66,3.0630,'t','p0',400,['Violeta. Con la azul y la verde forma un trío: las tres salen del mismo nivel y caen a ³P₀, ³P₁ y ³P₂.','Violet. It forms a trio with the blue and green lines: all three leave the same level and drop to ³P₀, ³P₁ and ³P₂.']],[435.83,2.8439,'t','p1',1000,['Azul, de las más intensas. Mismo nivel de partida que la violeta y la verde.','Blue, one of the strongest. Same starting level as the violet and green lines.']],[546.07,2.2698,'t','p2',500,['Verde. Mismo nivel de partida que la violeta y la azul.','Green. Same starting level as the violet and blue lines.']],[576.96,2.1483,'d2b','s1',50,['Una de las dos líneas amarillas, que están muy juntas.','One of the two yellow lines, which sit very close together.']],[579.07,2.1405,'d2a','s1',60,['La otra línea amarilla.','The other yellow line.']]];
const nm=k=>k[0]=='d'?'6d':lv[k][2].split(' ').pop();let sel=4;
$('lines').tBodies[0].innerHTML=L.map((l,i)=>`<tr data-i="${i}"><td><button type="button"><b style="background:${l[0]<380?'repeating-linear-gradient(var(--soft) 0 3px,transparent 3px 6px)':rgb(l[0])}"></b>${l[0].toFixed(1)} nm</button></td><td>${l[1].toFixed(2)} eV</td><td>${nm(l[2])} → ${nm(l[3])}</td><td class="hide">${l[4]}</td></tr>`).join('');
function levels(){const sv=$('lev'),w=sv.clientWidth,H=430,y=e=>H-24-e/10.8*(H-40),cw=w/5,x=c=>c*cw+cw/2,hw=cw*.36,k=L[sel];if(!w)return;
 let s=`<line x1="0" x2="${w}" y1="${y(10.4375)}" y2="${y(10.4375)}" style="stroke:var(--grow)" stroke-dasharray="4 4"/>`+TX(`x="0" y="${y(10.4375)-7}"`,"10.44 eV: el electrón escapa","10.44 eV: the electron escapes");
 L.forEach((l,i)=>{const a=lv[l[2]],b=lv[l[3]],on=i==sel,x1=x(a[1])+(a[1]<b[1]?hw*.6:-hw*.6),x2=x(b[1])+(a[1]<b[1]?-hw*.6:hw*.6);s+=`<line x1="${x1}" y1="${y(a[0])}" x2="${x2}" y2="${y(b[0])}" style="stroke:${l[0]<380?'var(--soft)':`color-mix(in srgb,${rgb(l[0])} var(--tinta),#17160f)`}" stroke-width="${on?4:1.5}" opacity="${on?1:.4}" ${l[0]<380?'stroke-dasharray="6 4"':''}/>`});
 for(const q in lv){const[e,c,n]=lv[q];s+=`<line x1="${x(c)-hw}" x2="${x(c)+hw}" y1="${y(e)}" y2="${y(e)}" style="stroke:var(--ink)" stroke-width="2"/>`;if(n){const P=q[0]=='p';s+=P?`<text text-anchor="end" x="${x(c)-hw-4}" y="${y(e)+{p0:12,p1:1,p2:0}[q]}">${n}</text>`:`<text x="${x(c)}" y="${y(e)+(q=='g'?18:-8)}" text-anchor="middle">${n}</text>`}}
 sv.innerHTML=s;$('lvT').innerHTML=T(`${k[0].toFixed(1)} nm: el electrón baja de ${nm(k[2])} a ${nm(k[3])} y suelta ${k[1].toFixed(2)} eV. ${k[5][0]}`,`${k[0].toFixed(1)} nm: the electron drops from ${nm(k[2])} to ${nm(k[3])} and releases ${k[1].toFixed(2)} eV. ${k[5][1]}`);
 [...$('lines').tBodies[0].rows].forEach((r,i)=>r.classList.toggle('on',i==sel))}
$('lines').tBodies[0].onclick=e=>{const r=e.target.closest('tr');if(r){sel=+r.dataset.i;levels()}};
// gota
const dc=$('drop'),g2=dc.getContext('webgl',{alpha:true});let dv=false,dr=0,pintaGota=()=>{};
if(g2){const p=prog(g2,'attribute vec2 a;void main(){gl_Position=vec4(a,0.,1.);}',`precision highp float;uniform vec2 R;uniform float T;uniform float O;
float el(vec3 p,vec3 c,vec3 r){vec3 q=(p-c)/r;return (length(q)-1.)*min(r.x,min(r.y,r.z));}
float sm(float a,float b,float k){float h=max(k-abs(a-b),0.)/k;return min(a,b)-h*h*k*.25;}
float f(vec3 p){float d=el(p,vec3(-.35,.3,0.),vec3(1.05,.36,.8));
d=sm(d,el(p,vec3(1.25-.35*sin(T*.5),.25,.25),vec3(.55,.3,.5)),.35);
d=sm(d,el(p,vec3(-1.75+.3*sin(T*.37),.2,.35),vec3(.36,.24,.34)),.3);
d=min(d,el(p,vec3(2.2,.15,-.3),vec3(.2,.16,.2)));d=min(d,el(p,vec3(-.9,.11,1.25),vec3(.14,.115,.14)));return min(d,el(p,vec3(.95,.13,1.15),vec3(.17,.135,.17)));}
vec3 sky(vec3 d){float h=d.y;vec3 c=mix(mix(vec3(.86,.80,.66),vec3(.16,.15,.13),smoothstep(-.05,.95,h)),mix(vec3(.10,.095,.075),vec3(.42,.40,.34),smoothstep(-.1,.9,h)),O);
float b=smoothstep(.32,.36,h)*smoothstep(.72,.68,h)*smoothstep(-.75,-.7,d.x)*smoothstep(.12,.07,d.x)*step(0.,-d.z+.9);c=mix(c,vec3(1.,.99,.95),b);
c=mix(c,mix(vec3(.62,.02,.10),vec3(.9,.08,.22),O),.55*smoothstep(.55,.95,d.x)*smoothstep(-.1,.3,h));return c;}
float som(vec3 p){return (1.-smoothstep(-.02,.34,f(p+vec3(0.,.02,0.))))*.5;}
vec3 fl(vec3 p){vec3 g=mix(vec3(.98,.955,.86),vec3(.03,.028,.02),O);return g*(1.-som(p));}
void main(){vec2 u=(2.*gl_FragCoord.xy-R)/R.y;float z=max(1.,1.75/(R.x/R.y));vec3 o=vec3(0.,2.2,5.2)*z,w=normalize(vec3(0.,.25,0.)-o),r=normalize(cross(w,vec3(0.,1.,0.))),v=cross(r,w),d=normalize(u.x*r+u.y*v+3.6*w);
float t=2.5*z;float h;bool hit=false;for(int i=0;i<70;i++){h=f(o+d*t);if(h<.002){hit=true;break;}t+=h*.85;if(t>12.*z)break;}
float tf=-o.y/d.y;vec3 c;if(hit&&(tf<0.||t<tf+.02)){vec3 p=o+d*t;vec2 e=vec2(.002,0.);vec3 n=normalize(vec3(f(p+e.xyy)-f(p-e.xyy),f(p+e.yxy)-f(p-e.yxy),f(p+e.yyx)-f(p-e.yyx)));
vec3 q=reflect(d,n);c=q.y<0.?mix(fl(p+q*(p.y/max(-q.y,.05))),sky(vec3(q.x,0.,q.z)),.35):sky(q);float F=.72+.28*pow(1.-max(dot(-d,n),0.),5.);gl_FragColor=vec4(pow(c*F*vec3(.96,.98,1.),vec3(.4545)),1.);}
else{float a=d.y<0.?som(o+d*tf):0.;gl_FragColor=vec4(vec3(.09,.086,.06)*(1.-O)*a,a);}}`);
g2.bindBuffer(g2.ARRAY_BUFFER,g2.createBuffer());g2.bufferData(g2.ARRAY_BUFFER,new Float32Array([-1,-1,3,-1,-1,3]),g2.STATIC_DRAW);const l=g2.getAttribLocation(p,'a');g2.enableVertexAttribArray(l);g2.vertexAttribPointer(l,2,g2.FLOAT,false,0,0);
const uR=g2.getUniformLocation(p,'R'),uT=g2.getUniformLocation(p,'T'),uO=g2.getUniformLocation(p,'O');
const paint=ts=>{if(!dc.clientWidth){dr=0;return}const k=Math.min(1,900/dc.clientWidth);const w=dc.clientWidth*k|0,h=dc.clientHeight*k|0;if(dc.width!=w||dc.height!=h){dc.width=w;dc.height=h}g2.viewport(0,0,w,h);g2.uniform2f(uR,w,h);g2.uniform1f(uO,oscuro()?1:0);g2.uniform1f(uT,still?1:ts/1000);g2.drawArrays(g2.TRIANGLES,0,3);dr=dv&&!still?requestAnimationFrame(paint):0};
const io2=new IntersectionObserver(e=>{dv=e[0].isIntersecting;if(dv&&!dr)dr=requestAnimationFrame(paint)});io2.observe(dc);pintaGota=()=>{if(dv&&!dr)dr=requestAnimationFrame(paint)}}
const ro=new ResizeObserver(()=>{radial();levels();kick();pintaGota()});ro.observe(vista);
new MutationObserver(()=>{build();kick();pintaGota()}).observe(raiz,{attributes:true,attributeFilter:['data-theme']});
choose('6s');levels();
}
