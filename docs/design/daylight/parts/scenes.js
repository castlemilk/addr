// The moving picture behind the footer. It draws a single frame from the time it is given,
// so the same code makes the live picture, the still one and the test pictures.
import {AD} from './geo.js';
const {sun,cen,area,hull}=AD,TAU=Math.PI*2,rad=Math.PI/180,{sin,cos,min,max,abs,hypot,floor}=Math;
const hex=h=>[1,3,5].map(i=>parseInt(h.slice(i,i+2),16)),C=Object.fromEntries(Object.entries({ink:'#1c1a45',deep:'#131130',night:'#2b2868',plum:'#575196',mauve:'#9a7fae',peach:'#ffd0bd',gold:'#ffbe5c',sun:'#ffd21f',sky:'#bfe4ff',roof:'#e2583a',leaf:'#3c9460',lot:'#d4ecab',lime:'#f7ffcb',lilac:'#c9c6e4',white:'#ffffff',water:'#1f6fb2',pale:'#8fd0ff',coral:'#ff7a57'}).map(([k,v])=>[k,hex(v)]));
const cl=(v,a=0,b=1)=>v<a?a:v>b?b:v,ss=(a,b,x)=>{const t=cl((x-a)/(b-a));return t*t*(3-2*t)},lerp=(a,b,t)=>a+(b-a)*t,mix=(a,b,t)=>[lerp(a[0],b[0],t),lerp(a[1],b[1],t),lerp(a[2],b[2],t)],css=(c,a=1)=>a>=1?`rgb(${c[0]|0},${c[1]|0},${c[2]|0})`:`rgba(${c[0]|0},${c[1]|0},${c[2]|0},${a<.002?0:a.toFixed(3)})`;
const ramp=(st,x)=>{for(let i=1;i<st.length;i++)if(x<=st[i][0])return mix(st[i-1][1],st[i][1],cl((x-st[i-1][0])/(st[i][0]-st[i-1][0])));return st.at(-1)[1]};
const random=s=>()=>(s=(s*16807)%2147483647)/2147483647;
const vert=(c,a,b,stops)=>{const g=c.createLinearGradient(0,a,0,b);for(const [t,k,o=1] of stops)g.addColorStop(t,css(k,o));return g};
const glow=(c,x,y,r,k,a)=>{const g=c.createRadialGradient(x,y,0,x,y,r);g.addColorStop(0,css(k,a));g.addColorStop(.35,css(k,a*.38));g.addColorStop(1,css(k,0));c.fillStyle=g;c.fillRect(x-r,y-r,r*2,r*2)};
const poly=(c,p)=>{c.moveTo(p[0][0],p[0][1]);for(let i=1;i<p.length;i++)c.lineTo(p[i][0],p[i][1]);c.closePath()};
const stars=(()=>{const r=random(77);return Array.from({length:130},()=>[r(),r(),.5+r()*1.1,r()*9])})();
const starry=(c,W,y0,y1,t,a)=>{if(a<=0)return;for(const [x,y,s,p] of stars){c.fillStyle=css(C.white,a*(.35+.3*sin(t*.7+p))*(1-y*.6));c.fillRect(x*W,y0+(y1-y0)*y,s,s)}};

/* ---------- The sun on the street ---------- */
// Real Mooroolbark roofs and trees, repeated to fill the view. Looking north, so the sun crosses in front.
function street(){
 const L=[],put=(id,x,y,turn)=>{const q=turn?-1:1;for(const o of AD.solids(id)){const p=o.p.map(a=>[a[0]*q+x,a[1]*q+y]),c=[o.c[0]*q+x,o.c[1]*q+y];L.push({...o,p,c,seed:abs(sin(c[0]*12.9+c[1]*78.2)*43758)%1})}};
 // each row is a pair of streets deep; rows further away repeat the blocks turned round
 const RY=[0,132,262,392,530];put('heat',-2,RY[0],0);put('wind',196,RY[0]+2,0);put('wind',-196,RY[0]+4,1);
 put('wind',-20,RY[1]-4,1);put('heat',186,RY[1],1);put('heat',-212,RY[1],0);put('wind',384,RY[1],0);put('wind',-408,RY[1],1);put('heat',388,RY[0],1);put('heat',-392,RY[0],0);
 for(const [k,ids] of [[2,['heat','wind','heat','wind','heat','wind','heat']],[3,['wind','heat','wind','heat','wind','heat','wind','heat','wind']]])ids.forEach((id,i)=>put(id,(i-(ids.length-1)/2)*198+8*k,RY[k],(i+k)%2));
 for(const o of L){o.box=o.k==='roof'?[min(...o.p.map(a=>a[0])),max(...o.p.map(a=>a[0]))]:null;
  if(o.k==='roof'){const k=o.rise<1?.8:.42;o.top=o.p.map(([x,y])=>[o.c[0]+(x-o.c[0])*k,o.c[1]+(y-o.c[1])*k]);o.nr=o.p.map((a,i)=>{const b=o.p[(i+1)%o.p.length],l=hypot(b[0]-a[0],b[1]-a[1])||1;return [(b[1]-a[1])/l,-(b[0]-a[0])/l,l]})}}
 L.sort((a,b)=>b.c[1]-a.c[1]);
 const FAR=78,ROADS=[-68,66,197,327],cars=(()=>{const r=random(9);return Array.from({length:7},(_,i)=>({road:[1,0,1,2,1,2,0][i],dir:i%2?1:-1,v:7+r()*5,o:r()*760,c:[C.roof,C.white,C.lilac,C.sun,C.pale,C.white,C.plum][i]}))})();
 let far=null;const L2=[L.filter(o=>o.c[1]>FAR),L.filter(o=>o.c[1]<=FAR)];
 return (c,o)=>{const {W,H,hour,season,layer,dpr=1}=o;if(!layer)return paint(c,o,3,L);
  // the far half barely changes between frames, so it is kept and redrawn a few times a second
  const key=[W,H,o.top,dpr,season].join();if(!far||far.key!==key||abs(far.hour-hour)>.05){if(!far||far.key!==key)far={key,cv:layer(W*dpr,H*dpr)};far.hour=hour;const f=far.cv.getContext('2d');f.setTransform(dpr,0,0,dpr,0,0);f.clearRect(0,0,W,H);paint(f,{...o,px:0},1,L2[0])}
  c.drawImage(far.cv,0,0,W,H);paint(c,o,2,L2[1])};
 function paint(c,{W,H,top,t,hour,season,px=0},part,L){
  const back=part&1,front=part&2;const s=sun(season,hour),up=s.alt,day=ss(-5,9,up),lowSun=ss(-7,1,up)*(1-ss(6,26,up)),night=1-ss(-9,3,up),am=hour<12.5;
  // camera
  const hor=top+(H-top)*(W<700?.17:.2),cy=-134,cz=31,f=(H-hor)*1.95,shift=px*4,Py=(d,z)=>hor+(cz-z)*f/d;
  const P=(x,y,z=0)=>{const d=max(6,y-cy),q=f/d;return [W/2+(x-shift)*q,hor+(cz-z)*q]};
  // sky, over the page colour
  const horizon=ramp([[-12,C.night],[-4,C.plum],[0,am?[240,160,170]:[238,134,96]],[7,am?C.peach:C.gold],[15,am?[252,228,222]:[255,232,184]],[26,C.sky],[90,C.sky]],up);
  const leaf=mix([42,58,110],C.leaf,day),haze=mix(horizon,leaf,.34),G=mix(mix([38,46,100],C.lot,day),am?C.peach:C.gold,lowSun*.3),gd=mix([34,40,92],C.lime,day);
  if(back){
  c.fillStyle=vert(c,top-(H-top)*.32,hor+2,[[0,horizon,0],[.45,horizon,.42],[1,horizon]]);c.fillRect(0,0,W,hor+2);
  starry(c,W,top*.2,hor,t,night*.9);
  // the sun rides an arc from right to left; the moon takes the night shift
  const rel=((s.az+180)%360)-180,sx=W/2+W*.46*cl(rel/118,-1.1,1.1),sy=hor-cl(up/62,-.3,1)*(hor-top)*.86,R=W<700?17:25;
  if(up>-6){const k=mix(C.coral,C.sun,ss(0,16,up));glow(c,sx,sy,R*(5+3*lowSun),mix(k,C.white,.2),.55*ss(-6,2,up));c.fillStyle=css(k);c.beginPath();c.arc(sx,sy,R,0,TAU);c.fill()}
  if(night>.02){const mx=W*.78,my=lerp(hor,top+(hor-top)*.3,night);glow(c,mx,my,R*4,C.lilac,.3*night);c.fillStyle=css([255,244,214],night);c.beginPath();c.arc(mx,my,R*.72,0,TAU);c.fill();c.fillStyle=css(horizon,night*.9);c.beginPath();c.arc(mx-R*.3,my-R*.16,R*.62,0,TAU);c.fill()}
  // hills
  const hill=(a,h,k,p)=>{c.fillStyle=css(k);c.beginPath();c.moveTo(0,hor+3);for(let x=0;x<=W+12;x+=12){const u=x/W*2.4+p-shift*.0006;c.lineTo(x,hor-h*(H-top)*(.42+.3*sin(u*2.1)+.2*sin(u*4.7+1)+.08*sin(u*11)))}c.lineTo(W+12,hor+3);c.fill()};
  hill(0,.17,mix(horizon,mix(leaf,C.plum,.5),.3),0);hill(1,.1,mix(horizon,leaf,.52),4.1);
  // ground
  c.fillStyle=vert(c,hor,H,[[0,mix(G,haze,.75)],[.16,mix(G,haze,.3)],[.5,G],[1,mix(G,gd,.35)]]);c.fillRect(0,hor,W,H-hor);
  }
  const RD=mix([50,48,108],[205,201,228],day),band=(y,h,k)=>{const a=Py(y+h-cy,0),b=min(H+2,Py(max(y-h,cy+8)-cy,0));c.fillStyle=css(k);c.fillRect(0,a,W,b-a)};
  if(back)for(const y of ROADS){const k=ss(500,120,y);band(y,5.4,mix(G,mix(RD,C.white,.6*day+.08),.5+.4*k));band(y,3.7,mix(G,RD,.5+.5*k))}
  if(back){const m=ROADS[0],e=f/(m-cy);c.fillStyle=css(mix(RD,C.white,.55));for(let x=-150;x<150;x+=9){const a=P(x,m+.12),b=P(x+3.4,m-.12);if(b[0]<0||a[0]>W)continue;c.fillRect(a[0],a[1],b[0]-a[0],b[1]-a[1])}}
  if(back){const ty=Py(470-cy,0),th=(H-top)*.03;c.fillStyle=css(mix(horizon,leaf,.6));c.beginPath();c.moveTo(0,ty);for(let x=0;x<=W+9;x+=9)c.lineTo(x,ty-th*(.75+.35*abs(sin(x*.045))+.3*abs(sin(x*.013+2))));c.lineTo(W+9,ty);c.fill()}
  // shadows: one shape, so overlaps never double up
  const sh=mix([22,20,66],[60,104,92],day),A=.62*ss(1,7,up);
  if(A>.01){const l=1/Math.tan(max(up,5.5)*rad),dx=-sin(s.az*rad)*l,dy=-cos(s.az*rad)*l,mv=(o,k,z)=>o.p.map(([x,y])=>[o.c[0]+(x-o.c[0])*k+dx*z,o.c[1]+(y-o.c[1])*k+dy*z]);c.beginPath();
   for(const o of L){if(o.c[1]>420)continue;const q=o.k==='tree'?hull([...mv(o,.8,o.h*.34),...mv(o,.55,o.h*.9)]):hull([...o.p,...mv(o,1,o.h),[o.c[0]+dx*(o.h+o.rise),o.c[1]+dy*(o.h+o.rise)]]);if(q.every(a=>a[1]<cy+10))continue;const v=q.map(a=>P(a[0],max(a[1],cy+10)));if(area(v)<0)v.reverse();poly(c,v)}
   c.fillStyle=vert(c,hor,H,[[0,sh,A*.25],[.3,sh,A*.8],[1,sh,A]]);c.fill('nonzero')}
  // light on each face
  const S=[sin(s.az*rad)*cos(up*rad),cos(s.az*rad)*cos(up*rad),sin(up*rad)],lit=(x,y,z)=>up<=0?0:max(0,x*S[0]+y*S[1]+z*S[2])*ss(0,8,up),tint=mix(C.white,am?C.peach:C.gold,lowSun*.8),dusk=1-ss(-3,7,up);
  const amb=lerp(.24,.62,day),shade=(k,l)=>{const q=mix(mix(C.ink,k,amb),[k[0]*tint[0]/255,k[1]*tint[1]/255,k[2]*tint[2]/255],cl(l*1.15));return q};
  const awake=hour>12?1-ss(22,24,hour)*.75:.22+.45*ss(4.5,6,hour),lamps=[];
  const fog=y=>ss(230,640,y)*.8;
  let ci=0;const road=cars
   .filter(k=>(ROADS[k.road]>FAR?back:front)).map(k=>{const y=ROADS[k.road]+k.dir*-1.9;return {...k,y,x:((k.o+t*k.v)%760)*k.dir-380*k.dir}}).sort((a,b)=>b.y-a.y);
  const car=k=>{if(k.y-cy<8)return;const q=f/(k.y-cy),[x,y]=P(k.x,k.y),w=4.9*q,h=1.75*q;if(x<-w*8||x>W+w*8)return;
   if(dusk>.05){const g=c.createLinearGradient(x,0,x+k.dir*w*4.6,0);g.addColorStop(0,css([255,240,180],.6*dusk));g.addColorStop(1,css([255,240,180],0));c.fillStyle=g;c.beginPath();c.moveTo(x+k.dir*w*.5,y-h*.45);c.lineTo(x+k.dir*w*4.6,y-h*.9);c.lineTo(x+k.dir*w*4.6,y+h*.75);c.lineTo(x+k.dir*w*.5,y-h*.1);c.fill()}
   c.fillStyle=css(sh,.35*day);c.fillRect(x-w*.5,y-h*.08,w,h*.22);const b=shade(k.c,.5);c.fillStyle=css(b);c.beginPath();c.roundRect(x-w/2,y-h*.72,w,h*.62,h*.2);c.fill();c.beginPath();c.moveTo(x-w*.3,y-h*.68);c.lineTo(x-w*.18,y-h*1.12);c.lineTo(x+w*.17,y-h*1.12);c.lineTo(x+w*.32,y-h*.68);c.fillStyle=css(mix(C.ink,b,.35));c.fill();c.fillStyle=css(C.ink);for(const u of [-.29,.29]){c.beginPath();c.arc(x+w*u,y-h*.1,h*.2,0,TAU);c.fill()}};
  for(const o of L){while(ci<road.length&&road[ci].y>o.c[1])car(road[ci++]);
   const d=o.c[1]-cy;if(d<16)continue;const q=f/d,x0=W/2+(o.c[0]-shift)*q;if(x0<-24*q||x0>W+24*q)continue;const fg=fog(o.c[1]),T=k=>css(mix(k,horizon,fg)),n=o.p.length;
   if(o.k==='tree'){const lf=mix(C.leaf,o.seed>.8?[120,170,80]:[42,120,86],o.seed),r=o.r*q,b=P(o.c[0],o.c[1]),z=o.h*q;if(d<330){c.strokeStyle=T(shade([120,84,70],.1));c.lineWidth=max(.8,o.r*.16*q);c.beginPath();c.moveTo(b[0],b[1]);c.lineTo(b[0],b[1]-z*.6);c.stroke()}
    const sway=sin(t*.9+o.seed*9)*.012*z,lx=cl(S[0],-1,1)*.2,blob=(k,w,h,y,e=0)=>{c.fillStyle=T(k);c.beginPath();c.ellipse(b[0]+sway*(y/z)+e*r,b[1]-y,r*w,h,0,0,TAU);c.fill()},hh=max(z*.3,r*.55);
    blob(shade(lf,0),1,hh,z*.62);blob(shade(lf,.32*lit(0,0,1)+.12),.84,hh*.8,z*.72,lx);if(d<330)blob(shade(mix(lf,C.lime,.2),lit(0,0,1)*.9),.55,hh*.48,z*.86,lx*1.6);continue}
   // walls facing us, then windows, then the roof
   const wall=mix(C.lilac,C.white,.35+.5*o.seed),base=o.rise<1?[176,172,214]:o.own||o.seed<.52?C.roof:o.seed<.74?[178,92,84]:o.seed<.9?[112,108,160]:[232,150,110];
   for(let i=0;i<n;i++){const [nx,ny,l]=o.nr[i];if(ny>=-.05)continue;const a=o.p[i],b=o.p[(i+1)%n];if(a[1]<cy+8||b[1]<cy+8)continue;c.fillStyle=T(shade(wall,lit(nx,ny,0)+.08));c.beginPath();poly(c,[P(...a),P(...b),P(...b,o.h),P(...a,o.h)]);c.fill();
    if(ny<-.6&&l>4&&o.rise>1&&d<460){const m=min(4,floor(l/3.6));for(let j=0;j<m;j++){const e=(o.seed*97+i*3.7+j*5.3)%1,u=(j+.5)/m,w=.62/l,flip=(sin(t*.045*(.6+e)+e*40)+1)/2,on=dusk*(e<awake*.8?ss(.12,.2,flip):0),A0=[lerp(a[0],b[0],u-w),lerp(a[1],b[1],u-w)],B0=[lerp(a[0],b[0],u+w),lerp(a[1],b[1],u+w)],k=mix(mix(shade([110,120,170],.3),mix(C.sky,horizon,.4),.3*day),e>.92?C.pale:[255,214,96],on);c.fillStyle=T(k);c.beginPath();poly(c,[P(...A0,.9),P(...B0,.9),P(...B0,2.3),P(...A0,2.3)]);c.fill();if(on>.4&&d<300)lamps.push([(P(...A0,1.5)[0]+P(...B0,1.5)[0])/2,P(...A0,1.2)[1],3.4*q,.24*on])}}}
   const Z=o.h+o.rise;for(let k=0;k<2;k++)for(let i=0;i<n;i++){const [nx,ny]=o.nr[i];if((ny>0)===(k===1))continue;const a=o.p[i],b=o.p[(i+1)%n],a2=o.top[i],b2=o.top[(i+1)%n];c.beginPath();poly(c,[P(...a,o.h),P(...b,o.h),P(...b2,Z),P(...a2,Z)]);c.fillStyle=T(shade(base,lit(nx*.42,ny*.42,.9)));c.fill();if(d<260){c.strokeStyle=T(shade(mix(base,C.white,.3),lit(0,0,1)));c.lineWidth=.6;c.stroke()}}
   c.beginPath();poly(c,o.top.map(a=>P(...a,Z)));c.fillStyle=T(shade(base,lit(0,0,1)));c.fill()}
  while(ci<road.length)car(road[ci++]);
  c.globalCompositeOperation='lighter';for(const [x,y,r,a] of lamps)glow(c,x,y,r,[255,190,80],a);
  if(dusk>.03)for(const y of ROADS){if(y-cy<12||!(y>FAR?back:front))continue;const q=f/(y-cy);for(let x=-380;x<=380;x+=38){const p=P(x+(y%38),y+5.6);if(p[0]<-60||p[0]>W+60)continue;const [,hy]=P(x,y+5.6,6.4);glow(c,p[0],p[1],9*q,[255,205,110],.26*dusk);glow(c,p[0],hy,min(26,2*q),[255,226,150],.8*dusk)}}
  c.globalCompositeOperation='source-over'}}

export {street};
