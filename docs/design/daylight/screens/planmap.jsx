import {AD} from '../parts/light.js';
import {useMemo} from 'react';import {Source} from '../parts/index.jsx';
/* One sample block, traced from the sample aerial photo. 0 to 100 across the photo, about 0.46 m to a step. North is up. */
export const M=.457;
export const MAIN=[[34.4,32],[51.9,32],[51.9,35.6],[66.4,35],[66.4,63.3],[59.1,63.8],[59.1,65.3],[49.7,65.3],[49.7,61.4],[47.5,61.4],[47.5,63.6],[34.2,63.6]];
export const FACE=[{n:'North',az:0,p:[[34.4,32],[51.9,32],[51.9,35.6],[66.4,35],[54.7,47.3],[52.8,45.5],[47.7,45.5]]},{n:'West',az:270,p:[[34.4,32],[47.7,45.5],[41.3,53.6],[34.3,63.4]]},{n:'East',az:90,p:[[66.4,35],[66.4,63.3],[58,54],[58,51.7],[54.7,47.3]]},{n:'Middle',az:180,p:[[47.7,45.5],[52.8,45.5],[58,51.7],[58,54],[49.7,61.4],[47.5,61.4],[41.3,53.6]]},{n:'South-west',az:180,p:[[41.3,53.6],[47.5,61.4],[47.5,63.6],[34.3,63.4]]},{n:'South-east',az:180,p:[[58,54],[66.4,63.3],[59.1,63.8],[59.1,65.3],[49.7,65.3],[49.7,61.4]]}];
export const RIDGES=[{kind:'ridge',p:[[47.7,45.5],[52.8,45.5]]},{kind:'ridge',p:[[58,54],[49.7,61.4]]},{kind:'hip',p:[[34.4,32],[47.7,45.5]]},{kind:'hip',p:[[66.4,35],[54.7,47.3]]},{kind:'hip',p:[[52.8,45.5],[58,51.7]]},{kind:'hip',p:[[47.7,45.5],[41.3,53.6]]},{kind:'hip',p:[[41.3,53.6],[34.3,63.4]]},{kind:'valley',p:[[41.3,53.6],[47.5,61.4]]},{kind:'hip',p:[[58,54],[66.4,63.3]]}];
export const LOT=[[28.4,2.5],[72.2,2.5],[72.2,85],[28.4,85]];
export const NEXT=[[[0,34.5],[21.2,33],[21.2,66.2],[0,64.3]],[[78.8,28.3],[100,28.3],[100,66],[82,66],[79,63.3]]],SHEDS=[[[20.5,11.4],[26.6,11.4],[26.6,17.7],[20.5,17.7]],[[55.5,3.9],[61.4,3.9],[61.4,11],[55.5,11]]];
export const SOLAR=[[14.3,41.5],[19.8,41.7],[19.8,51.9],[14.3,51.7]],POOL=[[51.4,14.8],[59.7,14.8],[59.7,28.8],[51.4,28.8]],PAVE=[[48.4,11],[61.6,11],[61.6,30.6],[48.4,30.6]],DRIVE=[[56.6,65.4],[66.2,64.2],[65.5,93],[57,93]],CARS=[[[12.5,70.3],[16.1,70.3],[16.1,78.1],[12.5,78.1]],[[86.4,68.3],[90.2,68.3],[90.2,76.7],[86.4,76.7]]];
export const TREES=[[25.8,75,7,8],[33.6,68.4,4,4.5],[9.7,88,6,7],[39,88,6.5,7.5],[79,88.5,5.5,6],[69.5,9,8,11],[68.7,50.8,2.9,3.5],[32.7,10.2,3,4],[22.5,24,4.5,6],[31.5,19.5,2.8,3.5],[53,71,3.6,3],[94,17,6,8],[2,21,4,6]];
export const blob=([x,y,r],k=1)=>Array.from({length:16},(_,i)=>{const a=i*Math.PI/8,q=r*k*(1+.13*Math.sin(i*2.7+x)+.08*Math.cos(i*4.1+y));return [+(x+q*Math.cos(a)).toFixed(1),+(y+q*Math.sin(a)).toFixed(1)]});
const D=p=>'M'+p.map(q=>q.join(' ')).join('L')+'Z',inn=(x,y,p)=>AD.inside(x,y,p);
const toward=(s,h)=>{const q=AD.sun(s,h);if(q.alt<4)return null;const k=1/Math.tan(q.alt*Math.PI/180)/M;return [-Math.sin(q.az*Math.PI/180)*k,Math.cos(q.az*Math.PI/180)*k]};
const seg=(x,y,a,b)=>{const u=b[0]-a[0],v=b[1]-a[1],l=u*u+v*v||1,t=Math.max(0,Math.min(1,((x-a[0])*u+(y-a[1])*v)/l));return Math.hypot(x-a[0]-t*u,y-a[1]-t*v)};
const treed=(x,y,d)=>TREES.some(t=>seg(x,y,[t[0]+d[0]*t[3]*.35,t[1]+d[1]*t[3]*.35],[t[0]+d[0]*t[3],t[1]+d[1]*t[3]])<t[2]*.9);
const memo={};export const shadeHours=s=>memo[s]||(memo[s]=(()=>{const o=[],ds=[];for(let h=8.5;h<17;h++){const d=toward(s,h);d&&ds.push(d)}for(let x=30;x<72;x+=3)for(let y=4;y<85;y+=3)if(!inn(x,y,MAIN)&&!inn(x,y,SHEDS[1]))o.push([x,y,ds.filter(d=>treed(x,y,d)).length]);return o})());
export const faceSun=(f,s)=>{let t=0;for(let h=8;h<17;h+=.5){const q=AD.sun(s,h+.25);if(q.alt<3)continue;const k=Math.PI/180,p=24*k,c=Math.sin(q.alt*k)*Math.cos(p)+Math.cos(q.alt*k)*Math.sin(p)*Math.cos((q.az-f.az)*k);if(c>.35)t+=.5}return t};
const SC=['#2b2868','#575196','#9a7fae','#e0a184','#ffd21f'],col=t=>{const q=Math.max(0,Math.min(.999,t))*4,i=q|0;return AD.mix(SC[i],SC[i+1],q-i)};
const T=({x,y,c='var(--ink)',s=2.5,a='middle',r,children})=><text x={x} y={y} fontSize={s} fontWeight="700" textAnchor={a} fill={c} className="p-hal" transform={r?`rotate(${r} ${x} ${y})`:undefined}>{children}</text>;
const Dot=({x,y,c='var(--sun)',r=1.5,t})=><g><circle cx={x} cy={y} r={r} fill={c} stroke="#1c1a45" strokeWidth=".45"/>{t&&<T x={x} y={y-2.6}>{t}</T>}</g>;
const Tag=({x,y,t,c='var(--ink)',i='var(--page)'})=>{const w=t.length*1.42+4;return <g><rect x={x-w/2} y={y-3.4} width={w} height="5.4" rx="2.7" fill={c}/><text x={x} y={y+.3} fontSize="2.6" fontWeight="700" textAnchor="middle" fill={i}>{t}</text></g>};
/* every layer the map can show, drawn on the sample block. Order is bottom to top. */
export const DRAW={
 topo:()=><g><path d="M0 0H100V26Q60 40 0 30Z" fill="#26236b" opacity=".1"/><path d="M0 30Q60 40 100 26V54Q50 70 0 56Z" fill="#26236b" opacity=".05"/><path d="M4 100Q14 60 6 0" fill="none" stroke="var(--ink)" strokeWidth=".6" strokeDasharray="2 1.4"/><T x={11} y={58} r={-84}>Walking track</T></g>,
 ter:()=><g>{[0,1,2,3,4,5,6].map(i=><path key={i} d={`M0 ${i*15-4}Q50 ${i*15+8} 100 ${i*15-8}V${i*15+12}Q50 ${i*15+26} 0 ${i*15+12}Z`} fill={AD.mix('#fff3b8','#3d6f55',1-i/6)} opacity=".8"/>)}</g>,
 zo:()=><g><rect width="100" height="86.5" fill="#ffb8a6" opacity=".55"/><rect y="86.5" width="100" height="13.5" fill="#c3b8f5" opacity=".8"/><Tag x={14} y={27} t="GRZ1"/><Tag x={50} y={97} t="TRZ3"/></g>,
 heat:()=><g><rect width="74" height="100" fill="#e2583a" opacity=".38"/><rect x="74" width="26" height="100" fill="#ffbe5c" opacity=".4"/><Tag x={14} y={8} t="+7.8°C"/><Tag x={88} y={8} t="+6.4°C"/></g>,
 bt:()=><g><rect width="74" height="100" fill="#3c9460" opacity=".22"/><rect x="74" width="26" height="100" fill="#3c9460" opacity=".48"/><Tag x={14} y={14} t="17% trees"/><Tag x={88} y={14} t="26% trees"/></g>,
 wa:()=><g><rect width="100" height="100" fill="#1f6fb2" opacity=".16"/><Tag x={86} y={22} t="Water: Area A" c="#1f6fb2" i="#fff"/></g>,
 el:()=><g><path d="M0 0H76L70 100H0Z" fill="#ffd21f" opacity=".3"/><path d="M76 0L70 100" stroke="var(--ink)" strokeWidth=".7" strokeDasharray="2.4 1.4"/><Tag x={13} y={20} t="Power: North"/><Tag x={87} y={20} t="Power: South"/></g>,
 bf:()=><g><path d="M60 0H100V34Q80 30 72 12Z" fill="#e2583a" opacity=".42"/><Tag x={84} y={15} t="Bushfire prone" c="#b33a1e" i="#fff"/></g>,
 streets:()=><g><rect y="93.5" width="100" height="6.5" fill="#8f8bc9"/><T x={50} y={98} c="#fff">Banksia Rise</T></g>,
 str:()=><g><rect y="85" width="100" height="8.5" fill="#7cc79b"/><rect y="90.2" width="100" height="2.2" fill="#fff"/><Tag x={14} y={88.4} t="Nature strip, 3.9 m"/></g>,
 par:()=><g fill="none" stroke="var(--ink)" strokeWidth=".6"><path d={D([[-1,2.5],[28.4,2.5],[28.4,85],[-1,85]])}/><path d={D([[72.2,2.5],[101,2.5],[101,85],[72.2,85]])}/><path d={D(LOT)} strokeWidth="1"/><g stroke="none"><T x={50} y={83.4}>20.0 m</T><T x={50} y={5.8}>20.0 m</T><T x={31} y={46} r={-90}>37.7 m</T><T x={13} y={82}>Lot 12</T><T x={67} y={80}>Lot 13</T><T x={87} y={82}>Lot 14</T></g>{LOT.map((p,i)=><circle key={i} cx={p[0]} cy={p[1]} r=".9" fill="var(--ink)"/>)}</g>,
 pave:()=><g fill="#dedcf0" stroke="#8f8bc9" strokeWidth=".3"><path d={D(PAVE)}/><path d={D(DRIVE)}/></g>,
 pool:()=><g><path d={D(POOL)} fill="#8fd0ff" stroke="#1f6fb2" strokeWidth=".5"/><T x={55.5} y={22.6} c="#1c1a45">Pool</T></g>,
 low:()=><g fill="#7cc79b" stroke="#1d6b4b" strokeWidth=".3"><rect x="68" y="20" width="3.6" height="26" rx="1.8"/><rect x="29" y="24" width="3.2" height="34" rx="1.6"/><rect x="72.8" y="35" width="3" height="30" rx="1.5"/></g>,
 ov:()=><g><path d="M0 60Q26 58 40 74Q52 88 78 86V100H0Z" fill="#1f6fb2" opacity=".42"/><Tag x={17} y={66} t="Council overlay" c="#1f6fb2" i="#fff"/></g>,
 fs:()=><g><path d="M0 70Q22 66 34 80Q48 92 100 82V100H0Z" fill="none" stroke="#1f6fb2" strokeWidth="1" strokeDasharray="2.6 1.6"/><Tag x={78} y={81} t="1% flood study" c="#1f6fb2" i="#fff"/></g>,
 roofs:()=><g stroke="var(--page)" strokeWidth=".35">{[...NEXT,...SHEDS].map((p,i)=><path key={i} d={D(p)} fill="var(--data-building)"/>)}<path d={D(MAIN)} fill="#e2583a"/></g>,
 rs:({s})=><g stroke="#fff" strokeWidth=".35">{FACE.map((f,i)=>{const v=faceSun(f,s),c=AD.cen(f.p);return <g key={i}><path d={D(f.p)} fill={col(v/9)}/><T x={c[0]} y={c[1]+1} s={2.3} c={v>5?'#1c1a45':'#fff'}>{v} h</T></g>})}</g>,
 edges:()=><g>{RIDGES.map((r,i)=><path key={i} d={'M'+r.p.map(q=>q.join(' ')).join('L')} fill="none" stroke={{ridge:'#ffd21f',hip:'#8fd0ff',valley:'#1c1a45'}[r.kind]} strokeWidth=".9" strokeLinecap="round"/>)}</g>,
 foot:()=><path d="M33 33.4H65V64H33Z" fill="none" stroke="var(--ink)" strokeWidth=".8"/>,
 fixed:()=><g><path d={D(MAIN)} fill="none" stroke="var(--leaf)" strokeWidth="1"/>{MAIN.map((p,i)=><circle key={i} cx={p[0]} cy={p[1]} r=".9" fill="var(--page)" stroke="var(--leaf)" strokeWidth=".5"/>)}</g>,
 solar:()=><g fill="#1c1a45" stroke="#8fd0ff" strokeWidth=".3"><path d={D(SOLAR)}/>{[1,2,3].map(i=><path key={i} d={`M14.3 ${41.5+i*2.55}H19.8`}/>)}<path d="M17 41.5V51.8"/></g>,
 fix:()=><g><rect x="50.8" y="37.6" width="2" height="2.6" fill="#8fd0ff" stroke="#1c1a45" strokeWidth=".3"/><rect x="60.5" y="49" width="2" height="2.6" fill="#8fd0ff" stroke="#1c1a45" strokeWidth=".3"/><circle cx="54.2" cy="62.6" r="1" fill="#fff" stroke="#1c1a45" strokeWidth=".3"/></g>,
 trees:()=><g fill="var(--data-tree)" opacity=".86">{TREES.map((t,i)=><path key={i} d={D(blob(t))}/>)}</g>,
 th:()=><g>{TREES.filter(t=>t[2]>3.4).map((t,i)=><g key={i}><circle cx={t[0]} cy={t[1]} r=".8" fill="#fff"/><T x={t[0]} y={t[1]+3.6} c="#fff">{t[3]} m</T></g>)}</g>,
 shade:({s})=><g>{shadeHours(s).map((c,i)=><rect key={i} x={c[0]-1.5} y={c[1]-1.5} width="3" height="3" fill={col(1-c[2]/9)} opacity=".85"/>)}</g>,
 con:()=><g fill="none" stroke="#7a4a1e" strokeWidth=".55">{[0,1,2,3,4,5].map(i=><g key={i}><path id={'c'+i} d={`M0 ${8+i*16}Q50 ${20+i*16} 100 ${4+i*16}`}/><g stroke="none"><T x={95} y={5+i*16-1.4} s={2.3} c="#7a4a1e">{(100+i*.5).toFixed(1)}</T></g></g>)}</g>,
 up:()=><g fill="none" stroke="#1f6fb2" strokeWidth=".9" strokeLinecap="round">{['M40 100Q38 88 44 78Q48 70 47 64','M60 100Q62 88 61 78L61 66','M20 98Q26 84 31 70Q33 50 31 30L30 8','M84 96Q74 84 70 68Q69 40 66 6'].map((d,i)=><path key={i} d={d}/>)}{[[47,64],[61,66],[30,8],[66,6]].map((p,i)=><path key={i} d={`M${p[0]-1.8} ${p[1]+2.6}L${p[0]} ${p[1]}L${p[0]+1.8} ${p[1]+2.6}`}/>)}<g stroke="none"><Dot x={41.5} y={85} c="#8fd0ff" t="1"/><Dot x={61.4} y={85} c="#8fd0ff" t="2"/></g></g>,
 sec:()=><g><path d="M61.4 97L61.4 2.5" stroke="var(--roof)" strokeWidth="1" strokeDasharray="0 0"/><Dot x={61.4} y={97} c="var(--roof)" t="A"/><Dot x={61.4} y={5} c="var(--roof)" t="B"/></g>,
 cat:()=><g><path d="M82 0Q70 40 76 100" fill="none" stroke="#1f6fb2" strokeWidth="1.2" strokeDasharray="4 2"/><Tag x={50} y={14} t="Upper catchment" c="#1f6fb2" i="#fff"/><Tag x={88} y={58} t="Lower" c="#1f6fb2" i="#fff"/></g>,
 hy:()=><g><path d="M88 0Q92 20 86 34T94 60T92 100" fill="none" stroke="#1f6fb2" strokeWidth="1.8" strokeLinecap="round"/><path d="M88 40Q98 36 99 46T90 52Q84 48 88 40Z" fill="#8fd0ff" stroke="#1f6fb2" strokeWidth=".5"/><T x={86} y={18} r={78} c="#1f6fb2">Sample Creek</T></g>,
 hyd:()=><g><Dot x={24} y={91.3} c="#e2583a" t="Hydrant, 7 m"/><Dot x={92} y={91.3} c="#e2583a" t="Hydrant"/><path d="M0 95.6H100" stroke="#1f6fb2" strokeWidth=".7" strokeDasharray="1 1"/><g><rect x="4" y="69.5" width="4" height="4" rx="1" fill="#8fd0ff" stroke="#1c1a45" strokeWidth=".4"/><T x={6} y={68.4}>Tank</T></g></g>,
 pits:()=><g><path d="M8 94.6H70L94 94.6M70 94.6L73.6 60" fill="none" stroke="#1f6fb2" strokeWidth="1"/>{[[8,94.6],[38,94.6],[70,94.6],[94,94.6],[73.6,60]].map((p,i)=><rect key={i} x={p[0]-1.3} y={p[1]-1.3} width="2.6" height="2.6" fill="#ffd21f" stroke="#1c1a45" strokeWidth=".4"/>)}</g>,
 sew:()=><g fill="none" strokeWidth="1.1"><path d="M0 3.6H100" stroke="#b33a1e"/><path d="M63.6 3.6V34" stroke="#b33a1e" strokeDasharray="2.4 1.2"/><path d="M0 96.8H100" stroke="#1f6fb2"/><g stroke="none"><Dot x={38} y={3.6} c="#fff"/><T x={16} y={7.4} c="#b33a1e">Sewer</T></g></g>,
 eas:()=><g><rect x="28.4" y="2.5" width="43.8" height="4.4" fill="#c3b8f5" stroke="#54497f" strokeWidth=".5" strokeDasharray="1.6 1"/><Tag x={42} y={10.4} t="Easement, 2 m wide"/></g>,
 ovl:()=><g><path d="M1 1H99V99H1Z" fill="none" stroke="#54497f" strokeWidth="1.6" strokeDasharray="5 2"/><Tag x={14} y={34} t="DDO8" c="#54497f" i="#fff"/></g>,
 her:()=><g><path d={D(NEXT[1])} fill="none" stroke="#b33a1e" strokeWidth="1.4"/><Tag x={89} y={48} t="Heritage" c="#b33a1e" i="#fff"/></g>,
 sm:()=><g><path d="M24 90.5L26.4 94.6H21.6Z" fill="#ffd21f" stroke="#1c1a45" strokeWidth=".5"/><T x={24} y={89}>101.62 m</T></g>,
 sale:()=><Tag x={50} y={48} t="$895,000" c="#e2583a" i="#16132f"/>,notes:()=><Tag x={33} y={79} t="3:15 pm, footpath" c="#ffd21f" i="#1c1a45"/>,talk:()=><Tag x={82} y={84} t="2 discussions"/>,
 eat:()=><Tag x={86} y={96.6} t="Café, 240 m →"/>,shop:()=><Tag x={16} y={96.6} t="← Shops, 600 m"/>,park:()=><Tag x={50} y={4.6} t="↑ Park, 180 m" c="#1d6b4b" i="#fff"/>};
const ORDER=Object.keys(DRAW);
export function PlanMap({on,photo,h=15,s='summer',shadow=true,label,mark,children,cls=''}){const d=useMemo(()=>shadow?toward(s,h):null,[s,h,shadow]),P=photo&&{now:'img/aerial-2026.webp',then:'img/aerial-2024.webp'}[photo];
 return <svg className={'p-plan2 '+cls} viewBox="0 0 100 100" role="img" aria-label={label||'Sample block from above'}>{P?<image href={P} width="100" height="100" preserveAspectRatio="none"/>:<><rect width="100" height="100" fill="var(--data-ground)"/><path d={D(LOT)} fill="var(--data-lot)"/></>}
  {ORDER.filter(k=>['topo','ter','zo','heat','bt','wa','el'].includes(k)&&on[k]).map(k=><g key={k}>{DRAW[k]({h,s})}</g>)}
  {d&&!P&&!on.shade&&<g fill="#26236b" opacity=".34">{on.trees&&TREES.map((t,i)=><path key={i} d={D(AD.hull([...blob([t[0]+d[0]*t[3]*.35,t[1]+d[1]*t[3]*.35,t[2]*.8]),...blob([t[0]+d[0]*t[3],t[1]+d[1]*t[3],t[2]*.6])]))}/>)}{on.roofs&&[MAIN,...NEXT,...SHEDS].map((p,i)=><path key={i} d={D(AD.hull([...p,...p.map(q=>[q[0]+d[0]*(i>2?2.2:4),q[1]+d[1]*(i>2?2.2:4)])]))}/>)}</g>}
  {ORDER.filter(k=>!['topo','ter','zo','heat','bt','wa','el'].includes(k)&&on[k]).map(k=><g key={k}>{DRAW[k]({h,s})}</g>)}{mark}{children}</svg>}
export const Sam=({children='Sample block. The readings are made up'})=><Source kind="sample">{children}</Source>;
export const areaM=p=>Math.round(Math.abs(AD.area(p))*M*M);
