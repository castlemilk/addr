/* parts for reading many places at once, and for looking inside one roof */
import React,{useRef} from 'react';
const cx=(...a)=>a.filter(Boolean).join(' ');

/* ---------- one roof, from above ---------- */
/* everything is in metres, north up. Pass only the layers you want drawn */
const LK={ridge:'Ridge',hip:'Hip',valley:'Valley',eave:'Gutter edge',edge:'Gable edge'};
export function RoofLines({faces=[],lines=[],seen=[],raw=[],ring=[],marks=[],on,line,onFace,onLine,fill,label='Roof from above',compass=true}){
 const P=[...faces.flat(),...raw.flat(),...ring.flat(),...seen.flatMap(s=>s.slice(0,2))],X=P.map(p=>p[0]),Y=P.map(p=>-p[1]),x0=Math.min(...X),y0=Math.min(...Y),w=Math.max(...X)-x0,h=Math.max(...Y)-y0,u=Math.max(w,h)/100,m=u*7,d=p=>'M'+p.map(q=>`${q[0].toFixed(2)} ${(-q[1]).toFixed(2)}`).join('L')+'Z',c=f=>[f.reduce((a,p)=>a+p[0],0)/f.length,-f.reduce((a,p)=>a+p[1],0)/f.length];
 const press=(fn,i)=>fn?{role:'button',tabIndex:0,onClick:()=>fn(i),onKeyDown:e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();fn(i)}}}:{};
 return <svg className="ad-rooflines" viewBox={`${x0-m} ${y0-m} ${w+m*2} ${h+m*2}`} role={onFace||onLine?'group':'img'} aria-label={label} style={{'--u':u}}>
  {ring.map((r,i)=><path key={'g'+i} className="ring" d={d(r)} fill="none" stroke="var(--ink)" strokeWidth={u*1.1}/>)}
  {faces.map((f,i)=><path key={i} className={cx('face',on===i&&'on')} d={d(f)} strokeWidth={u*(on===i?1.2:.5)} stroke={on===i?'var(--ink)':'var(--page)'} fill={on===i?'var(--sun)':fill?fill(i):'var(--data-building)'} aria-pressed={onFace?on===i:undefined} aria-label={onFace?`Face ${i+1}`:undefined} {...press(onFace,i)}/>)}
  {raw.map((r,i)=><path key={'r'+i} className="raw" d={d(r)} fill="none" stroke="var(--roof)" strokeWidth={u*.8} strokeDasharray={`${u*1.6} ${u*1.2}`}/>)}
  {lines.map((l,i)=>l&&<g key={'l'+i} className={cx('ln',l.kind,line===i&&'on',l.dim&&'dim')} aria-pressed={onLine?line===i:undefined} aria-label={onLine?`${LK[l.kind]}, ${l.length} metres`:undefined} {...press(onLine,i)}><path d={`M${l.a[0]} ${-l.a[1]}L${l.b[0]} ${-l.b[1]}`} fill="none" strokeLinecap="round" opacity={l.dim?.35:1} stroke={line===i?'var(--roof)':l.kind==='valley'?'var(--water)':'var(--ink)'} strokeWidth={u*(line===i?2.6:l.kind==='ridge'?1.9:1.3)} strokeDasharray={l.kind==='valley'?`${u*3} ${u*2}`:undefined}/>{onLine&&<path className="hit" fill="none" stroke="transparent" d={`M${l.a[0]} ${-l.a[1]}L${l.b[0]} ${-l.b[1]}`} strokeWidth={u*6}/>}</g>)}
  {seen.map((s,i)=><path key={'s'+i} className="seen" fill="none" strokeLinecap="round" stroke="var(--leaf)" d={`M${s[0][0]} ${-s[0][1]}L${s[1][0]} ${-s[1][1]}`} strokeWidth={u*1.3}/>)}
  {marks.map((k,i)=><g key={'m'+i} className={cx('mark',k.kind)} fill="var(--page)" stroke={k.kind==='person'?'var(--leaf)':'var(--roof)'} strokeLinecap="round" strokeDasharray={k.kind==='before'?`${u*2.4} ${u*1.8}`:undefined}><path d={`M${k.a[0]} ${-k.a[1]}L${k.b[0]} ${-k.b[1]}`} strokeWidth={u*2}/>{[k.a,k.b].map((p,j)=><circle key={j} cx={p[0]} cy={-p[1]} r={u*1.5} strokeWidth={u*.7}/>)}</g>)}
  {onFace&&faces.map((f,i)=>{const q=c(f);return <text key={'t'+i} x={q[0]} y={q[1]+u*1.6} fontSize={u*4.6} textAnchor="middle" fontWeight="600" fill={on===i?'var(--on-sun)':'var(--ink)'} aria-hidden="true">{i+1}</text>})}
  {compass&&<g className="north" fill="var(--soft)" aria-hidden="true"><path d={`M${x0+w+m*.35} ${y0-m*.1}l${u*1.7} ${u*5}l${-u*1.7} ${-u*1.2}l${-u*1.7} ${u*1.2}Z`}/></g>}
 </svg>}

/* ---------- every place as a dot, two measures at once ---------- */
export function Scatter({points,x,y,on,onPick=()=>{},guide,label,height=360}){
 const W=640,H=height,L=54,B=62,T=14,R=16,mx=x.max??Math.max(...points.map(p=>p.x))*1.04,my=y.max??Math.max(...points.map(p=>p.y))*1.06,sx=v=>L+v/mx*(W-L-R),sy=v=>H-B-v/my*(H-T-B),box=useRef(null),hold=useRef(false),fx=x.format||(v=>v),fy=y.format||(v=>v);
 const near=e=>{const r=box.current.getBoundingClientRect(),X=(e.clientX-r.left)/(r.width||1)*W,Y=(e.clientY-r.top)/(r.height||1)*H;let b=-1,z=1e9;points.forEach((p,i)=>{const q=(sx(p.x)-X)**2+(sy(p.y)-Y)**2;if(q<z){z=q;b=i}});return b},step=k=>{const o=points.map((p,i)=>i).sort((a,b)=>points[a].x-points[b].x||points[a].y-points[b].y),j=o.indexOf(on??-1);onPick(o[Math.max(0,Math.min(o.length-1,j+k))])},cur=points[on];
 return <figure className="ad-scatter"><svg ref={box} viewBox={`0 0 ${W} ${H}`} role="slider" tabIndex={0} aria-label={label} aria-valuemin={0} aria-valuemax={points.length-1} aria-valuenow={on??0} aria-valuetext={cur?`${cur.name}. ${x.label} ${fx(cur.x)}, ${y.label} ${fy(cur.y)}`:'Nothing picked'} onKeyDown={e=>{const k={ArrowRight:1,ArrowUp:1,ArrowLeft:-1,ArrowDown:-1}[e.key];if(k){e.preventDefault();step(k)}}} onPointerDown={e=>{hold.current=true;onPick(near(e))}} onPointerMove={e=>{if(e.pointerType==='mouse'?hold.current&&e.buttons:hold.current)onPick(near(e))}} onPointerUp={()=>{hold.current=false}} onPointerCancel={()=>{hold.current=false}}>
  {(y.ticks||[]).map(v=><g key={'y'+v} className="gr"><path d={`M${L} ${sy(v)}H${W-R}`} stroke="var(--line)" strokeWidth="1.5"/><text x={L-9} y={sy(v)+5} textAnchor="end" fill="var(--soft)" fontSize="16">{fy(v)}</text></g>)}
  {(x.ticks||[]).map(v=><text key={'x'+v} className="tk" fill="var(--soft)" fontSize="16" x={sx(v)} y={H-B+24} textAnchor="middle">{fx(v)}</text>)}
  <text className="ax" fill="var(--ink)" fontSize="17" fontWeight="600" x={W-R} y={H-6} textAnchor="end">{x.label}</text>
  {guide&&<path className="guide" fill="none" stroke="var(--roof)" strokeWidth="3.5" strokeLinejoin="round" d={'M'+guide.map(g=>`${sx(g[0]).toFixed(1)} ${sy(g[1]).toFixed(1)}`).join('L')}/>}
  {points.map((p,i)=><circle key={i} className={cx(p.tone,i===on&&'on')} cx={sx(p.x).toFixed(1)} cy={sy(p.y).toFixed(1)} r={p.r||4.6} fill={p.tone==='hi'?'var(--roof)':p.tone==='lo'?'var(--edge)':'var(--bar)'} fillOpacity={p.tone==='lo'?.35:.8}/>)}
  {cur&&<circle className="on" fill="var(--sun)" stroke="var(--ink)" strokeWidth="3" cx={sx(cur.x)} cy={sy(cur.y)} r="9"/>}</svg><figcaption><b>{y.label}</b> up the side</figcaption></figure>}

/* ---------- where one place sits among all the others ---------- */
export function Spread({values,value,format=v=>v,label,unit='',bins=24,max,noun='places',children}){
 const M=max??Math.max(...values),c=Array(bins).fill(0),at=v=>Math.min(bins-1,Math.floor(v/M*bins));values.forEach(v=>c[at(v)]++);const h=Math.max(...c),below=Math.round(values.filter(v=>v<value).length/values.length*100),has=value!=null;
 return <figure className="ad-spread"><figcaption><span>{label}</span>{has&&<b>{format(value)}{unit}</b>}</figcaption><div className="bins" role="img" aria-label={has?`${label}: ${format(value)}${unit}. Higher than ${below}% of ${values.length} ${noun}`:label}>{c.map((n,i)=><i key={i} className={has&&at(value)===i?'on':undefined} style={{height:n?Math.max(6,n/h*100)+'%':'0'}}/>)}</div><p>{children||(has?`Higher than ${below}% of ${values.length} ${noun}`:'')}</p></figure>}

/* ---------- a count that gets smaller, and why ---------- */
export function Flow({steps,on,onPick,label}){const m=Math.max(...steps.map(s=>s.value)),n=v=>v.toLocaleString('en-AU');
 return <ol className="ad-flow" aria-label={label}>{steps.map((s,i)=>{const B=onPick?'button':'div';return <li key={s.label} className={i===on?'on':undefined}><B {...(onPick?{type:'button','aria-pressed':i===on,onClick:()=>onPick(i)}:{})}><span className="t"><b>{n(s.value)}</b><span>{s.label}</span></span><span className="bar">{(s.parts||[{value:s.value,tone:s.tone}]).map((p,j)=><i key={j} className={p.tone} style={{width:Math.max(p.value/m*100,p.value?.35:0)+'%'}} title={p.label?`${p.label}: ${n(p.value)}`:undefined}/>)}</span></B>{s.note&&i===on&&<p>{s.note}</p>}</li>})}</ol>}

/* ---------- one thing worth noticing ---------- */
export function Finding({title,children,basis,caution,href,more='See the squares',chart,flip}){return <article className={cx('ad-finding',flip&&'flip')}><div className="tell"><h3>{title}</h3><div>{children}</div><dl>{basis&&<div><dt>Rests on</dt><dd>{basis}</dd></div>}{caution&&<div><dt>Keep in mind</dt><dd>{caution}</dd></div>}</dl>{href&&<a href={href}>{more}</a>}</div>{chart&&<div className="pic">{chart}</div>}</article>}


/* ---------- a map made of equal squares: colour and size both carry the reading ---------- */
const HEAT=['--sun-1','--sun-2','--sun-3','--sun-4'];
export function SquareMap({squares,on,onPick=()=>{},pins=[],lit,label='Map squares',size=true}){
 const X=squares.map(t=>t.x),Y=squares.map(t=>t.y),x0=Math.min(...X),y0=Math.min(...Y),w=Math.max(...X)-x0+1,h=Math.max(...Y)-y0+1,hold=useRef(false),find=(x,y)=>squares.findIndex(q=>q.x===x&&q.y===y),at=e=>{const r=e.currentTarget.getBoundingClientRect();return find(Math.floor((e.clientX-r.left)/(r.width||1)*(w+.4)-.2)+x0,Math.floor((e.clientY-r.top)/(r.height||1)*(h+.4)-.2)+y0)},pick=e=>{const j=at(e);j>=0&&j!==on&&onPick(j)},cur=squares[on];
 return <figure className="ad-squares"><svg viewBox={`${x0-.2} ${y0-.2} ${w+.4} ${h+.4}`} role="application" tabIndex={0} aria-label={`${label}. ${cur?cur.name:'Nothing picked'}. Arrow keys move between squares`} onKeyDown={e=>{const d={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[e.key];if(!d)return;e.preventDefault();const c=cur||squares[0];for(let k=1;k<5;k++){const j=find(c.x+d[0]*k,c.y+d[1]*k);if(j>=0)return onPick(j)}}} onPointerDown={e=>{hold.current=true;pick(e)}} onPointerMove={e=>{if(hold.current&&(e.pointerType!=='mouse'||e.buttons))pick(e)}} onPointerUp={()=>{hold.current=false}} onPointerCancel={()=>{hold.current=false}}>
  {squares.map((t,i)=>{const v=t.v==null?null:Math.max(0,Math.min(1,t.v)),e=v==null?.2:size?.42+.52*Math.sqrt(v):.94,off=lit&&!lit(t,i);return <rect key={i} x={(t.x+.5-e/2).toFixed(3)} y={(t.y+.5-e/2).toFixed(3)} width={e.toFixed(3)} height={e.toFixed(3)} rx=".09" fill={v==null?'var(--edge)':`var(${HEAT[Math.min(3,Math.floor(v*4))]})`} opacity={v==null?.4:off?.18:1}/>})}
  {cur&&<rect x={cur.x+.01} y={cur.y+.01} width=".98" height=".98" rx=".12" fill="none" stroke="var(--ink)" strokeWidth=".16"/>}
  {pins.map(p=><g key={p.name} aria-hidden="true"><circle cx={p.x+.5} cy={p.y+.5} r=".3" fill="var(--page)" stroke="var(--ink)" strokeWidth=".14"/></g>)}</svg></figure>}
