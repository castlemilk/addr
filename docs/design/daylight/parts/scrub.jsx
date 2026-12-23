import React,{useId,useState,useRef,useEffect,useLayoutEffect} from 'react';
const calm=()=>typeof matchMedia==='function'&&matchMedia('(prefers-reduced-motion: reduce)').matches,clamp=(v,a,b)=>Math.max(a,Math.min(b,v)),frame=f=>(typeof requestAnimationFrame==='function'?requestAnimationFrame(f):setTimeout(()=>f(Date.now()),16)),unframe=i=>(typeof cancelAnimationFrame==='function'?cancelAnimationFrame(i):clearTimeout(i));
/* sideways intent only: an up-and-down wheel or swipe always stays with the page */
const useSideWheel=(ref,fn)=>{const f=useRef(fn);f.current=fn;useEffect(()=>{const n=ref.current;if(!n)return;const h=e=>{const dx=e.shiftKey&&!e.deltaX?e.deltaY:e.deltaX;if(Math.abs(dx)<=Math.abs(e.shiftKey?0:e.deltaY))return;if(f.current(dx))e.preventDefault()};n.addEventListener('wheel',h,{passive:false});return()=>n.removeEventListener('wheel',h)},[])};

/* one marker on a line of stops. It follows the hand, leans past the ends, carries a flick on, and settles on a stop */
export function useGlide(count,at,onAt){const root=useRef(null),s=useRef({p:at,to:at,v:0,t:0,raf:0,hold:false,sent:at,trail:[]}).current,cb=useRef(onAt);cb.current=onAt;const last=count-1;
 const paint=()=>{const n=root.current;if(!n)return;n.style.setProperty('--at',s.p.toFixed(4));n.querySelectorAll('[data-stop]').forEach((e,i)=>{const near=Math.max(0,1-Math.abs(i-s.p)/1.7);e.style.setProperty('--n',(near*near*(3-2*near)).toFixed(3))})};
 const send=i=>{i=clamp(Math.round(i),0,last);if(i!==s.sent){s.sent=i;cb.current(i)}};
 const tick=t=>{const dt=s.t?Math.min(.032,(t-s.t)/1000):.016,k=s.hold?620:190,c=s.hold?46:21;s.t=t;s.v+=((s.to-s.p)*k-s.v*c)*dt;s.p+=s.v*dt;if(s.p<-.4||s.p>last+.4){s.p=clamp(s.p,-.4,last+.4);s.v=0}if(!s.hold&&Math.abs(s.to-s.p)<.003&&Math.abs(s.v)<.03){s.p=s.to;s.v=0;s.t=0;s.raf=0;paint();return}paint();s.raf=frame(tick)};
 const go=to=>{s.to=to;if(calm()){s.p=clamp(Math.round(to),0,last);s.v=0;paint()}else if(!s.raf){s.t=0;s.raf=frame(tick)}};
 const lean=v=>v<0?v*.3:v>last?last+(v-last)*.3:v,where=e=>{const r=(root.current.querySelector('[data-line]')||root.current).getBoundingClientRect();return r.width?(e.clientX-r.left)/r.width*count-.5:s.p};
 useLayoutEffect(()=>{s.sent=at;if(!s.hold&&Math.round(s.to)!==at)go(at);paint()});useEffect(()=>()=>unframe(s.raf),[]);
 const idle=useRef(0);useSideWheel(root,dx=>{const w=root.current.getBoundingClientRect().width||1,nx=clamp(s.to+dx/w*count*.9,0,last);if(nx===s.to)return false;go(nx);send(nx);clearTimeout(idle.current);idle.current=setTimeout(()=>go(Math.round(s.to)),130);return true});
 const drag={onPointerDown:e=>{if(e.button)return;s.hold=true;s.trail=[[e.timeStamp,e.clientX]];try{root.current.setPointerCapture(e.pointerId)}catch{}const p=where(e);go(clamp(lean(p),-.35,last+.35));send(p)},
  onPointerMove:e=>{if(!s.hold)return;s.trail=[...s.trail.slice(-5),[e.timeStamp,e.clientX]];const p=where(e);go(clamp(lean(p),-.35,last+.35));send(p)},
  onPointerUp:e=>{if(!s.hold)return;s.hold=false;const a=s.trail[0],b=s.trail.at(-1),w=root.current.getBoundingClientRect().width||1,sp=b[0]>a[0]&&e.timeStamp-b[0]<80?(b[1]-a[1])/(b[0]-a[0]):0,p=where(e),f=clamp(Math.round(p+sp*170/w*count),0,last);go(f);send(f)},
  onPointerCancel:()=>{s.hold=false;go(clamp(Math.round(s.to),0,last))}};
 return {root,drag,jump:i=>{i=clamp(i,0,last);go(i);send(i)}}}

/* the little picture at each stop */
const Glyph=({kind,o})=>{if(o.off)return <i className="g ring"/>;const f=clamp(o.fill??0,0,1);
 if(kind==='art')return <i className="g art">{o.art}</i>;
 if(kind==='photo')return <i className="g photo"><img src={o.img} alt="" draggable="false"/></i>;
 if(kind==='sky')return <i className="g sky" style={{background:o.sky}}><u className={o.alt<0?'moon':undefined} style={{top:(o.alt<0?26:78-Math.min(76,o.alt)*.82)+'%'}}/></i>;
 if(kind==='day'){const P=h=>{const a=(h/24)*2*Math.PI;return [(50-Math.sin(a)*48).toFixed(2),(50+Math.cos(a)*48).toFixed(2)]},[x,y]=P(o.from),[u,v]=P(o.to);return <i className="g day"><svg viewBox="0 0 100 100"><circle cx="50" cy="50" r="48" fill="#2b2868"/><path d={`M50 50L${x} ${y}A48 48 0 ${o.to-o.from>12?1:0} 1 ${u} ${v}Z`} fill="#ffd21f"/><circle cx="50" cy="50" r="48" fill="none" strokeWidth="4" style={{stroke:'var(--ink)'}}/></svg></i>}
 if(kind==='drop'){const d=Math.sqrt(f)*88+12;return <i className={'g drop'+(o.sample?' sam':'')}><u style={{width:d+'%',height:d+'%'}}/></i>}
 return <i className={'g tube'+(o.sample?' sam':'')}><u style={{height:Math.max(5,f*100)+'%'}}/></i>};

export function Track({label,stops,at=0,onAt=()=>{},glyph='tube',play,ends,every=1,children,hint}){const c=stops.length,{root,drag,jump}=useGlide(c,at,onAt),[on,setOn]=useState(false),o=stops[at]||stops[0],cur=useRef(at);cur.current=at;
 useEffect(()=>{if(!on)return;const t=setInterval(()=>{if(cur.current>=c-1){setOn(false);return}jump(cur.current+1)},typeof play==='number'?play:620);return()=>clearInterval(t)},[on,c]);
 const key=e=>{const k={ArrowRight:1,ArrowUp:1,ArrowLeft:-1,ArrowDown:-1,PageUp:Math.max(2,Math.round(c/6)),PageDown:-Math.max(2,Math.round(c/6))}[e.key],to=k?at+k:e.key==='Home'?0:e.key==='End'?c-1:null;if(to==null)return;e.preventDefault();setOn(false);jump(to)},say=o.say||o.name||o.label;
 return <figure className={'ad-track '+glyph+(c>15?' many':'')}>{(play||hint)&&<div className="tp">{hint&&<span>{hint}</span>}{play&&<button type="button" onClick={()=>{if(on)return setOn(false);if(at>=c-1)jump(0);setOn(true)}}>{on?'Pause':at>=c-1?'Play again':'Play'}</button>}</div>}
  <div ref={root} className="run" role="slider" tabIndex={0} aria-label={label} aria-valuemin={0} aria-valuemax={c-1} aria-valuenow={at} aria-valuetext={`${o.name||o.label}. ${typeof o.say==='string'?o.say:o.off?o.reason||'Nothing recorded':''}`} style={{'--c':c,'--at':at}} onKeyDown={key} {...drag} onPointerDown={e=>{setOn(false);drag.onPointerDown(e)}}>
   <div className="arts" data-line aria-hidden="true">{stops.map((q,i)=><span key={i} data-stop style={{'--n':Math.max(0,1-Math.abs(i-at)/1.7)}}><Glyph kind={glyph} o={q}/></span>)}</div>
   <div className="line" aria-hidden="true">{stops.map((q,i)=><s key={i} className={i<=at?'past':undefined}/>)}<b/></div>
   <div className="lbls" aria-hidden="true">{stops.map((q,i)=><small key={i} className={i%every?'no':i===at?'under':Math.abs(i-at)<2?(c>8?'under':'by'):undefined}>{q.label}</small>)}<em>{o.tag||o.label}</em></div></div>
  {ends&&<p className="ends" aria-hidden="true"><span>{ends[0]}</span><span>{ends[1]}</span></p>}
  <figcaption>{children||(o.off?o.reason||say:say)}</figcaption></figure>}

/* a line of pictures that all stay in view. The one under the hand opens up, the rest make room */
export function PictureTrack({label,items,at=0,onAt=()=>{}}){const c=items.length,{root,drag,jump}=useGlide(c,at,onAt),o=items[at];
 return <div ref={root} className="ad-pictures" role="slider" tabIndex={0} aria-label={label} aria-valuemin={0} aria-valuemax={c-1} aria-valuenow={at} aria-valuetext={o.name+(o.sub?', '+o.sub:'')} style={{'--c':c,'--at':at}} {...drag} onKeyDown={e=>{const to={ArrowRight:at+1,ArrowUp:at+1,ArrowLeft:at-1,ArrowDown:at-1,Home:0,End:c-1}[e.key];if(to==null)return;e.preventDefault();jump(to)}}>{items.map((q,i)=><span key={q.name} data-stop style={{'--n':Math.max(0,1-Math.abs(i-at)/1.7)}} className={i===at?'on':undefined}><img src={q.src} alt="" draggable="false"/><b>{q.name}</b></span>)}</div>}

/* ---------- rows of cards ---------- */
/* drag with a mouse, swipe, wheel or tab through. The row reports what is in view as --x and --w */
export function useSlide(on={}){const box=useRef(null),top=useRef(null),s=useRef({raf:0}).current,[see,setSee]=useState([0,0,0]);
 const read=()=>{const n=box.current,r=top.current||n;if(!n)return;const W=n.scrollWidth||1,w=n.clientWidth||W,x=n.scrollLeft,more=W-w>4;r.style.setProperty('--x',(x/W*100).toFixed(2)+'%');r.style.setProperty('--w',Math.min(100,w/W*100).toFixed(2)+'%');r.dataset.l=more&&x>4?1:'';r.dataset.r=more&&x<W-w-4?1:'';r.dataset.fits=more?'':1;
  if(on.cards){const k=[...n.children],m=x+w/2;let a=-1,b=0;k.forEach((e,i)=>{const c=e.offsetLeft-n.offsetLeft+e.offsetWidth/2;e.style.setProperty('--d',clamp((c-m)/(w||1),-1,1).toFixed(3));if(Math.abs(c-m)<=w/2){if(a<0)a=i;b=i}});if(w<W||a>=0)setSee(v=>v[0]===a+1&&v[1]===b+1&&v[2]===k.length?v:[a+1,b+1,k.length])}};
 const soon=()=>{if(!s.raf)s.raf=frame(()=>{s.raf=0;read()})};
 useLayoutEffect(()=>{read()});useEffect(()=>{const n=box.current;n.addEventListener('scroll',soon,{passive:true});window.addEventListener('resize',soon);return()=>{n.removeEventListener('scroll',soon);window.removeEventListener('resize',soon);unframe(s.raf)}},[]);
 const to=(x,smooth=true)=>{const n=box.current;if(n.scrollTo)n.scrollTo({left:x,behavior:smooth&&!calm()?'smooth':'auto'});else n.scrollLeft=x},near=x=>{const n=box.current,k=[...n.children].map(e=>e.offsetLeft-n.offsetLeft-(parseFloat(getComputedStyle(n).paddingLeft)||0));return k.reduce((a,b)=>Math.abs(b-x)<Math.abs(a-x)?b:a,0)};
 const hand={onPointerDown:e=>{if(e.pointerType!=='mouse'||e.button)return;s.d={x:e.clientX,l:box.current.scrollLeft,go:false,t:[[e.timeStamp,e.clientX]]}},
  onPointerMove:e=>{const d=s.d;if(!d)return;if(!d.go&&Math.abs(e.clientX-d.x)>6){d.go=true;box.current.dataset.drag=1;try{box.current.setPointerCapture(e.pointerId)}catch{}}if(d.go){d.t=[...d.t.slice(-5),[e.timeStamp,e.clientX]];box.current.scrollLeft=d.l-(e.clientX-d.x)}},
  onPointerUp:e=>{const d=s.d;s.d=null;if(!d||!d.go)return;const a=d.t[0],b=d.t.at(-1),v=b[0]>a[0]?(b[1]-a[1])/(b[0]-a[0]):0,n=box.current;to(near(n.scrollLeft-v*240));s.stop=true;setTimeout(()=>{s.stop=false;delete n.dataset.drag},calm()?0:420)},
  onPointerCancel:()=>{s.d=null;delete box.current.dataset.drag},onDragStart:e=>e.preventDefault(),onClickCapture:e=>{if(s.stop){e.preventDefault();e.stopPropagation()}}};
 return {box,top,hand,to,near,see,read}}

export function Reel({label,children,minis=[],noun='items',width=250,gap=22}){const {box,top,hand,to,near,see}=useSlide({cards:true}),kids=React.Children.toArray(children),c=kids.length,id=useId(),hold=useRef(null),step=d=>{const n=box.current;to(near(n.scrollLeft+d*Math.max(width,n.clientWidth*.8)))},span=see[0]===see[1]?see[0]:`${see[0]} to ${see[1]}`;
 const put=e=>{const r=e.currentTarget.getBoundingClientRect(),n=box.current;if(!r.width)return;const f=(e.clientX-r.left)/r.width;n.dataset.drag=1;n.scrollLeft=(f-hold.current)*n.scrollWidth};
 return <div ref={top} className="ad-reel" style={{'--card':width+'px','--gap':gap+'px'}}><ul id={id} ref={box} role="list" aria-label={label} tabIndex={0} {...hand}>{kids.map((k,i)=><li key={i}>{k}</li>)}</ul>
  <div className="under"><button type="button" aria-label="Back" onClick={()=>step(-1)}>‹</button><div className="mini" role="scrollbar" aria-label={'Move along '+label.toLowerCase()} aria-controls={id} aria-orientation="horizontal" aria-valuemin={1} aria-valuemax={c} aria-valuenow={see[0]||1} aria-valuetext={`${span} of ${c}`} tabIndex={0} onKeyDown={e=>{const k={ArrowRight:1,ArrowLeft:-1}[e.key];if(k){e.preventDefault();step(k*.4)}}}
   onPointerDown={e=>{const r=e.currentTarget.getBoundingClientRect(),n=box.current,f=(e.clientX-r.left)/(r.width||1),x=n.scrollLeft/(n.scrollWidth||1),w=n.clientWidth/(n.scrollWidth||1);hold.current=f>x&&f<x+w?f-x:w/2;try{e.currentTarget.setPointerCapture(e.pointerId)}catch{}put(e)}} onPointerMove={e=>hold.current!=null&&put(e)} onPointerUp={()=>{hold.current=null;const n=box.current;to(near(n.scrollLeft));setTimeout(()=>delete n.dataset.drag,420)}} onPointerCancel={()=>{hold.current=null;delete box.current.dataset.drag}}>{kids.map((k,i)=><span key={i}>{minis[i]?<img src={minis[i]} alt="" draggable="false"/>:null}</span>)}<b/></div><button type="button" aria-label="Forward" onClick={()=>step(1)}>›</button><small>{see[2]?`${span} of ${c} ${noun}`:`${c} ${noun}`}</small></div></div>}

/* press and sweep across a chart, or use the arrow keys, to run through its bars */
export const sweep=pick=>({onPointerDown:e=>{if(e.button)return;e.currentTarget.dataset.sweep=1},onPointerUp:e=>{delete e.currentTarget.dataset.sweep},onPointerLeave:e=>{delete e.currentTarget.dataset.sweep},onPointerCancel:e=>{delete e.currentTarget.dataset.sweep},
 onPointerMove:e=>{const n=e.currentTarget;if(!n.dataset.sweep||!e.buttons)return;const k=[...n.children],i=k.findIndex(b=>{const r=b.getBoundingClientRect();return e.clientX>=r.left&&e.clientX<=r.right});if(i>=0&&n.dataset.last!==String(i)){n.dataset.last=i;pick(i)}},
 onKeyDown:e=>{const d={ArrowRight:1,ArrowLeft:-1}[e.key];if(!d)return;const k=[...e.currentTarget.children],i=k.indexOf(document.activeElement)+d;if(k[i]){e.preventDefault();k[i].focus();pick(i)}}});
