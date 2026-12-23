import React from 'react';
import {AD,clock,phase} from './light.js';
import {street} from './scenes.js';
import {Icon,IconButton,Logo} from './index.jsx';
const {useEffect,useRef,useState}=React;
// How far the sun may wander on its own: the day while the page is light, the night while it is dark.
const range=(night,s)=>{const up=h=>AD.sun(s,h).alt>-1.5;if(!night){let a=5,b=22;while(!up(a))a+=.1;while(!up(b))b-=.1;return [a,b]}let a=17;while(AD.sun(s,a).alt>-4)a+=.1;return [a,28.6]};
let still=false;
export function SceneFooter({hour=15.5,season='summer',onHour,logo='#',tagline,groups=[],note}){
 const box=useRef(),cv=useRef(),text=useRef(),out=useRef(),dial=useRef(),st=useRef({t:8,px:0,tx:0,hold:0}).current,[off,setOff]=useState(still),night=phase(hour,season)==='night',calm=typeof matchMedia==='function'&&matchMedia('(prefers-reduced-motion: reduce)').matches;
 st.p={season,night,off,onHour};
 useEffect(()=>{if(st.mine&&Math.abs(st.mine-hour)<.2){st.mine=0;return}st.set?.(hour)},[hour]);
 useEffect(()=>{const el=box.current,c=cv.current;let ctx=null;try{ctx=c.getContext&&c.getContext('2d')}catch{}if(!ctx)return;
  let W=0,H=0,top=0,dpr=1,lean=1,slow=0,raf=0,last=0,seen=false,dead=false,h=hour,phi=0,band=range(night,season);const draw=street(),layer=(w,h)=>{const q=document.createElement('canvas');q.width=Math.round(w);q.height=Math.round(h);return q};
  const aim=v=>{band=range(phase(v,season)==='night',season);if(v<band[0]&&band[1]>24&&v<12)v+=24;const m=(band[0]+band[1])/2,a=(band[1]-band[0])/2;phi=Math.asin(Math.max(-1,Math.min(1,(v-m)/a)));h=v};
  const show=()=>{const v=h%24;if(out.current)out.current.textContent=clock(Math.round(v*4)/4);if(dial.current&&document.activeElement!==dial.current)dial.current.value=Math.max(5,Math.min(22,v))};
  const paint=()=>{if(!W||!H)return;ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,W,H);draw(ctx,{W,H,top,t:st.t,hour:h%24,season,px:st.px,dpr,layer})};
  const size=()=>{const b=el.getBoundingClientRect(),q=text.current.getBoundingClientRect();W=b.width;H=b.height;top=q.bottom-b.top;if(!W||!H)return;dpr=Math.min(window.devicePixelRatio||1,W<700?2:1.5)*lean;c.width=Math.round(W*dpr);c.height=Math.round(H*dpr);show();paint()};
  const tick=n=>{if(dead)return;raf=0;if(!seen||document.hidden)return;raf=requestAnimationFrame(tick);if(st.p.off||calm){last=0;return}if(!last){last=n;return}const dt=n-last;if(dt<32)return;last=n;const s=Math.min(.1,dt/1000);st.t+=s;st.px+=(st.tx-st.px)*Math.min(1,s*3);
   if(st.hold>0)st.hold-=s;else{phi+=s*.03*(band[1]>24?1.4:1);h=(band[0]+band[1])/2+Math.sin(phi)*(band[1]-band[0])/2;show()}
   const a=performance.now();paint();if(performance.now()-a>22||dt>75)slow++;else slow=Math.max(0,slow-.5);if(slow>20&&lean>.55){slow=0;lean*=.8;size()}};
  const wake=()=>{if(!raf&&!dead){last=0;raf=requestAnimationFrame(tick)}};
  st.now=()=>{const v=h%24;return v<5?v+24:v};st.set=v=>{aim(v);st.hold=4;show();paint()};st.drag=v=>{aim(v);st.hold=6;show();paint()};st.paint=paint;st.wake=wake;aim(hour);
  const ro=typeof ResizeObserver==='function'?new ResizeObserver(size):null;ro?.observe(el);ro?.observe(text.current);size();
  const root=document.documentElement,io=typeof IntersectionObserver==='function'?new IntersectionObserver(es=>{const e=es.at(-1);seen=e.isIntersecting;if(e.intersectionRect.height>Math.min(H,innerHeight)*.5)root.dataset.foot='on';else delete root.dataset.foot;if(seen)wake()},{threshold:[0,.1,.25,.4,.55,.7,.85,1]}):null;io?.observe(el);if(!io){seen=true;wake()}
  const vis=()=>{if(!document.hidden)wake()};document.addEventListener('visibilitychange',vis);
  return()=>{dead=true;cancelAnimationFrame(raf);ro?.disconnect();io?.disconnect();document.removeEventListener('visibilitychange',vis);delete root.dataset.foot}},[season]);
 useEffect(()=>{still=off;if(!off)st.wake?.()},[off]);
 const seek=v=>{v=Math.max(5,Math.min(22,v));st.drag?.(v);const q=Math.round(v*4)/4;if(st.p.onHour&&q!==st.q){st.q=q;st.mine=q;st.p.onHour(q)}};
 // a sideways drag moves the sun; an upward swipe still scrolls the page
 const down=e=>{if(e.target.closest('a,button,input,label,.ctl'))return;st.at=[e.clientX,e.clientY,st.now?.()??hour];st.go=false},move=e=>{const b=box.current.getBoundingClientRect();if(e.pointerType==='mouse')st.tx=((e.clientX-b.left)/(b.width||1)-.5)*2;if(!st.at)return;const dx=e.clientX-st.at[0];if(!st.go){if(Math.abs(dx)<7||Math.abs(dx)<Math.abs(e.clientY-st.at[1]))return;st.go=true;try{box.current.setPointerCapture(e.pointerId)}catch{}}
  // east is on the right, so the sun follows the hand from right to left
  seek(st.at[2]-dx/(b.width||1)*15.8)},up=()=>{st.at=null;st.go=false};
 return <footer ref={box} className="ad-foot" onPointerDown={down} onPointerMove={move} onPointerUp={up} onPointerCancel={up} onPointerLeave={()=>{st.tx=0}}>
  <canvas ref={cv} aria-hidden="true"/>
  <div className="tx" ref={text}><div className="cols"><div className="who"><a href={logo} aria-label="addr, home"><Logo size={34}/></a>{tagline&&<p>{tagline}</p>}</div>{groups.map(([t,l])=><nav key={t} aria-label={t}><b>{t}</b>{l.map(([a,b])=><a key={a} href={b}>{a}</a>)}</nav>)}</div>{note&&<p className="nt">{note}</p>}</div>
  {/* nothing on show: the sun is there to be found. Keyboard and screen reader users still get these, and they appear on focus */}
  <div className="ctl"><IconButton icon={off||calm?'play':'pause'} label={off||calm?'Play the footer picture':'Pause the footer picture'} disabled={calm} onClick={()=>setOff(!off)}/><output ref={out}/><input ref={dial} type="range" min={5} max={22} step={.25} defaultValue={hour} aria-label="Hour of the day" onChange={e=>seek(+e.target.value)}/></div>
 </footer>}
