// One page with every part: what it is for, then the part itself.
import {useState} from 'react';
import {createRoot} from 'react-dom/client';
import {colours,groups} from 'daylight:guide'; // build.mjs makes this from tokens.mjs and parts.md
import * as examples from './examples.jsx';

const Words=({text})=>text.split('`').map((t,i)=>i%2?<code key={i}>{t}</code>:t.split('**').map((b,j)=>j%2?<b key={j}>{b}</b>:b));
const Doc=({text})=>text.split('\n\n').map((p,i)=>p.startsWith('- ')?<ul key={i}>{p.split('\n').map(l=><li key={l}><Words text={l.replace(/^- /,'')}/></li>)}</ul>:<p key={i}><Words text={p}/></p>);
export function Parts(){const [theme,setTheme]=useState('day');
 return <div className="dp" data-theme={theme}><header><h1>Daylight, part by part</h1><p>addr’s design system. Names, homes and most readings on this page are samples.</p>
   <p><button type="button" className="ad-btn" onClick={()=>setTheme(theme==='day'?'night':'day')}>{theme==='day'?'See it at night':'See it by day'}</button> <a href="screens.html">Open the screens</a></p>
   <nav aria-label="Groups">{groups.map(g=><a key={g.name} href={'#'+g.id}>{g.name}</a>)}</nav></header>
  <section><h2>Colours</h2><ul className="dp-colours">{colours.map(c=><li key={c.name}><i style={{background:`var(--${c.name})`}}/><b>{c.name}</b><small>{c.value[theme]}{c.shared?', from the app':''}</small><span>{c.usage}</span></li>)}</ul></section>
  {groups.map(g=><section key={g.name} id={g.id}><h2>{g.name}</h2>{g.parts.map(p=>{const Example=examples[p.name+'Example'];return <article key={p.name} id={p.name}><div className="dp-doc"><h3>{p.name}</h3><Doc text={p.text}/></div><div className="dp-example"><Example/></div></article>})}</section>)}</div>}
if(typeof document!=='undefined'&&document.getElementById('app'))createRoot(document.getElementById('app')).render(<Parts/>);
