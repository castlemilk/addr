// The full Daylight token set for the design pages. The app owns its colours in src/app/daylight.css, so any
// colour it has is read from there. The values written here are for tokens that only the design uses so far.
// Run this file to check text and edge contrast in both themes.
import fs from 'node:fs';
const app=fs.readFileSync(new URL('../../../src/app/daylight.css',import.meta.url),'utf8').replace(/\/\*[\s\S]*?\*\//g,'');
const block=s=>Object.fromEntries([...(app.split(s+' {')[1]||'').split('}')[0].matchAll(/--addr-([\w-]+):\s*([^;]+);/g)].map(m=>[m[1],m[2].trim()]));
export const appColours={day:block(':root'),night:block('[data-daylight="night"]')};
const own={'data-building':'building'}; // named differently in the app, and only its day value is shared
const c=(name,day,night,usage)=>{const k=own[name]??name,d=appColours.day[k];return {name,value:{day:d??day,night:(d&&!own[name]?appColours.night[k]??d:night??day)},shared:!!d,usage}};
export const tokens={name:'addr',version:1,
color:{themes:[{id:'day',name:'Day'},{id:'night',name:'Night'}],tokens:[
 c('page','#ffffff','#131130','Page ground. Set ink, soft, roof-text, leaf and water text on it.'),
 c('card','#ffffff','#1e1b48','Raised or bounded surfaces: search, posts, inputs. Takes the same text as page.'),
 c('tint','#f2f1fb','#272357','Quiet fill for notes, tabs, empty states and hovers. ink, soft, roof-text and leaf read on it.'),
 c('line','#dcdcec','#3d3a72','Hairlines between rows. Decorative only, never the edge of a control.'),
 c('edge','#7f7da8','#8f8bc9','Borders of inputs, checkboxes and line buttons, and the hatch for missing data. At least 3:1 on page, card and tint.'),
 c('ink','#1c1a45','#f3f1ff','Headings and body on page, card, tint and sky.'),
 c('soft','#5b5a82','#b9b6e2','Secondary text on page, card, tint and sky. Never on sun.'),
 c('action','#1c1a45','#ffd21f','Main button, current page, selected tab.'),
 c('action-hover','#34316f','#ffe15f','Main button under the pointer.'),
 c('on-action','#ffffff','#1c1a45','Text and icons on action and action-hover.'),
 c('focus','#1c1a45','#ffd21f','3px focus ring with a 3px gap, on every surface but the dial.'),
 c('sun','#ffd21f','#ffd21f','Sunlight, the block of colour behind a place name, the price of a home for sale, and “your call” states. One large sun area per screen.'),
 c('sun-deep','#f2b900','#f2b900','sun under the pointer.'),
 c('on-sun','#1c1a45','#1c1a45','The only text colour on sun and sun-deep.'),
 c('sky','#bfe4ff','#2b2868','Ground behind a standing block or a map. ink and soft read on it.'),
 c('roof','#e2583a','#ff7a57','The thing you are looking at now: selected pin, current hour, a claim that does not hold up. A fill, never body text.'),
 c('on-roof','#16132f','#16132f','Text and icons on roof.'),
 c('roof-text','#b33a1e','#ff9a80','Error text on page, card, tint and roof-tint.'),
 c('roof-tint','#ffe9e2','#4a2338','Ground of a problem notice. Takes ink and roof-text.'),
 c('leaf','#1d6b4b','#8ee0b5','A person has checked it. Text and icons on page, card, tint and leaf-tint. Never used for “good” or “up”.'),
 c('leaf-tint','#dff3e6','#17402f','Ground of a checked chip or notice.'),
 c('water','#1f6fb2','#8fd0ff','Water and flood layers, and their labels on page and card.'),
 c('dial','#1c1a45','#ffd21f','Ground of the sun dial and the save bar. Always the opposite of the page.'),
 c('on-dial','#ffffff','#1c1a45','Text and strokes on dial.'),
 c('dial-tint','#35336a','#f2b900','Inset controls on dial. Takes on-dial.'),
 c('dial-sun','#ffd21f','#1c1a45','The sun handle and the pressed choice on dial.'),
 c('dial-on-sun','#1c1a45','#ffffff','Text on dial-sun.'),
 c('pin','#1c1a45','#f3f1ff','Address pin on a map or block.'),
 c('on-pin','#ffffff','#1c1a45','Text on pin.'),
 c('hour-dawn','#ffd0bd',null,'Sky before the sun is 13 degrees up in the morning. Same in both themes. Takes on-sun text.'),
 c('hour-day','#bfe4ff',null,'Sky through the middle of the day. Takes on-sun text.'),
 c('hour-golden','#ffbe5c',null,'Sky below 13 degrees in the afternoon. Takes on-sun text.'),
 c('hour-night','#2b2868',null,'Sky once the sun is more than 3 degrees down. Takes white text.'),
 c('sun-0','#2b2868',null,'Direct sun scale: 0 hours. The scale runs dark to light, so it reads without colour vision.'),
 c('sun-1','#575196',null,'Direct sun scale: about 2 hours.'),
 c('sun-2','#9a7fae',null,'Direct sun scale: about 4 hours.'),
 c('sun-3','#e0a184',null,'Direct sun scale: about 6 hours.'),
 c('sun-4','#ffd21f',null,'Direct sun scale: 8 hours or more.'),
 c('data-lot','#f7ffcb','#4d5fa3','Lot surface on a plan or block.'),
 c('data-ground','#d4ecab','#33427a','Ground around a lot.'),
 c('data-tree','#3c9460','#4aa184','Tree crowns.'),
 c('data-building','#c9c6e4','#8f8fd0','Other buildings.'),
 c('bar','#8f8bc9','#8f8bc9','Bars for the places you compare against. The place you are reading about uses sun.'),
 c('share-sky','#8fd0ff',null,'Second part of a share bar.'),
 c('share-roof','#ff9a80',null,'Third part of a share bar.'),
 c('share-leaf','#7cc79b',null,'Fourth part of a share bar.'),
 c('share-lilac','#c3b8f5',null,'Fifth part of a share bar.'),
 c('photo-earlier','#ffd21f',null,'Label of the earlier photo. Always with its date.'),
 c('photo-later','#8fd0ff',null,'Label of the later photo. Always with its date.')]},
type:{
 families:{display:'"Funnel Display", system-ui, sans-serif',text:'"Funnel Sans", system-ui, sans-serif'},
 groups:[{name:'Display',family:'display',styles:[
  {name:'place',fontSize:'76px',lineHeight:.98,fontWeight:600,letterSpacing:'-0.035em',sample:'Mooroolbark',usage:'The name of the place, once per page. 40px on a phone.'},
  {name:'title',fontSize:'46px',lineHeight:1.04,fontWeight:600,letterSpacing:'-0.025em',sample:'The day at this home',usage:'Section titles. 29px on a phone.'},
  {name:'heading',fontSize:'26px',lineHeight:1.12,fontWeight:600,letterSpacing:'-0.02em',sample:'$895,000',usage:'Card headings and prices.'},
  {name:'subheading',fontSize:'21px',lineHeight:1.2,fontWeight:600,letterSpacing:'-0.01em',sample:'Roof measures',usage:'Panel headings and note times.'},
  {name:'figure',fontSize:'60px',lineHeight:.98,fontWeight:600,letterSpacing:'-0.045em',sample:'23,059',usage:'One to four figures that carry a section.'}]},
 {name:'Text',family:'text',styles:[
  {name:'lead',fontSize:'18px',lineHeight:1.5,fontWeight:400,sample:'See the light, the homes for sale and the life of a street at any hour.',usage:'First paragraph under a place or title.'},
  {name:'body',fontSize:'16px',lineHeight:1.5,fontWeight:400,sample:'Compare the address with nearby sites and the suburb.',usage:'Everything you read. Keep to 70 characters a line.'},
  {name:'strong',fontSize:'16px',lineHeight:1.5,fontWeight:600,sample:'1,342.7 m²',usage:'Values, labels, links and buttons.'},
  {name:'small',fontSize:'14.5px',lineHeight:1.4,fontWeight:500,sample:'Vicmap property outline',usage:'Sources, dates and hints.'},
  {name:'tick',fontSize:'13px',lineHeight:1.3,fontWeight:600,sample:'6 am',usage:'Chart ticks and map labels. Nothing is set smaller.'}]}]},
spacing:{tokens:[['space-1','4px','Between an icon and its count.'],['space-2','8px','Between chips, pins and buttons.'],['space-3','12px','Between rows and inside small cards.'],['space-4','16px','Phone gutter and form gaps.'],['space-5','24px','Card padding and card gaps.'],['space-6','32px','Between a title and its content.'],['space-7','48px','Phone section padding.'],['space-8','72px','Between columns on a wide screen.'],['space-9','96px','Desktop section padding.']].map(([name,value,usage])=>({name,value,usage}))},
radius:{tokens:[['radius-sm','8px','Bars, chart columns and swatches.'],['radius-md','14px','Inputs and queue rows.'],['radius-lg','26px','Cards, photos and panels, with one square corner.'],['radius-pill','999px','Buttons, tabs and chips.']].map(([name,value,usage])=>({name,value,usage}))},
shadow:{note:'Shadows on addr are sunlight. The interface has one, for the floating dial.',tokens:[{name:'shadow-float',value:{day:'0 14px 34px -12px #0b0a2a99',night:'0 14px 34px -12px #000000cc'},usage:'The sun dial when it floats over a page. Nothing else.'}]}};
const L=h=>{const v=[1,3,5].map(i=>parseInt(h.slice(i,i+2),16)/255).map(x=>x<=.03928?x/12.92:((x+.055)/1.055)**2.4);return .2126*v[0]+.7152*v[1]+.0722*v[2]};
export const ratio=(a,b)=>{const [x,y]=[L(a),L(b)].sort((p,q)=>q-p);return (x+.05)/(y+.05)};
const T=Object.fromEntries(tokens.color.tokens.map(t=>[t.name,t.value]));
const need=[['ink','page card tint sky roof-tint',4.5],['soft','page card tint sky',4.5],['roof-text','page card tint roof-tint',4.5],['leaf','page card tint leaf-tint',4.5],['water','page card',4.5],['on-action','action action-hover',4.5],['on-sun','sun sun-deep hour-dawn hour-day hour-golden photo-later',4.5],['on-roof','roof',4.5],['on-dial','dial dial-tint',4.5],['dial-on-sun','dial-sun',4.5],['on-pin','pin',4.5],['edge','page card tint',3],['focus','page card tint sky',3],['roof','page card tint',3]];
let bad=0;for(const th of ['day','night'])for(const [f,gs,m] of need)for(const g of gs.split(' ')){const r=ratio(T[f][th],T[g][th]);if(r<m){bad++;console.log('LOW',th,f,g,r.toFixed(2))}}
export const low=bad;
if(process.argv[1]?.endsWith('tokens.mjs'))console.log(bad?bad+' pairs are too faint':'Contrast holds in both themes');
export const css=()=>{const v=th=>tokens.color.tokens.map(t=>`--${t.name}:${t.value[th]}`).join(';')+';'+tokens.shadow.tokens.map(t=>`--${t.name}:${t.value[th]}`).join(';');
 return `/* generated by docs/design/daylight/build.mjs */\n:root,[data-theme="day"]{${v('day')}}\n[data-theme="night"]{${v('night')}}\n:root{${[...tokens.spacing.tokens,...tokens.radius.tokens].map(t=>`--${t.name}:${t.value}`).join(';')};--font-display:${tokens.type.families.display};--font-text:${tokens.type.families.text}}\n`+tokens.type.groups.flatMap(g=>g.styles.map(s=>`.${s.name}{font-family:var(--font-${g.family});font-size:${s.fontSize};line-height:${s.lineHeight};font-weight:${s.fontWeight}${s.letterSpacing?';letter-spacing:'+s.letterSpacing:''}}`)).join('\n')+'\n'};
