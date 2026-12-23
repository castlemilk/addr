import {AD} from './geo.js';
export {AD};
// Which light it is: dawn, day, golden or night, from the real sun height for Melbourne.
export const phase=(hour,season='summer')=>{const a=AD.sun(season,hour).alt;return a<-3?'night':a<13?(hour<12?'dawn':'golden'):'day'};
export const SKY={dawn:'#ffd0bd',day:'#bfe4ff',golden:'#ffbe5c',night:'#2b2868'};
const G={night:{ground:'#33427a',lot:'#4d5fa3',cast:'#2a3668',wall:'#8f8fd0',roof:'#6f6fb4',tree:'#26506b',edge:'#54497f'},
 golden:{ground:'#ecd884',lot:'#fff0b0',cast:'#a98fa0',wall:'#ffe9c8',roof:'#fff0dc',tree:'#5f8a47',edge:'#b9713f'},
 dawn:{ground:'#dfe6a6',lot:'#fff7cf',cast:'#9aa7ab',wall:'#fff1e4',roof:'#fff6ee',tree:'#4d9260',edge:'#c58a66'},
 day:{ground:'#d4ecab',lot:'#f7ffcb',cast:'#82b79b',wall:'#ffffff',roof:'#f6f4fb',tree:'#3c9460',edge:'#c79a63'}};
export const blockColours=(h,s)=>({...G[phase(h,s)],own:'#e2583a',shade:'#26236b',line:'#ffffff'});
export const clock=AD.fmtHour;
/* sunrise, sunset and the highest sun on the 15th of a month, worked out for Mooroolbark on local time */
export const daylight=m=>{const doy=[15,46,74,105,135,166,196,227,258,288,319,349][m],tz=m<3||m>8?11:10,r=Math.PI/180,g=2*Math.PI/365*(doy-1),la=-37.7896*r,eq=229.18*(.000075+.001868*Math.cos(g)-.032077*Math.sin(g)-.014615*Math.cos(2*g)-.040849*Math.sin(2*g)),d=.006918-.399912*Math.cos(g)+.070257*Math.sin(g)-.006758*Math.cos(2*g)+.000907*Math.sin(2*g)-.002697*Math.cos(3*g)+.00148*Math.sin(3*g),ha=Math.acos(Math.cos(90.833*r)/(Math.cos(la)*Math.cos(d))-Math.tan(la)*Math.tan(d))/r,noon=(720-4*145.3128-eq+60*tz)/60;return {from:noon-ha/15,to:noon+ha/15,hours:ha/7.5,high:Math.round(90-Math.abs(-37.7896-d/r))}};
export const hm=h=>{const t=Math.round(h*60),a=Math.floor(t/60),b=t%60;return `${a%12||12}:${String(b).padStart(2,'0')} ${a<12?'am':'pm'}`};
