// Builds the Daylight design pages into docs/design/daylight/out. Nothing in the app imports them.
//   node docs/design/daylight/build.mjs
// Then open out/index.html in a browser. The type comes from Google Fonts, like the app's.
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {build as bundle} from 'esbuild';
import {css,tokens} from './tokens.mjs';

export const here=path.dirname(fileURLToPath(import.meta.url)),root=path.resolve(here,'../../..');
const read=f=>fs.readFileSync(path.join(here,f),'utf8');

/** parts.md as data: groups, each with the name and words of its parts. */
export const guide=()=>read('parts.md').split(/\n## /).slice(1).map(g=>{const [head,...parts]=g.split(/\n### /),name=head.trim();
 return {name,id:name.toLowerCase().replace(/ /g,'-'),parts:parts.map(p=>{const i=p.indexOf('\n');return {name:p.slice(0,i).trim(),text:p.slice(i).trim()}})}});

const words={name:'daylight-guide',setup(b){
 b.onResolve({filter:/^daylight:guide$/},()=>({path:'guide',namespace:'daylight'}));
 b.onLoad({filter:/.*/,namespace:'daylight'},()=>({contents:JSON.stringify({groups:guide(),colours:tokens.color.tokens}),loader:'json'}))}};
/** The esbuild settings that the pages and scripts/test-daylight-design.mjs share. */
export const settings={bundle:true,jsx:'automatic',charset:'utf8',alias:{'@':path.join(root,'src')},plugins:[words],logLevel:'warning'};

// Pictures that the app already has are used from public/, so the design never keeps a second copy.
const community=path.join(root,'public/addr/community'),prints=path.join(community,'landscapes');
/** [name under out/img, file it comes from, width to shrink to] */
export function pictures(){const list=[];
 for(const d of ['homes','prints','spots'])for(const f of fs.readdirSync(path.join(here,'assets',d)))list.push([f,path.join(here,'assets',d,f)]);
 for(const f of fs.readdirSync(prints))if(/^([A-Z]+|\d{5}|canopy|creek|skyline)\.webp$/.test(f))list.push(['p/'+f,path.join(prints,f)],['t/'+f,path.join(prints,f),660]);
 const own=path.join(community,'neighbourhood.webp'); // Mooroolbark's own print
 return [...list,['p/21755.webp',own],['t/21755.webp',own,660],['portraits.webp',path.join(community,'portraits.webp')]]}

const page=(title,name,body='<div id="app"></div>')=>`<!doctype html>
<html lang="en-AU" data-theme="day"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>${title}</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Funnel+Display:wght@500;600;700&family=Funnel+Sans:wght@400;500;600;700&display=swap"><link rel="stylesheet" href="daylight.css">${name?`<link rel="stylesheet" href="${name}.css">`:''}</head>
<body>${body}${name?`<script src="${name}.js"></script>`:''}</body></html>
`;

export async function build(out=path.join(here,'out')){
 fs.rmSync(out,{recursive:true,force:true});for(const d of ['p','t'])fs.mkdirSync(path.join(out,'img',d),{recursive:true});
 await bundle({...settings,entryPoints:{parts:path.join(here,'parts/page.jsx'),screens:path.join(here,'screens/main.jsx')},outdir:out,minify:true,define:{'process.env.NODE_ENV':'"production"'}});
 const write=(f,t)=>fs.writeFileSync(path.join(out,f),t);
 write('daylight.css',css()+read('parts/bundle.css')+'\n:root{--portraits:url("img/portraits.webp")}\n');
 write('parts.css','body{margin:0}\n'+read('parts/page.css'));write('screens.css',read('screens/app.css'));
 write('parts.html',page('Daylight, part by part','parts'));write('screens.html',page('addr main screens','screens'));
 write('index.html',page('Daylight, addr’s design','','<main style="max-width:640px;margin:12vh auto;padding:0 24px;font:400 18px/1.5 var(--font-text)"><h1 class="title">Daylight, addr’s design</h1><p><a href="parts.html">Every part, with what it’s for</a></p><p><a href="screens.html">The main screens, joined up</a></p><p><a href="screens.html#everything">A list of every feature, and where it’s drawn</a></p></main>'));
 const {default:sharp}=await import('sharp');
 await Promise.all(pictures().map(([to,from,width])=>width?sharp(from).resize({width,height:width/3,fit:'cover'}).webp({quality:80}).toFile(path.join(out,'img',to)):fs.promises.copyFile(from,path.join(out,'img',to))));
 return out}

if(process.argv[1]===fileURLToPath(import.meta.url))console.log('Open '+path.relative(process.cwd(),path.join(await build(),'index.html')));
