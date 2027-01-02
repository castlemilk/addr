// Every public page carries the same menu and one search, and a page with nothing to show says why and where to go.
import assert from "node:assert/strict";
import { existsSync,readFileSync } from "node:fs";
import { page } from "./render-page.mjs";

globalThis.pageQuery="";
const menu=html=>{
  const nav=html.match(/<nav[^>]*aria-label="Main"[^>]*>(.*?)<\/nav>/)?.[1];
  assert(nav,"The page has the main menu");
  return Array.from(nav.matchAll(/<a ([^>]*)><svg.*?<\/svg>([^<]+)<\/a>/g),([,attributes,name])=>({name,href:attributes.match(/href="([^"]*)"/)[1],here:attributes.includes("aria-current")}));
};
const names=["Map","Suburbs","Councils","Community"];
const beneath=html=>Array.from((html.match(/<nav[^>]*aria-label="In [^"]*"[^>]*>(.*?)<\/nav>/)?.[1] ?? "").matchAll(/<a ([^>]*)>([^<]+)<\/a>/g),([,attributes,name])=>[name,attributes.match(/href="([^"]*)"/)[1],attributes.includes('aria-current="page"')]);
const searches=html=>html.match(/role="search"/g)?.length ?? 0;

const header=await page("src/components/shell/SiteHeader.tsx");
assert.deepEqual(menu(header({},()=>undefined)).map(link=>link.name),names,"Homes stays out until there is one for sale");
assert.deepEqual(menu(header({active:"Homes"},()=>undefined)).map(link=>link.name),["Map","Homes","Suburbs","Councils","Community"]);
for (const [active,entry] of [...names.map(name=>[name,name]),["Find sites","Map"],["Local brief","Community"],["Weekly digest","Community"],["Property",undefined],["Saved",undefined]])
  assert.deepEqual(menu(header({active},()=>undefined)).filter(link=>link.here).map(link=>link.name),entry ? [entry] : [],active+" belongs to "+entry);
// What left the menu stands in a row under the entry it belongs to, at the address it always had.
assert.deepEqual(beneath(header({active:"Map"},()=>undefined)),[["Property map","/map",true],["Find a block that fits","/explore?view=sites",false]]);
assert.deepEqual(beneath(header({active:"Local brief",place:"21755"},()=>undefined)),[["Discussions","/community?place=21755",false],["Local brief","/brief?place=21755",true],["Weekly digest","/brief/weekly",false]]);
assert.deepEqual(beneath(header({active:"Suburbs"},()=>undefined)),[]);
// One search on every page: the menu's own, unless the page is a search itself.
assert.equal(searches(header({},()=>undefined)),1);
assert.equal(searches(header({search:false},()=>undefined)),0);
assert(menu(header({active:"Homes"},()=>undefined)).some(link=>link.name==="Homes" && link.here));
assert(/<a[^>]*href="\/reports"[^>]*aria-current="page"/.test(header({active:"Saved"},()=>undefined)));

const show={
  front:(await page("src/components/landing/Platform.tsx"))({},()=>undefined),
  everything:(await page("src/components/everything/Everything.tsx"))({shown:{street:{illustrated:true,background:"M0 0H10V10H0Z",context:"M0 0H10V10H0Z",
    sites:[{name:"1 Example Street",area:120,lot:"M0 0H10V10H0Z",roof:"M0 0H10V10H0Z",trees:[]}]},nearby:[]}},()=>undefined),
  missing:(await page("src/app/not-found.tsx"))({},()=>undefined),
  fault:(await page("src/app/error.tsx"))({error:new Error("private words"),reset(){}},()=>undefined),
};
// The tools that fill a screen carry it too, with their own controls beside it or under it.
const explorer=await page("src/components/explorer/Explorer.tsx");
for (const [query,here] of [["",[]],["view=area",[]],["view=sites",["Map"]]]) {
  globalThis.pageQuery=query;
  const html=explorer({},()=>undefined);
  assert.deepEqual(menu(html).filter(link=>link.here).map(link=>link.name),here,"Explorer at "+(query || "start"));
  assert.equal(html.match(/role="search"/g)?.length,1,"One address search at "+(query || "start"));
  // Find sites searches from the menu's own place, beside the name, as every other page does.
  if (query==="view=sites") assert(html.indexOf('role="search"')<html.indexOf('aria-label="Main"'),"Find sites keeps its search before the menu");
}
globalThis.pageQuery="";
for (const [name,html] of Object.entries(show)) {
  assert.deepEqual(menu(html).map(link=>link.name),names,name+" has the shared menu");
  assert.equal(html.match(/<h1/g)?.length,1,name+" has one heading");
  assert.equal(html.includes('aria-label="Search addr"'),name!=="front",name+" has the menu’s search unless it has a larger one");
}
assert(show.missing.includes("Nothing at this address") && show.missing.includes('href="/#search"'));
assert(show.fault.includes("Try again") && !show.fault.includes("private words"),"A fault keeps its details to itself");
for (const html of [show.missing,show.fault]) for (const [,src] of html.matchAll(/<img src="([^"]+)"/g)) assert(existsSync("public"+src),src+" ships with the app");

// A search that stands low on a phone moves up when its list opens, or the list would open behind that bar.
const {makeRoomBelow}=await import("../src/lib/room-below.ts"),moved=[];
const low=(top,phone=true)=>{
  moved.length=0;
  globalThis.window={innerHeight:844,matchMedia:()=>({matches:phone}),scrollBy:(x,y)=>moved.push(y)};
  makeRoomBelow({getBoundingClientRect:()=>({top,bottom:top+64})});
  delete globalThis.window;
  return moved[0];
};
assert.equal(low(690),678,"A search just above the bar goes to the top");
assert.equal(low(120),undefined,"One with room under it stays where it is");
assert.equal(low(690,false),undefined,"A laptop has no bar");
assert.equal(low(12),undefined,"One already at the top has nowhere to go");

// On a phone the menu is a bar along the bottom. Whatever else floats there, and the map, make room for it.
const css=readFileSync("src/components/shell/SiteHeader.module.css","utf8");
assert.match(css,/:global\(html\):has\(\.nav\) :global\(body\) \{ padding-bottom:var\(--addr-bar\) \}/);
for (const file of ["src/components/suburbs/directory.module.css","src/components/suburbs/shortlist.module.css","src/components/design/storm.module.css","src/app/community/community.css","src/app/map/map.css"])
  assert.match(readFileSync(file,"utf8"),/var\(--addr-bar, ?0px\)/,file+" clears the menu");

// The mark in the browser tab is the mark in the menu.
const icon=readFileSync("src/app/icon.svg","utf8"),mark=readFileSync("src/components/shell/AddrMark.tsx","utf8");
for (const colour of ["#ffe682","#ffd21f","#f2a900","#ffc400"]) assert(icon.includes(colour) && mark.includes(colour));
console.log("Verified the shared menu, its rows and its search, the not-found and fault pages, and the tab icon.");

// Reports give every button the colour of the words around it, more strongly than one class can, and that is dark on this one.
const top=readFileSync("src/components/property/addresstop.module.css","utf8");
assert(/\.top\.top \.save \{[^}]*color:var\(--addr-on-action\)/.test(top),"The Save button's words show on every page about an address");
assert(!/,\s*\/\*/.test(top),"No rule runs on into the next one");
