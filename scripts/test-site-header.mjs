// Every public page carries the same menu, and a page with nothing to show says why and where to go.
import assert from "node:assert/strict";
import { existsSync,readFileSync } from "node:fs";
import { page } from "./render-page.mjs";

globalThis.pageQuery="";
const menu=html=>{
  const nav=html.match(/<nav[^>]*aria-label="Main"[^>]*>(.*?)<\/nav>/)?.[1];
  assert(nav,"The page has the main menu");
  return Array.from(nav.matchAll(/<a ([^>]*)>([^<]+)<\/a>/g),([,attributes,name])=>({name,href:attributes.match(/href="([^"]*)"/)[1],here:attributes.includes("aria-current")}));
};
const names=["Map","Property","Suburbs","Find sites","Community","Local brief"];

const header=await page("src/components/shell/SiteHeader.tsx");
assert.deepEqual(menu(header({},()=>undefined)).map(link=>link.name),names,"Homes stays out until there is one for sale");
for (const active of names) assert.deepEqual(menu(header({active},()=>undefined)).filter(link=>link.here).map(link=>link.name),[active]);
assert(menu(header({active:"Homes"},()=>undefined)).some(link=>link.name==="Homes" && link.here));
assert(/<a[^>]*href="\/reports"[^>]*aria-current="page"/.test(header({active:"Saved"},()=>undefined)));

const show={
  front:(await page("src/components/landing/Platform.tsx"))({street:{illustrated:true,background:"M0 0H10V10H0Z",context:"M0 0H10V10H0Z",
    sites:[{name:"1 Example Street",area:120,lot:"M0 0H10V10H0Z",roof:"M0 0H10V10H0Z",trees:[]}]},nearby:[]},()=>undefined),
  everything:(await page("src/components/everything/Everything.tsx"))({},()=>undefined),
  missing:(await page("src/app/not-found.tsx"))({},()=>undefined),
  fault:(await page("src/app/error.tsx"))({error:new Error("private words"),reset(){}},()=>undefined),
};
// The tools that fill a screen carry it too, with their own controls beside it or under it.
const explorer=await page("src/components/explorer/Explorer.tsx");
for (const [query,here] of [["","Property"],["view=area","Property"],["view=sites","Find sites"]]) {
  globalThis.pageQuery=query;
  const html=explorer({},()=>undefined);
  assert.deepEqual(menu(html).filter(link=>link.here).map(link=>link.name),[here],"Explorer at "+(query || "start"));
  assert.equal(html.match(/role="search"/g)?.length,1,"One address search at "+(query || "start"));
}
globalThis.pageQuery="";
for (const [name,html] of Object.entries(show)) {
  assert.deepEqual(menu(html).map(link=>link.name),names,name+" has the shared menu");
  assert.equal(html.match(/<h1/g)?.length,1,name+" has one heading");
}
assert(show.missing.includes("Nothing at this address") && show.missing.includes('href="/#search"'));
assert(show.fault.includes("Try again") && !show.fault.includes("private words"),"A fault keeps its details to itself");
for (const html of [show.missing,show.fault]) for (const [,src] of html.matchAll(/<img src="([^"]+)"/g)) assert(existsSync("public"+src),src+" ships with the app");

// The mark in the browser tab is the mark in the menu.
const icon=readFileSync("src/app/icon.svg","utf8"),mark=readFileSync("src/components/shell/AddrMark.tsx","utf8");
for (const colour of ["#ffe682","#ffd21f","#f2a900","#ffc400"]) assert(icon.includes(colour) && mark.includes(colour));
console.log("Verified the shared menu, the not-found and fault pages, and the tab icon.");
