// Renders the front page with and without the national snapshot, and the parts of /everything that stood on it before.
// Checks that every section, search and example is on one of them, that old links still lead there, and that no count
// appears unless the snapshot gave it.
import assert from "node:assert/strict";
import { existsSync,readFileSync } from "node:fs";
import ts from "typescript";
import { page } from "./render-page.mjs";

const show=await page("src/components/landing/Platform.tsx"),more=await page("src/components/everything/Everything.tsx");
const source=readFileSync("src/lib/landing-tour.ts","utf8");
const {tour,movedTo}=await import("data:text/javascript;base64,"+Buffer.from(ts.transpileModule(source,{compilerOptions:{module:ts.ModuleKind.ESNext,target:ts.ScriptTarget.ES2022}}).outputText).toString("base64"));
const lot="M0 0H10V10H0Z";
const street={illustrated:true,background:lot,context:lot,sites:[{name:"1 Example Street",area:120,lot,roof:lot,trees:[]}]};
const render=(query="",props={})=>{
  globalThis.pageQuery=query;
  return show(props,()=>undefined);
};
const works=(shown={},props={})=>{globalThis.pageQuery="";return more({shown:{street,nearby:[],...shown},...props},()=>undefined);};

const plain=render(),rest=works();
for (const id of ["search","questions","suburbs","councils","community"]) assert(plain.includes('id="'+id+'"'),id+" is on the front page");
assert.deepEqual([...plain.slice(plain.indexOf("<main")).matchAll(/<section [^>]*id="([a-z]+)"/g)].map(m=>m[1]),["search","questions","suburbs","councils","community"],"Four parts under the search");
// Everything else moved together, and its old address on the front page still finds it.
for (const [id,name] of tour) {
  assert.equal(movedTo("#"+id),"/everything#"+id);
  if (id==="nearby") {assert(!rest.includes('href="#nearby"'),"Nothing on record nearby, so nothing to try");continue;}
  assert(rest.includes('id="'+id+'"') && !plain.includes('id="'+id+'"'),id+" has moved to /everything");
  assert(rest.includes('<a href="#'+id+'">'+name+"</a>"),id+" is listed above them");
}
assert.equal(movedTo("#nearby","?q=x&example=pins"),"/everything?example=pins#nearby");
for (const stays of ["","#search","#suburbs","#community","#questions"]) assert.equal(movedTo(stays),undefined);
for (const href of ["/everything","/council","/council/compare","/suburbs"]) assert(plain.includes('href="'+href+'"'),"The front page leads to "+href);
for (const text of ["What’s it like in Mooroolbark?","Illustration, not a photo of Mooroolbark.","Report","Photos","Ask one address anything",
  "A page for every suburb","Find your community","What people are talking about","Try 27 Cambridge Road","Everything addr does"]) assert(plain.includes(text),"Keeps "+text);
for (const text of ["Look under the picture","Start with a question","addr tells you when it doesn’t know","Catch a missed corner"]) assert(rest.includes(text),"Keeps "+text);
assert(!(plain+rest).includes("addresses to browse"),"No counts without the snapshot");
assert.equal(plain.match(/role="radio"/g).length,11,"Three places to open a search in, and eight places to look at");
assert.equal(plain.match(/<h1/g).length,1);
assert.equal(rest.match(/<h1/g).length,1);

const report=/\/reports\/[0-9a-f-]+#([a-z]+)/g;
const parts=new Set(Array.from((plain+rest.slice(rest.indexOf('id="tour"'))).matchAll(report),match=>match[1]));
const parted=["Report","ReportEvidence","ReportGround"].map(name=>readFileSync("src/components/suburbs/"+name+".tsx","utf8")).join("");
assert(parts.size>=6);
for (const id of parts) assert(parted.includes('id="'+id+'"'),"The report has a part called "+id);
for (const [,src] of (plain+rest).matchAll(/<img src="(\/addr\/[^"]+)"/g)) assert(existsSync("public"+src),src+" ships with the app");

const counted=(coverage=>render("",{coverage})+works({},{coverage}))({localities:1500,installed:12,addresses:3400,priced:0});
for (const text of ["A page for each of 1,500 suburbs","with addresses to browse","3,400"]) assert(counted.includes(text),"Shows "+text);
assert(!counted.includes("with official house prices"),"A missing count is left out");


// The block stands in real sunlight, and the suburb band needs the snapshot for its Census lines.
assert(rest.includes("45% of the open ground") && rest.includes("at 16 Cambridge Road") && rest.includes("heights are assumed"));
assert(rest.includes("7,874 trees") && !rest.includes("being paid off"),"No Census lines without the snapshot");
const read=works({homes:{houses:95.4,mortgage:46.2,outright:31.8,rented:20.4}});
for (const text of ["nearly all homes are separate houses","nearly half are still being paid off","2021 Census","owned outright"]) assert(read.includes(text),"Reads "+text);
assert(works({homes:{houses:65.7,mortgage:34.6,outright:23.7,rented:36.4}}).includes("more than half of homes are separate houses"));

// An address opens on its report first. The map and the photos can still be asked for, and an old ?open=report link is the front page.
assert(plain.includes('href="/reports/32db808e-1bd3-454c-a020-8512ee05b6e5"') && /aria-checked="true"[^>]*>(?:(?!<\/button>)[^])*Report<\/button>/.test(plain) && plain.includes("Address, suburb or council"));
assert.equal(render("open=report"),plain);
assert(render("open=map").includes("See any address on the map") && render("open=map").includes('href="/map?address=29790'));
const photos=render("open=history");
assert(photos.includes("See what changed on one block") && photos.includes("Compare photos of") && !photos.includes("Change the place"),"Photo history swaps the print for the archive");
console.log("Verified the landing page: every section, links into the report, shipped pictures, and counts only from the snapshot.");
