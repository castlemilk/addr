// Renders the landing page with and without the national snapshot. Checks that every section,
// search and example keeps its place, and that no count appears unless the snapshot gave it.
import assert from "node:assert/strict";
import { existsSync,readFileSync } from "node:fs";
import { page } from "./render-page.mjs";

const show=await page("src/components/landing/Platform.tsx");
const lot="M0 0H10V10H0Z";
const street={illustrated:true,background:lot,context:lot,sites:[{name:"1 Example Street",area:120,lot,roof:lot,trees:[]}]};
const render=(query="",props={})=>{
  globalThis.pageQuery=query;
  return show({street,nearby:[],...props},()=>undefined);
};

const plain=render();
for (const id of ["search","questions","sun","layers","studio","suburbs","read","community","knows","scenarios","neighbourhood","fieldwork","workflows"])
  assert(plain.includes('id="'+id+'"'),id+" is on the page");
for (const text of ["What’s it like in Mooroolbark?","Illustration, not a photo of Mooroolbark.","Property report","Photo history","Ask one address anything","Look under the picture",
  "A page for every suburb","Find your community","Try 27 Cambridge Road","Start with a question"]) assert(plain.includes(text),"Keeps "+text);
assert(!plain.includes("addresses to browse"),"No counts without the snapshot");
assert.equal(plain.match(/role="radio"/g).length,11,"Three places to open a search in, and eight places to look at");
assert.equal(plain.match(/<h1/g).length,1);

const report=/\/reports\/[0-9a-f-]+#([a-z]+)/g;
const parts=new Set(Array.from(plain.matchAll(report),match=>match[1]));
const source=["Report","ReportEvidence","ReportGround"].map(name=>readFileSync("src/components/suburbs/"+name+".tsx","utf8")).join("");
assert(parts.size>=6);
for (const id of parts) assert(source.includes('id="'+id+'"'),"The report has a part called "+id);
for (const [,src] of plain.matchAll(/<img src="(\/addr\/[^"]+)"/g)) assert(existsSync("public"+src),src+" ships with the app");

const counted=render("",{coverage:{localities:1500,installed:12,addresses:3400,priced:0}});
for (const text of ["A page for each of 1,500 suburbs","with addresses to browse","3,400"]) assert(counted.includes(text),"Shows "+text);
assert(!counted.includes("with official house prices"),"A missing count is left out");


// The block stands in real sunlight, and the suburb band needs the snapshot for its Census lines.
assert(plain.includes("45% of the open ground") && plain.includes("at 16 Cambridge Road") && plain.includes("heights are assumed"));
assert(plain.includes("7,874 trees") && !plain.includes("being paid off"),"No Census lines without the snapshot");
const read=render("",{homes:{houses:95.4,mortgage:46.2,outright:31.8,rented:20.4}});
for (const text of ["nearly all homes are separate houses","nearly half are still being paid off","2021 Census","owned outright"]) assert(read.includes(text),"Reads "+text);
assert(render("",{homes:{houses:65.7,mortgage:34.6,outright:23.7,rented:36.4}}).includes("more than half of homes are separate houses"));

assert(render("open=report").includes("Read up on any address") && render("open=report").includes("Read the report for"));
const photos=render("open=history");
assert(photos.includes("See what changed on one block") && photos.includes("Compare photos of") && !photos.includes("Change the place"),"Photo history swaps the print for the archive");
console.log("Verified the landing page: every section, links into the report, shipped pictures, and counts only from the snapshot.");
