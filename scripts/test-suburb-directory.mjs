// Renders the suburbs map and list with made-up localities. Checks that every filter, link and
// action keeps its place, and that a locality without a figure never gets one.
import assert from "node:assert/strict";
import { page } from "./render-page.mjs";

const show=await page("src/components/suburbs/Directory.tsx");
const suburb=(salCode,name,extra)=>({salCode,name,slug:name.toLowerCase(),state:"VIC",postcodes:["3999"],areaKm2:10,lat:-37,lon:145,bounds:[],
  population:null,medianIncome:null,medianRent:null,price:null,period:null,frequency:null,growth:null,amenityScore:null,elevationM:null,
  floodPercent:null,bushfirePercent:null,planningCoverage:null,zone:null,addresses:0,...extra});
const release={version:"a".repeat(64),createdAt:"2026-01-01T00:00:00Z",geographicLocalities:400,sourceEntries:9,linkedPairs:0,addresses:9,
  coverage:{installed:2},states:{NSW:150,VIC:120},sources:[]};
const results=[suburb("20682","Filltown",{population:4000,addresses:12,price:600000,period:"2025-12-31",frequency:"A",growth:-4}),
  suburb("29997","Halfway",{population:1000}),suburb("29999","Gapton")];
const list={release,results,measure:"population",measured:3,page:{limit:25,offset:0,total:4,nextOffset:null}};
const render=(query="",data=list,near={suburbs:[],councils:[]})=>{
  globalThis.pageQuery=query;
  return show({release},url=>url.includes("near=") ? near : url.includes("/map") ? undefined : data);
};

const full=render();
for (const text of ["Every suburb in Australia","400 suburbs, towns and localities","4 localities","Filters","Colour by","Search this area","Save search","Discuss Australia","Updates",">Compare<",
  "Filltown","12 addresses","4,000","75%","of 4 localities have a figure","have none yet","Sources and coverage"]) assert(full.includes(text),"Keeps "+text);
for (const label of ["Search suburbs","State","Colour by","All of Australia","New South Wales","Victoria","Compare Filltown VIC"]) assert(full.includes('aria-label="'+label+'"'),"Keeps the control "+label);
const tile=name=>full.split("<button ").find(part=>part.includes('aria-label="'+name+'"'));
assert(tile("New South Wales").includes("<small>150</small>") && tile("Queensland").includes("<small></small>"),"A state without a count has no zero");
const row=name=>full.split("<li ").find(part=>part.includes(">"+name+"<"));
assert(row("Filltown").includes("width:100%") && row("Halfway").includes("width:25%"),"Bars share a scale");
assert(row("Gapton").includes("—") && !row("Gapton").includes("width:"),"A missing figure has no bar");
assert(row("Filltown").includes("<img") && !row("Gapton").includes("<img"),"A locality without its own print shows its letter");

const victoria=render("state=VIC&measure=growth&compare=20682&pick=20682");
for (const text of ["<h1>Victoria</h1>","120 suburbs, towns and localities","Discuss VIC","Compare (1)",'data-below="true"',"Open suburb"]) assert(victoria.includes(text),"Shows "+text);
// On a phone the list is a long way below the search, so the search says what it found and leads to it.
assert(render("q=fill").includes('href="#list">4 matches. See the list') && render("q=fill").includes('id="list"'),"A search leads to its list");
assert(!full.includes('href="#list"'),"No link without a search");
const none=render("q=zzz",{...list,results:[],measured:0,page:{...list.page,total:0}});
assert(none.includes("No matching localities") && none.includes("Reset search") && none.includes("No matches. Change the search") && none.includes("No localities to count."),"An empty search says so");
// The first answers are links right under the box, so nobody has to scroll to a list to open one.
const quick=html=>/<ul aria-label="Quick matches">.*?<\/ul>/.exec(html)?.[0] ?? "";
assert(/href="\/suburbs\/vic\/filltown[^"]*"/.test(quick(render("q=fill"))) && render("q=fill").includes("All 4 matches") && !quick(full),"A search answers under its box");
assert(!quick(none),"No box of answers when there are none");
// A name spelt one letter wrong, and a council, are both offered instead of a dead end.
const guess=render("q=filtown",{...list,results:[],measured:0,page:{...list.page,total:0}},{suburbs:[suburb("20682","Filltown")],councils:[{name:"Northvale",state:"VIC",suburbs:4,path:"/council/vic/northvale",code:"1",exact:true}]});
assert(guess.includes("Did you mean:") && guess.includes("Filltown, VIC</a>?") && quick(guess).includes('href="/council/vic/northvale"') && guess.includes("is a council in VIC"),"A near miss is offered");
assert(!render("q=fill",list,{suburbs:[suburb("20683","Hilltown")],councils:[]}).includes("Hilltown"),"A guess never sits beside a real match");
// A saved search is still saved after the map moves, and a state that isn't one is no filter.
globalThis.pageSaved=[{id:"search:q=fill",kind:"search",label:"fill",query:"q=fill&map=-37,145,8"}];
assert(render("q=fill&map=-36,144,9").includes(">Saved<") && render("q=filltown&map=-37,145,8").includes(">Save search<"),"Moving the map doesn’t make another search");
// The way to the comparison follows the list, and waits for a second suburb.
const bar=html=>/<div [^>]*aria-label="Suburbs to compare">.*?<\/div>/.exec(html)?.[0] ?? "";
assert(!bar(full) && bar(victoria).includes("1 suburb chosen. Add another") && /<button type="button" disabled="">Compare/.test(bar(victoria)),"One suburb can’t be compared yet");
assert(bar(render("compare=20682,29997")).includes("2 suburbs chosen<") && !bar(render("compare=20682,29997")).includes("disabled"),"Two can");
globalThis.pageSaved=undefined;
const asked=[];globalThis.pageQuery="state=ZZ";
assert(show({release},url=>{asked.push(url);return url.includes("/map") ? undefined : list;}).includes("Every suburb in Australia") && !asked.some(url=>/state=/.test(url)));
console.log("Verified the suburbs map and list: every control, shared scales, and gaps that read as gaps.");
