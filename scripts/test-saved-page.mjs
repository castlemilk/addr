// Renders the saved page with a made-up shortlist. Checks that every list, link and control keeps its
// place, that each row of the comparison has its own scale, and that a missing measure gets no bar.
import assert from "node:assert/strict";
import { page } from "./render-page.mjs";

const show=await page("src/components/suburbs/Shortlist.tsx");
const uuid=n=>"00000000-0000-4000-8000-00000000000"+n;
const home=n=>({kind:"address",id:uuid(n),label:n+" EXAMPLE STREET, FILLTOWN VIC 3999"});
// A hipped roof, ten metres by eight, with a four metre ridge.
const [low,high]=[2.5,4.5];
const points=[[0,0,low],[10,0,low],[10,8,low],[0,8,low],[3,4,high],[7,4,high],[0,0,0],[10,0,0],[10,8,0],[0,8,0]];
const faces=[[[0,1],180],[[2],90],[[3,4],0],[[5],270]].map(([triangles,bearing],i)=>({triangles,bearing,planM2:i%2 ? 12 : 28,surfaceM2:i%2 ? 14.4 : 31.3,pitchDegrees:i%2 ? 33.7 : 26.6}));
const model={profile:"estimated",points,groups:{roof:[0,1,5,0,5,4,1,2,5,2,3,4,2,4,5,3,0,4],walls:[6,7,1,6,1,0,7,8,2,7,2,1,8,9,3,8,3,2,9,6,0,9,0,3]},catchment:{facets:faces}};
const record=(n,metrics,links={})=>({p:{address:{uuid:uuid(n),name:home(n).label},metrics,links,pinCount:1}});
const compared=[{...record(1,{lot:600,solar:6,canopy:20},{model:"/model"}),value:{available:true,lowAud:500000,highAud:600000}},record(2,{lot:300,canopy:0})];
const render=(saved,data=compared)=>{
  globalThis.pageQuery="";
  globalThis.pageSaved=saved;
  return show({},url=>url.startsWith("/model") ? model : url.includes(",") ? data : undefined);
};

const none=render([]);
for (const text of ["Saved in this browser only.","Open a property report and choose Save property","Choose Save suburb on a suburb’s page","Use Save search in Suburbs or Find sites"]) assert(none.includes(text),"Says "+text);
assert(!none.includes("Weekly digest</a></nav>") && !none.includes("Side by side"));

const full=render([home(1),home(2),home(3),home(4),home(5),{kind:"suburb",id:"20682",label:"Croydon VIC"},{kind:"street",id:"29998:EXAMPLE STREET",label:"Example Street, Filltown VIC"},
  {kind:"search",id:"search:q=fill",label:"Victoria · Population · from 1000",query:"q=fill&state=VIC"},{kind:"site",id:"site:minLotM2=700",label:"Mooroolbark sites · from 700 m²",query:"minLotM2=700"}]);
for (const text of ["Weekly digest","Find properties","Local brief","Explore suburbs","Side by side","Indicative range","$500,000 – $600,000","Unavailable","Addresses at pin","A dash means unknown.","6, mostly unchecked","Population · from 1000"])
  assert(full.includes(text),"Keeps "+text);
for (const label of [home(1).label,"Croydon VIC","Mooroolbark sites · from 700 m²"]) assert(full.includes('aria-label="Remove '+label+'"'),"Can remove "+label);
for (const href of ["/reports/"+uuid(1),"/suburbs/vic/20682","/brief?place=20682","/brief?place=29998%3AEXAMPLE+STREET","/suburbs?q=fill&amp;state=VIC","/explore?view=sites&amp;minLotM2=700"]) assert(full.includes('href="'+href+'"'),"Links to "+href);
assert.equal(full.match(/type="checkbox"[^>]*checked/g).length,4,"Four homes fit side by side");
const row=label=>full.split("<tr>").find(part=>part.includes(">"+label+"<"));
assert(row("Lot area").includes("width:100%") && row("Lot area").includes("width:50%"),"Each row has its own scale");
assert(row("Canopy").match(/width:/g).length===1,"Zero has no bar either");
assert(!row("Solar marks in photos").includes("width:") && row("Frontage").match(/—/g).length===2 && !row("Frontage").includes("width:"));
assert(full.includes('aria-label="The roof of 1 Example Street"') && full.includes('aria-label="No measured roof"'),"Only a measured roof is drawn");
assert(full.includes("/addr/community/landscapes/20682.webp"),"A suburb shows its own print");
assert(render([home(1)],undefined).includes("Save another to compare them"));
console.log("Verified the saved page: homes, places and searches, with a comparison that never fills a gap.");
