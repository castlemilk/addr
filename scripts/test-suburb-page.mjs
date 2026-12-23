// Renders the suburb page with complete and with missing evidence. The figures are made up
// and stay in this file. Checks that every measure keeps its place and that a gap reads as a gap.
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import path from "node:path";
import { build } from "esbuild";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";

const shims={
  "next/link":`import React from "react";export default ({prefetch,...p})=>React.createElement("a",p)`,
  "next/image":`import React from "react";export default ({src,alt})=>React.createElement("img",{src,alt})`,
  "next/navigation":`export const useSearchParams=()=>new URLSearchParams();export const useRouter=()=>({})`,
  "next/font/google":`const font=()=>({variable:"font"});export const Funnel_Display=font,Funnel_Sans=font`,
  evidence:`export const useEvidence=url=>({data:url && globalThis.suburbEvidence(url),pending:false,error:null,retry(){}})`,
};
const {outputFiles}=await build({entryPoints:["src/components/suburbs/Profile.tsx"],bundle:true,write:false,platform:"node",format:"cjs",
  packages:"external",jsx:"automatic",alias:{"@":path.resolve("src")},outfile:"suburb-page.cjs",
  loader:{".module.css":"local-css",".css":"empty"},plugins:[{name:"shims",setup(b) {
    b.onResolve({filter:/^next\//},({path:id})=>({path:id,namespace:"shim"}));
    b.onResolve({filter:/sites\/client$/},()=>({path:"evidence",namespace:"shim"}));
    b.onLoad({filter:/.*/,namespace:"shim"},({path:id})=>({contents:shims[id],loader:"js",resolveDir:process.cwd()}));
  }}]});
const out={exports:{}};
new Function("module","exports","require",outputFiles.find(f=>f.path.endsWith(".cjs")).text)(out,out.exports,createRequire(import.meta.url));

const place=(salCode,name,extra)=>({salCode,name,slug:name.toLowerCase(),state:"VIC",postcodes:["3999"],areaKm2:10,lat:-37,lon:145,bounds:[],
  population:null,medianAge:null,medianIncome:null,medianRent:null,price:null,period:null,frequency:null,growth:null,amenityScore:null,elevationM:null,
  floodPercent:null,bushfirePercent:null,planningCoverage:null,zone:null,addresses:0,analysed:0,linkedPairs:0,sites:0,...extra});
const release={version:"a".repeat(64),createdAt:"2026-01-01T00:00:00Z",geographicLocalities:2,sourceEntries:0,linkedPairs:0,sources:[]};
const gaps={release,notes:[],similar:[],neighbours:[],market:[],amenities:{},census:{},elevation:{},hazards:{},planning:null,heat:null,listings:null,
  connectivity:null,council:null,benchmarks:null};
function render(data) {
  globalThis.suburbEvidence=url=>url.includes("boundary") || url.includes("properties") ? undefined : data;
  const html=renderToStaticMarkup(createElement(out.exports.default,{s:data.suburb,scene:"21755"}));
  assert(!/NaN|undefined|Infinity/.test(html),"No broken figure reaches the page");
  return html;
}

const empty=render({...gaps,suburb:place("29999","Gapton")});
for (const id of ["population","homes","market","lifestyle","environment","planning","properties","compare"]) {
  assert(empty.includes('id="'+id+'"') && empty.includes('href="#'+id+'"'),id+" is on the page and in its links");
}
for (const text of ["Not available","No eligible official house price series","No zone composition is available","No property register is installed",
  "Suburb profile only","Tenure is unavailable","No national ranking is available","No shared locality edges recorded","Insufficient data to rank similar",
  "No flood planning layer available","Urban heat and canopy evidence is unavailable"]) assert(empty.includes(text),"Says so: "+text);
assert(!empty.includes("0 residents"),"A missing count is not zero");

const full=render({...gaps,suburb:place("29998","Filltown",{population:5000,medianAge:41,medianIncome:1500,medianRent:300,price:600000,period:"2025-12-31",
  frequency:"A",growth:1.5,amenityScore:50,elevationM:120,floodPercent:4,bushfirePercent:6,planningCoverage:98,zone:"res_low",addresses:12}),
  neighbours:[place("29997","Nextby",{population:900})],similar:[place("29996","Likely")],
  market:[["2024-12-31",591000],["2025-12-31",600000]].map(([period,value])=>({period,value,growth:null,frequency:"A",preliminary:false,source:"x",fetchedAt:"2026-01-01"})),
  census:{median_weekly_per_income:800,pct_bachelor_or_higher:20,labour_force_participation_rate:65,unemployment_rate:3,seifa_irsad_decile_aus:6,dwelling_count:2000,
    pct_separate_house:90,pct_flat_apartment:5,pct_owned_outright:35,pct_owned_mortgage:41,pct_rented:20,pct_lone_person_household:18,pct_couple_with_children:33,
    median_monthly_mortgage:1700},
  amenities:{schoolsTotal:3,schoolsGov:2,schoolsCatholic:1,schoolsIndependent:0,supermarketsTotal:1,parksCount:8,librariesCount:1,gpCount:2,pharmacyCount:1,
    nearestTrainKm:2,nearestSecondaryKm:3,nearestSupermarketKm:1,nearestHospitalKm:9,distToCoastKm:80},
  connectivity:{score:70,tech:"FTTP"},elevation:{elevationMinM:90,elevationMaxM:190},heat:{treePercent:21,vegetationPercent:50,excessC:5},
  hazards:{floodSource:"Flood source",bushfireSource:"Bushfire source",permanentWaterSharePct:.5},
  planning:{zoneSharesPct:{res_low:70,open_space:12,infrastructure:8,industrial:4,rural:2},heritageItemCount:7,heritageSharePct:1,nswHeightMedianM:9,nswMinLotMedianM2:450,nswFsrMedian:.5},
  council:{displayName:"Fill Council",share:.8,lga:"x",website:"https://council.example"},listings:{snapshot_date:"2026-01-01",observed_listings:5}});
for (const text of ["$600,000 is the median house price","+1.5% in one year","2 observations","is the median age","Work and study","Bachelor’s degree or higher",
  "Labour force participation","Unemployment","Advantage and disadvantage","2,000 dwellings","Paying off a mortgage is the most common","other or not stated",
  "Separate houses","Flats and apartments","One-person households","Couples with children","Median monthly mortgage","Observed listings",
  "2 government, 1 Catholic","GP clinics","Pharmacies","Libraries","Parks","Supermarkets","Train station","Secondary school","Hospital","Coast","NBN technology","FTTP",
  "Connectivity score","Amenity density","lowest","highest","Tree cover","Vegetation cover","Surface heat excess","Flood planning","Bushfire prone","Permanent water",
  "All 5 zones","Heritage area","Mapped heritage items","Council area share","Median height control","Median minimum lot","Median floor space ratio","Fill Council",
  "Browse 12 addresses","Save suburb","Local brief","Discuss suburb","Compare suburbs","Nextby","Likely","ABS locality 29998"]) assert(full.includes(text),"Keeps "+text);
assert(full.includes('aria-label="Compare Nextby"'),"Each neighbour can join the comparison");
assert(/41%<\/strong> with a mortgage/.test(full) && /4%<\/strong> other or not stated/.test(full),"Shares add up to the whole");
console.log("Verified the suburb page: every section, every measure, and gaps that read as gaps.");
