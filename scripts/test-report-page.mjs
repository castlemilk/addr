// Renders the property report with complete and with missing evidence. The home and every
// figure are made up and stay in this file. Checks that each measure keeps its place, that a
// gap reads as a gap, and that a roof without a measured height is never given one.
import assert from "node:assert/strict";
import { page } from "./render-page.mjs";

const show=await page("src/components/suburbs/Report.tsx");
const uuid="00000000-0000-4000-8000-000000000001";
const address={id:1,uuid,name:"1 EXAMPLE STREET, FILLTOWN VIC 3999",suburb:"FILLTOWN",state:"VIC",postcode:"3999",lat:-37,lon:145};
const bare={address,pinCount:1,otherAtPin:[],titles:[],frontages:[],saved:[],sources:[],warnings:[],attribution:"Example register",
  metrics:{},links:{},layers:{}};
const reads={};
const render=property=>show({uuid},url=>url.includes("/api/explore") ? reads.map : url.includes("/valuation") ? reads.value :
  url.startsWith("/model") ? reads.model : url.startsWith("/design") ? reads.design : /suburbs\/\d+\/properties/.test(url) ? reads.nearby :
  url.includes("/suburbs/") ? reads.suburb : url.includes("/properties/") ? property : undefined);

const sections=["overview","history","land","ground","roof","light","rain","trees","services","observations"];
const empty=render(bare);
for (const id of sections) assert(empty.includes('id="'+id+'"'),id+" is on the page");
for (const text of ["Not available","addr has no land or roof measurements for this address yet.","No verified historical image pair","Property map unavailable.",
  "No supported roof sunlight model","No roof model at this address","No measured street edge","No ground model at this address","No site zoning evidence available.",
  "No provider areas verified","Lot-level hazard evidence is incomplete.","No dated property observations are installed.","Building coverage isn’t measured here."])
  assert(empty.includes(text),"Says so: "+text);
assert(!/>0(?:%| m²| m| L)?</.test(empty),"A missing measure is not zero");

// A hipped roof, ten metres by eight, with a four metre ridge.
const [low,high]=[2.5,4.5];
const points=[[0,0,low],[10,0,low],[10,8,low],[0,8,low],[3,4,high],[7,4,high],[0,0,0],[10,0,0],[10,8,0],[0,8,0]];
const faces=[[[0,1],180],[[2],90],[[3,4],0],[[5],270]].map(([triangles,bearing],i)=>({triangles,bearing,planM2:i%2 ? 12 : 28,surfaceM2:i%2 ? 14.4 : 31.3,pitchDegrees:i%2 ? 33.7 : 26.6}));
const hours=[7,5,3,4];
const day=(face,extra=0)=>{
  const areaM2=Array(19).fill(0);
  areaM2[(hours[face]+extra)*2]=faces[face].surfaceM2;
  return {hours:hours[face]+extra,withoutTreesHours:hours[face]+extra,areaM2,withoutTreesM2:areaM2};
};
reads.model={uuid,sharedRoof:false,notes:"",source:"Example",profile:"estimated",origin:{lon:145,lat:-37},points,
  groups:{roof:[0,1,5,0,5,4,1,2,5,2,3,4,2,4,5,3,0,4],walls:[6,7,1,6,1,0,7,8,2,7,2,1,8,9,3,8,3,2,9,6,0,9,0,3]},
  measurements:{planM2:80,surfaceM2:91.4,volumeM3:0,pitchDegrees:28.4,peakM:4.5},eaveHeightM:2.5,
  catchment:{rainMm:30,grossLitres:2400,note:"",facets:faces.map(f=>({...f,grossLitres:f.planM2*30}))},
  sunlight:{unavailable:"",note:"",warnings:[],sampleMinutes:15,facets:faces.map((f,i)=>({...f,samples:9,winter:day(i),summer:day(i,1)}))}};
const suburb={salCode:"29998",name:"Filltown",slug:"filltown",state:"VIC",postcodes:["3999"],price:600000,period:"2025-12-31",frequency:"A",growth:1.5,
  medianRent:300,floodPercent:4,bushfirePercent:6};
reads.value={available:false,note:"Example note",evidence:{suburb,release:{version:"a".repeat(64)},method:"Example method",reasons:["No authorised comparable transactions"],results:[]}};
reads.suburb={suburb,market:[],benchmarks:{area:{median:700,count:9}},release:{version:"a".repeat(64),createdAt:"2026-01-01T00:00:00Z",
  geographicLocalities:1,sourceEntries:1,linkedPairs:0,sources:[]}};
reads.nearby={nearby:{metrics:{area:{median:650,count:4}}}};
reads.design={planning:{available:true,controls:[{code:"GRZ1",name:"General residential",percent:99.94},{code:"DDO8",name:"Design control",percent:100}]},
  utilities:{available:false,records:[]},rain:{rainMm:20,lossMm:5,storageL:0,existing:{runoffL:1500}}};
reads.map={items:[],other:[],warnings:[]};
const complete={...bare,metrics:{lot:600,built:15,buildings:2,frontage:16,relief:1.5,grade:4.2,canopy:21,crowns:5,survey:3,streetTrees:2,width:3.5,solar:6,pool:1,crossings:1},
  links:{model:"/model",design:"/design",rainfall:"/rain"},district:{zoneCodes:["GRZ1"]},planning:{percent:0,note:"Planning note.",codes:[]},
  roof:{source:"Example roof",areaM2:80,heightM:4.5,notes:"Example notes",facts:[{name:"Form",value:"hipped"},{name:"Material",value:"tile"}]},
  elevation:{lowAhd:99,highAhd:100.5,meanAhd:99.8,gradePercent:4.2,downhillBearing:22,note:"Ground note.",credit:"Ground credit",
    profiles:[{ends:[[0,0],[0,30]],length:30,samples:[100.5,100.1,99.6,99],street:"EXAMPLE STREET"},{ends:[[0,0],[20,0]],length:20,samples:[100,100],street:null}]},
  surveyMarks:{note:"Marks note.",credit:"Marks credit",marks:[{ufi:1,name:"Mark A",distanceM:40,heightAhdM:101.2,terrainAhdM:101}]},
  canopy:{crowns:4,centres:3,coverage:.21,fullScans:2,minCrowns:3,maxCrowns:5},
  frontages:[{name:"EXAMPLE STREET",roadId:1,lengthM:16,strip:{widthM:3.5,areaM2:56,visibleGreenM2:30,pathM2:12,crossingM2:9,support:.9}}],
  serviceAreas:{areas:[{role:"Water",name:"Example Water",relation:"inside"}]},stormwater:{pipes:3,pits:2},
  saved:[{name:"Fence height",value:1.8,unit:"m"}]};
const full=render(complete);
assert(full.includes("hours</strong> of daylight in the middle of June") && full.includes("looks at the sun at 9 am"),"Daylight and the faces that see it");
assert(empty.includes("of daylight in the middle of June") && !empty.includes("looks at the sun"),"Daylight needs only the pin");
assert(full.includes("The lines of the roof") && full.includes("Hips"),"A measured roof shows its lines");
for (const id of [...sections,"value","benchmarks"]) assert(full.includes('id="'+id+'"') && (id==="history" || full.includes('href="#'+id+'"')),id+" is on the page and in its links");
for (const text of ["600 m² of land, and a roof of 80 m² in 4 faces.","Save property","Download","Print","Local brief","Discuss property","Turn the roof left",
  "600 m², 15% built on.","Slopes 4.2%, down to the north.","60.1 m² of the sloping roof gets four hours of sun or more on 15 July.","10 mm of rain puts 800 L on it.",
  "No flood planning control is mapped on the lot. That doesn’t rule out flooding.","General residential (GRZ1), Design control (DDO8).","Land area","Building coverage","Frontage","Mapped buildings","Possible pool","Test a footprint","outside the mapped buildings",
  "Slope","Ground relief","Mean elevation","Lowest ground","Down 1.5 m from one end to the other","Survey marks nearby","Not recorded","Inspect slope",
  "Area with at least 4 h of sun","Additional area without tree shade","Modelled roof facets","Modelled on 15 July","Face by face","mostly unchecked",
  "Roof seen from above","Lands on the roof","Replay a recorded storm","Over the whole site, 20 mm of rain produces 1,500 L","The nature strip on Example Street is 3.5 m wide.",
  "Tree canopy","Detected crowns","Surveyed trees","Street tree points","Counts range from 3 to 5 across 2 complete photos","Nature strip width","Visible green","Possible crossings",
  "GRZ1 · General residential","99.94%","Lot in flood planning controls","Locality mapped as bushfire prone","Example Water","3 nearby pipe records",
  "Valuation unavailable","No authorised comparable transactions","Example method","Filltown house medians","Within 500 m","Fence height","Saved comparisons","Sources and coverage"])
  assert(full.includes(text),"Keeps "+text);
// One top for the address: back to its suburb, its name once, and its other pages a press away. Then the answers.
const top=full.slice(full.indexOf('<header class="address-top'),full.indexOf('aria-label="The short answers"'));
assert(/<a [^>]*href="\/suburbs\/vic\/filltown\?selected=[^"]*#properties"[^>]*>(?:(?!<\/a>)[^])*Filltown<\/a>/.test(top) && full.match(/<h1/g).length===1);
const tabs=[...top.slice(top.indexOf('aria-label="This address"')).matchAll(/<a [^>]*?href="([^"]+)"[^>]*>([A-Z][a-z]+)<\/a>/g)].map(([,href,name])=>name+" "+href.replaceAll("&amp;","&").replaceAll(uuid,"ID"));
assert.deepEqual(tabs,["Report /reports/ID","Map /map?address=1&addressUuid=ID","Street /reports/ID/street","Photos /explore?address=1&addressUuid=ID&view=history","Tools /explore?address=1&addressUuid=ID"]);
assert(top.length<9000 && !top.includes("Download") && full.indexOf("Download")>full.indexOf('aria-label="The short answers"'),"Nothing stands between the tabs and the answers");
// The answers people come for most are the first ones, and a control on the lot says how much of it.
const asked=[...full.slice(full.indexOf('aria-label="The short answers"')).matchAll(/<strong>([^<]+)<\/strong><span>/g)].slice(0,4).map(m=>m[1]);
assert.deepEqual(asked,["Land","Value","Flood","Planning"]);
assert(render({...complete,planning:{percent:12.5,note:"Planning note.",codes:["LSIO"]}}).includes("12.5% of the lot is in a flood planning control."),"Says how much is covered");
// The downloaded report is built from these lists.
for (const [name,reading] of [["Roof peak height","4.5 m"],["Eave height","2.5 m"],["Mean pitch","28.4°"],["Roof form","hipped"],["Roof material","tile"]])
  assert(full.includes("<dt>"+name+"</dt><dd>"+reading+"</dd>"),"Keeps the measurement "+name);
assert.equal(full.match(/<svg[^>]*aria-label="(?:The roof of|Roof from above)/g)?.length,3,"The home’s own roof is drawn three times");

// The same outline with a made-up height. It may be drawn, but says so, and has no height, faces or sun.
reads.model={...reads.model,profile:"illustrative"};
const outline=render({...complete,roof:undefined});
assert(outline.includes("Its height and pitch are placeholders, not measurements."));
assert(!outline.includes("4 faces.") && !outline.includes("Face by face") && !outline.includes("28.4°") && !/<dt>Roof peak height<\/dt><dd>4/.test(outline),"No synthetic measurement is reported");
assert(outline.includes("800 L from 10 mm of rain"),"Its plan area still catches rain");
assert(render({...complete,pinCount:12}).includes("One of 12 registered addresses on one site of 600 m²."),"A shared site says so");
console.log("Verified the property report: every section, every measure, gaps that read as gaps and no height for an unmeasured roof.");
