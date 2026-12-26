// Builds a small invented register, then checks the council view over it: who belongs to a council, how shared suburbs are
// split, what each filter keeps, and that a suburb without a reading never gets one.
import assert from "node:assert/strict";
import { mkdirSync,mkdtempSync,rmSync,writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { build } from "esbuild";
import { page } from "./render-page.mjs";

const folder=mkdtempSync(path.join(tmpdir(),"addr-council-")),version="c".repeat(64);
process.env.ADDR_SUBURBS_DIR=folder;
try {
  mkdirSync(path.join(folder,"releases"));
  writeFileSync(path.join(folder,"current.json"),JSON.stringify({active:version}));
  const db=new DatabaseSync(path.join(folder,"releases",version+".sqlite"));
  db.exec(`PRAGMA user_version=1;CREATE TABLE manifest(document TEXT);CREATE TABLE locality(sal TEXT PRIMARY KEY,state TEXT,name TEXT,summary TEXT);
    CREATE TABLE profile(sal TEXT PRIMARY KEY,evidence TEXT);CREATE TABLE boundary(sal TEXT PRIMARY KEY,preview TEXT);CREATE TABLE council(code TEXT PRIMARY KEY,info TEXT);`);
  db.prepare("INSERT INTO manifest VALUES(?)").run(JSON.stringify({schema:1,createdAt:"2026-01-02T00:00:00Z",geographicLocalities:5,sourceEntries:0,linkedPairs:0,addresses:0,marketRows:0,coverage:{},states:{VIC:5},sources:[{id:"census"}]}));
  const areas={27001:["Northvale",40,"council"],27002:["O’Dell’s Reach",20,"council"],27003:["Emptyshire",5,"council"],29499:["No usual address",null,"pseudo"]};
  for (const [code,[displayName,areaSqkm,kind]] of Object.entries(areas)) db.prepare("INSERT INTO council VALUES(?,?)").run(code,JSON.stringify({displayName,areaSqkm,kind,stateCode:"VIC",state:"Victoria",name:displayName}));
  const add=(sal,name,x,{people=1000,homes=400,area=10,council,zones,fire=null,rented=null,shop=1,census={}})=>{
    const lon=145+x/10,ring=[[lon,-38],[lon+.1,-38],[lon+.1,-37.9],[lon,-37.9],[lon,-38]],best=zones && Object.entries(zones).sort((a,b)=>b[1]-a[1])[0][0];
    db.prepare("INSERT INTO locality VALUES(?,?,?,?)").run(sal,"VIC",name.toLowerCase(),JSON.stringify({salCode:sal,state:"VIC",slug:name.toLowerCase(),name,areaKm2:area,population:people,medianAge:40,medianIncome:null,medianRent:300,
      price:null,growth:null,elevationM:50,bushfirePercent:fire,floodPercent:null}));
    db.prepare("INSERT INTO boundary VALUES(?,?)").run(sal,JSON.stringify({type:"Polygon",coordinates:[ring]}));
    const [first,...rest]=council;
    db.prepare("INSERT INTO profile VALUES(?,?)").run(sal,JSON.stringify({neighbours:[String(Number(sal)-1),String(Number(sal)+1)].filter(n=>n>="20001" && n<="20005"),
      census:{dwelling_count:homes,pct_rented:rented,...census},amenities:{nearestSupermarketKm:shop,supermarketsTotal:0},elevation:{landShareBelow5m:0},
      planning:zones ? {zoneSharesPct:zones,dominantZoneFamily:best,heritageSharePct:0} : null,
      council:{lga:first[0],share:first[1],displayName:areas[first[0]][0],kind:"council",stateCode:"VIC",website:first[0]==="27002" ? "javascript:alert(1)" : "https://north.example/",...(rest.length ? {overlaps:council.map(([lga,share])=>({lga,share}))} : {})}}));
  };
  add("20001","Alder",0,{council:[["27001",1]],zones:{rural:80,conservation:20},fire:90,rented:10,shop:6});
  add("20002","Birch",1,{council:[["27001",1]],zones:{res_low:70,centre_mixed:20,industrial:5},fire:10,rented:50,people:5000,homes:2000});
  add("20003","Cedar",2,{council:[["27001",.6],["27002",.4]],zones:{res_low:60,rural:40},fire:85,rented:20,people:2000,homes:800,area:20});
  add("20004","Dogwood",3,{council:[["27002",.97],["27001",.03]],people:null,homes:null});
  add("20005","Elm",4,{council:[["27002",1]],zones:{conservation:100},fire:100,people:0,homes:0,area:2});
  db.close();

  const {outputFiles}=await build({stdin:{resolveDir:process.cwd(),loader:"ts",contents:`export * from "./src/lib/council/read";export * from "./src/lib/council/model";export * from "./src/lib/council/lenses";export * from "./src/lib/council/links";`},
    bundle:true,write:false,format:"cjs",platform:"node",packages:"external"});
  const loaded={exports:{}};
  new Function("module","exports","require",outputFiles[0].text)(loaded,loaded.exports,createRequire(path.resolve("package.json")));
  const lib=loaded.exports,m=id=>lib.measures.get(id);

  // Who is in, and where each council lives.
  const list=lib.councils();
  assert.deepEqual(list.map(c=>[c.name,c.slug,c.suburbs,c.sharedWith]),[["Northvale","northvale",3,["20003"]],["O’Dell’s Reach","odells-reach",3,["20003"]]],"A council with no suburb, and places that aren't councils, stay out");
  assert.throws(()=>lib.council("vic","emptyshire"),error=>error.status===404);
  assert.throws(()=>lib.council("nsw","northvale"),error=>error.status===404);
  const north=lib.council("vic","northvale"),reach=lib.council("VIC","odells-reach");
  assert.deepEqual(north.places.map(p=>[p.name,p.share]),[["Alder",1],["Birch",1],["Cedar",.6]],"A suburb with 3% of its people here is left out");
  assert.equal(north.council.website,"https://north.example/");
  assert.equal(reach.council.website,undefined,"Only a web address becomes a link");
  assert.deepEqual(north.beside.map(c=>c.name),["O’Dell’s Reach"]);

  // Shared suburbs are split by where people live. Alder 1000, Birch 5000, Cedar 1200 of 2000.
  assert.deepEqual(lib.total(north.places),{places:3,people:7200,homes:2880,areaKm2:32});
  assert.equal(north.landFits,false,"32 km² of suburbs doesn't stand for a council of 40");
  assert.equal(lib.total(reach.places).people,800,"An unknown population adds nothing");

  // Groups and gaps.
  const group=(place,id)=>lib.groupOf(m(id),north.places.concat(reach.places).find(p=>p.name===place));
  assert.equal(group("Alder","zone"),"rural");
  assert.equal(group("Dogwood","zone"),lib.MISSING);
  assert.equal(group("Dogwood","land_homes"),lib.MISSING,"An unmapped suburb isn't 0% homes");
  assert.equal(group("Elm","land_homes"),"0","A mapped suburb without homes is");
  assert.deepEqual([group("Birch","rented"),group("Birch","bushfire"),group("Alder","bushfire"),group("Alder","income")],["4","1","4",lib.MISSING]);
  assert.equal(north.places[1].figures.land_work,25);
  for (const measure of lib.measures.values()) {
    const groups=lib.groups(measure);
    assert.equal(new Set(groups.map(g=>g.label)).size,groups.length,measure.id+" has a name for each group");
    assert(!groups.some(g=>/undefined|NaN|Infinity/.test(g.label)),measure.id+" names every group");
    if (measure.id!==lib.ZONE) assert(measure.edges.every((edge,i)=>!i || edge>measure.edges[i-1]),measure.id+" rises");
  }

  // Filters, and the address they live in.
  const keep=text=>lib.keep(north.places,lib.readFilters(text.split(","))).map(p=>p.name);
  assert.deepEqual(keep("bushfire.4"),["Alder","Cedar"]);
  assert.deepEqual(keep("bushfire.4,rented:15~"),["Cedar"]);
  assert.deepEqual(keep("rented:~20"),["Alder","Cedar"]);
  assert.deepEqual(keep("income:0~"),[],"A range never keeps a suburb with no reading");
  assert.deepEqual(keep("income."+lib.MISSING),["Alder","Birch","Cedar"]);
  assert.deepEqual(keep("nothing.1,zone:1~2,rented:x~y,rented.,bushfire:1~2~3,"),["Alder","Birch","Cedar"],"Nonsense in the address is ignored");
  const round=text=>lib.readFilters(text.split(",")).map(lib.writeFilter).join(",");
  for (const text of ["zone.rural-res_low","rented:15~40","rented:~0","growth:-5~"]) assert.equal(round(text),text);
  let filters=lib.toggle([],"zone","rural");
  filters=lib.toggle(filters,"zone","res_low");
  assert.deepEqual(filters,[{id:"zone",keys:["rural","res_low"]}]);
  assert.deepEqual(lib.toggle(lib.toggle(filters,"zone","rural"),"zone","res_low"),[],"Taking the last group out takes the filter off");
  assert.deepEqual(lib.keep(north.places,filters,"zone").length,3,"A measure's own groups are counted without its filter");

  assert.deepEqual([lib.opening(north.places).id,lib.opening(north.places,["income","rented"]).id,lib.opening(north.places,["rented"],"rented").id],["zone","rented","zone"],"A page opens on a lens with something to show");
  const bare=north.places.map(p=>({...p,zone:null,figures:{...p.figures,...Object.fromEntries([...lib.measures.keys()].filter(id=>id.startsWith("land_")).map(id=>[id,null]))}}));
  assert(!lib.opening(bare).id.startsWith("land_") && lib.opening(bare).id!=="zone","Without zoning, the page doesn't open on the land");

  // Sums the pages lean on.
  assert.equal(lib.typical(north.places,m("rented")),50,"Most people live in Birch");
  assert.equal(lib.typical(north.places,m("land_rural")),(80*10+0*10+40*12)/32,"Land is averaged by area");
  assert.equal(lib.typical(reach.places,m("income")),null);
  const half=lib.half(north.places,p=>p.homes*p.share);
  assert.deepEqual([half.top.map(p=>p.name),half.all,half.of],[["Birch"],2880,3]);
  const found=lib.findings(north.places),fire=found.find(f=>f.id==="bushfire");
  assert.equal(fire.figure+" "+fire.text,"2,200 people live in 2 suburbs where 80% or more of the land is bushfire-prone.");
  assert(!found.some(f=>f.id==="flood"),"No flood reading, so no flood finding");
  assert.deepEqual([lib.about(94),lib.about(1949),lib.about(155927)],[94,1900,156000]);
  assert.deepEqual(lib.readCouncils("vic/northvale,VIC/northvale,../../etc,vic/a b,nsw/x"),["vic/northvale","nsw/x"]);

  // The drawing.
  assert.equal(Object.keys(north.outline.shapes).length,3);
  assert(north.outline.around.some(a=>a.name==="dogwood"),"The suburb next door is drawn for company");
  const {x,y,box}=north.outline.shapes["20002"];
  assert(x>box[0] && x<box[2] && y>box[1] && y<box[3],"A label sits inside its suburb");

  // A spreadsheet that can't run anything.
  const odd={...north.places[0],name:'=HYPERLINK("x")'},sheet=lib.sheet(north.council,[odd],["Credit"]);
  assert(sheet.includes(`"'=HYPERLINK(""x"")"`) && sheet.trimEnd().endsWith('"Credit"'));
  assert(!/undefined|NaN/.test(sheet));

  // The pages.
  const view=await page("src/components/council/Lenses.tsx"),render=(query,detail=north)=>{globalThis.pageQuery=query;return view({detail},()=>undefined);};
  const full=render("");
  for (const text of ["<h1>Northvale</h1>","3 suburbs and towns","What is the land zoned for?","7,200","2,900","Two lenses at once","What stands out in Northvale","3 suburbs in view","Beside the councils next door","What each lens can see here",
    'href="/suburbs/vic/alder"','href="/council/vic/odells-reach?by=zone"',"60% here","with=vic/northvale"]) assert(full.includes(text),"Shows "+text);
  assert(!full.includes("</strong> km²"),"No total for land that doesn't add up");
  const narrow=render("by=rented&where=bushfire.4,zone.res_low&pick=20003");
  for (const text of ["1 of 3","And only where","Bushfire-prone land","60% live in Northvale, the rest in O’Dell’s Reach",'aria-label="Remove the bushfire-prone land filter"']) assert(narrow.includes(text),"Shows "+text);
  assert(render("where=income:0~").includes("No suburb matches all of these"));
  assert(render("by=price").includes("No suburb here has a reading.</strong> Official medians are held for"),"An empty lens says why");
  assert(render("own=1",reach).includes("2 suburbs and towns"),"Leaves out what is mostly next door");
  assert(render("by=nonsense&and=nonsense&pick=nobody").includes("What is the land zoned for?"));
  assert(render("",reach).includes("No reading"));

  const listPage=await page("src/components/council/Councils.tsx");
  globalThis.pageQuery="";
  const every=listPage({list,reach:lib.reach()},()=>undefined);
  for (const text of ["O’Dell’s Reach","3 suburbs","2 council areas","How far each lens reaches","none"]) assert(every.includes(text),"Lists "+text);
  globalThis.pageQuery="q=odell";
  assert(!listPage({list,reach:[]},()=>undefined).includes(">Northvale<"),"Search narrows the list, with or without the apostrophe");

  const compare=await page("src/components/council/Comparison.tsx"),choices=list.map(c=>({key:"vic/"+c.slug,name:c.name,state:c.state}));
  globalThis.pageQuery="by=bushfire";
  const both=compare({councils:lib.glance(["vic/northvale","vic/odells-reach","vic/gone"]),choices},()=>undefined);
  for (const text of ["Side by side","Northvale and O’Dell’s Reach","Every figure","Bushfire-prone land",'aria-label="Remove Northvale"']) assert(both.includes(text),"Compares "+text);
  assert(compare({councils:[],choices},()=>undefined).includes("Compare councils"));
} finally { rmSync(folder,{recursive:true,force:true}); }
console.log("Verified the council view: membership, shared suburbs, groups, filters, sums, the spreadsheet and all three pages.");
