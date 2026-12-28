// Offline delivery checks. No user's register, saved reports or CRM required.
import assert from "node:assert/strict";
import { mkdirSync,mkdtempSync,rmSync,writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { buildSync } from "esbuild";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";

const modules=["sites/screening","design/economics","suburbs/links","suburbs/format","suburbs/types","suburbs/search","suburbs/database","suburbs/valuation","suburbs/addresses","../components/suburbs/ReportEvidence"];
// Compile the report's CSS modules too, keeping both outputs in memory.
const code=buildSync({stdin:{contents:modules.map(n=>'export * from "./src/lib/'+n+'"').join("\n"),resolveDir:process.cwd()},
  bundle:true,platform:"node",format:"cjs",packages:"external",jsx:"automatic",write:false,
  loader:{".css":"local-css"},outfile:"suburb-check.cjs"}).outputFiles.find(f=>f.path.endsWith(".cjs")).text;
const out={exports:{}};
// Next's compiler replaces its font loaders, so outside a build they are not functions.
const load=createRequire(import.meta.url),font=()=>({variable:"font"});
new Function("module","exports","require",code)(out,out.exports,id=>
  id==="next/font/google" ? {Funnel_Display:font,Funnel_Sans:font} : load(id));
const {screenSites,meetsScreening,readBudget,economics,returnToSearch,returnToSuburb,select,Selection,snapshot,valuation}=out.exports;

// An address list keeps its streets in full, so every ending people shorten finds them.
for (const [typed,stored] of [["27 Example Pde","27 example parade"],["example ln","example lane"],["Example Ct","example court"],["example cres","example crescent"],["example st","example street"],["unit 3 example av","3 example avenue"],["example way","example way"],["st example","st example"],["27","27"]])
  assert.equal(out.exports.normalStreet(typed),stored,typed);

// An illustrative extrusion must not turn placeholder heights and pitch
// into evidence. The same outline can support a measured plan area.
function renderRoof(profile) {
  const data={profile,measurements:{planM2:223,surfaceM2:280,peakM:6.1,pitchDegrees:26},eaveHeightM:2.9};
  const property={metrics:{},roof:{source:"Fixture",facts:[],heightM:null}};
  return renderToStaticMarkup(createElement(out.exports.RoofEvidence,{property,model:{data}}));
}
const outline=renderRoof("illustrative"),measured=renderRoof("estimated");
const comparison=renderToStaticMarkup(createElement(out.exports.Benchmarks,{
  property:{metrics:{lot:200,built:0}},
  profile:{suburb:{name:"Example"},benchmarks:{area:{count:18,median:400}}},
  nearby:{metrics:{area:{count:1,median:100},built:{count:1,median:0}}},
}));
assert.match(comparison,/width:50%/);
assert.match(comparison,/width:25%/);
assert.match(comparison,/width:100%/);
assert.match(comparison,/width:0%/);
assert.match(comparison,/1 site</);
assert.match(comparison,/18 sites</);
assert.ok(comparison.includes("—"));
assert.doesNotMatch(comparison,/NaN|Infinity/);
assert.match(outline,/<dt>Roof plan area<\/dt><dd>223 m²<\/dd>/);
for (const [label,value] of [["Sloping roof area","280 m²"],["Roof peak height","6.1 m"],["Eave height","2.9 m"],["Mean pitch","26°"]]) {
  assert.ok(outline.includes("<dt>"+label+"</dt><dd>—</dd>"),label);
  assert.ok(measured.includes("<dt>"+label+"</dt><dd>"+value+"</dd>"),label);
}

const lot=(id,x,y,roads=[],footprintM2=null)=>({id,
  lot:{type:"Polygon",coordinates:[[[x,y],[x+10,y],[x+10,y+20],[x,y+20],[x,y]]]},
  record:{lotM2:200,footprintM2,frontages:roads.map((road,i)=>({road,lengthM:i+10})),
    gradePercent:null,overlappingIds:[],addresses:[{name:"Site "+id}]}});
const a=lot(1,0,0,["A","A"],0),b=lot(2,10,0,["A","B"],50),diagonal=lot(3,-10,-20);
const overlapping=lot(4,0,0);
overlapping.record.overlappingIds=[1,2];
const gap=lot(5,20.0001,0);
screenSites([a,b,diagonal,overlapping,gap],{metresLon:1,metresLat:1});
assert.deepEqual(a.record.screening.adjoining,[{id:2,label:"Site 2",sharedM:20,combinedM2:400}]);
assert.equal(b.record.screening.adjoining[0].id,1);
for (const site of [overlapping,gap,diagonal]) assert.deepEqual(site.record.screening.adjoining,[]);
assert.equal(a.record.screening.cornerCandidate,false);
assert.equal(b.record.screening.cornerCandidate,true);
assert.equal(diagonal.record.screening.cornerCandidate,null);
assert.equal(b.record.screening.depthM,200/11);
assert.ok(meetsScreening(b.record,{minLotM2:200,maxLotM2:200,minFrontageM:11,minDepthM:18,
  maxCoveragePercent:25,minRemainingM2:150,minCombinedM2:400,corner:"candidate"}));
assert.ok(meetsScreening(a.record,{maxCoveragePercent:0,minRemainingM2:200,corner:"single"}));
for (const filter of [{maxGrade:0},{maxCoveragePercent:100},{minRemainingM2:0},{minDepthM:0},
  {minFrontageM:0},{minCombinedM2:0},{corner:"single"}]) {
  assert.equal(meetsScreening(diagonal.record,filter),false,"unknown must not pass "+JSON.stringify(filter));
}
const budget={levels:2,units:2,build:2000,land:750000,other:20000,contingency:10,sale:900000};
assert.deepEqual(economics(150,budget),{floorM2:300,construction:600000,allowance:60000,cost:1430000,
  revenue:1800000,balance:370000,perUnit:715000,margin:100*370000/1800000});
for (const invalid of [{units:2.5},{build:-1},{levels:0},{contingency:NaN},{land:"0"},{sale:null}]) {
  assert.equal(readBudget({...budget,...invalid}),undefined);
  assert.equal(economics(150,{...budget,...invalid}),undefined);
}
assert.equal(economics(150,{...budget,sale:0}).margin,undefined);
assert.equal(economics(150,{units:1,levels:2}),undefined);
assert.equal(economics(undefined,budget),undefined);
assert.equal(readBudget({...budget,secret:"no"}),undefined);
assert.equal(returnToSearch("next=https://example.com&state=VIC&notes=private"),"/suburbs?state=VIC");
assert.equal(returnToSuburb({state:"VIC",slug:"example"},"registered","selected=alias&budget=123&q=a"),
  "/suburbs/vic/example?q=a&selected=registered#properties");
for (const opts of [{measure:"__proto__"},{measure:"name desc"},{min:NaN},{min:1,max:0},{coverage:"all"},
  {bbox:"144,10,145,-37"},{postcode:"31380"},{state:"AU"}]) assert.throws(()=>select(opts));
assert.deepEqual(select({q:"vic"}).filter.params,["VIC"]);
assert.deepEqual(select({q:"New South Wales"}).filter.params,["NSW"]);
assert.deepEqual(select({q:"21755 VIC"}).filter.params,["21755","VIC"]);
assert.deepEqual(select({q:"3138 Mooroolbark"}).filter.params,["3138"," mooroolbark"]);
assert.deepEqual(select({q:"0800 Darwin"}).filter.params,["0800"," darwin"]);
const filter=new Selection();
filter.bounds("145,-38,146,-37","pin_index");
assert.equal(filter.params.length,8);
assert.throws(()=>filter.bounds("145,,146,-37","geo_index"));
const folder=mkdtempSync(join(tmpdir(),"addr-absent-"));
try {
  process.env.ADDR_SUBURBS_DIR=folder;
  assert.throws(()=>snapshot(),e=>e.status===503 && !e.message.includes(folder));
  writeFileSync(join(folder,"current.json"),JSON.stringify({active:"../../other"}));
  assert.throws(()=>snapshot(),e=>e.status===503);

  // Exercise the reader independently of the importer's gate. Use only
  // fictional training labels and one aggregate validation report per release.
  mkdirSync(join(folder,"releases"));
  let sequence=0;
  function sample(days=0,checks={}) {
    const active=(++sequence).toString(16).padStart(64,"0");
    const db=new DatabaseSync(join(folder,"releases",active+".sqlite"));
    const asOf=new Date(Date.now()-days*86400000).toISOString().slice(0,10);
    try {
      db.exec("PRAGMA user_version=1; CREATE TABLE manifest(document); CREATE TABLE address(uuid,peer,sal,parcel);"+
        "CREATE TABLE locality(sal,summary); CREATE TABLE comparable(id,split,sal,summary);"+
        "CREATE TABLE appraisal(uuid,sal,kind,evidence); CREATE TABLE validation(sal,kind,report);"+
        "INSERT INTO address VALUES('sample','alias','20001','lot'),('unmatched',NULL,'20001',NULL);");
      db.prepare("INSERT INTO manifest VALUES(?)").run(JSON.stringify({schema:1,geographicLocalities:1,
        transactions:5,sources:[{id:"transactions",vintage:asOf,count:5}]}));
      db.prepare("INSERT INTO locality VALUES('20001',?)").run(JSON.stringify({salCode:"20001",price:9999999}));
      const matches=Array.from({length:5},(_,i)=>({id:"match-"+i,distanceM:i+50}));
      const insert=db.prepare("INSERT INTO comparable VALUES(?,'train','20001',?)");
      for (const {id} of matches) insert.run(id,JSON.stringify({id,label:"sample "+id,price:100000,adjustmentPercent:0}));
      db.prepare("INSERT INTO appraisal VALUES('sample','20001','house',?)").run(JSON.stringify({
        asOf,dwellingType:"house",landM2:500,buildingM2:150,reasons:[],matches,low:85000,high:115000}));
      db.prepare("INSERT INTO validation VALUES('20001','house',?)").run(JSON.stringify({
        asOf,passed:true,heldOut:25,tested:20,coverage:80,intervalCoverage:80,medianError:10,...checks}));
    } finally {db.close();}
    writeFileSync(join(folder,"current.json"),JSON.stringify({active}));
    return valuation("alias",active);
  }
  const available=sample(90);
  assert.equal(available.available,true);
  assert.equal(available.evidence.uuid,"alias");
  assert.equal(available.evidence.results.length,5);
  assert.equal(available.evidence.results[0].adjustmentPercent,0);
  assert.deepEqual([available.lowAud,available.highAud],[85000,115000]);
  assert.equal(valuation("unmatched").available,false);
  assert.throws(()=>valuation("absent"),e=>e.status===404);
  for (const result of [sample(91),sample(-1),sample(0,{medianError:10.01}),sample(0,{tested:19}),
    sample(0,{passed:false}),sample(0,{intervalCoverage:79}),sample(0,{coverage:79}),sample(0,{asOf:"2023-01-01"})]) {
    assert.equal(result.available,false);
    assert.equal(result.lowAud,null);
    assert.equal(result.highAud,null);
    assert.ok(result.evidence.reasons.length>0);
  }
} finally {rmSync(folder,{recursive:true,force:true});}
console.log("Verified roof measurements, site aggregation, missing data, economics, safe returns, filters, offline failure and valuation gates.");
