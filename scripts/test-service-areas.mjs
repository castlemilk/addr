// Synthetic by default. The optional district pass is read-only and feeds verify_service_areas.py.
import { createHash } from "node:crypto";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import assert from "node:assert/strict";
import { DatabaseSync } from "node:sqlite";
import { load } from "./property-layer-fixtures.mjs";

const {serviceAreasAt,serviceAreaLookup,relationAt}=load("src/lib/service-areas.ts");
const {areaRole,rolesAt,areaShapes,areaColour}=load("src/lib/service-area-view.ts");

const square=(x,y,r)=>[[x-r,y-r],[x+r,y-r],[x+r,y+r],[x-r,y+r],[x-r,y-r]];
const polygon=[square(1,1,1),square(1,1,.5)];
const shapes=[polygon,[square(4,4,1)]];
for (const [lon,lat,want] of [[0,0,"boundary"],[.5,1,"boundary"],[1,1,"nearby"],[.25,.75,"inside"],[4,4,"inside"],[2.5,1,"nearby"]]) {
  assert.equal(relationAt(shapes,{lon,lat}),want);
}
const dir=mkdtempSync(path.join(tmpdir(),"addr-areas-"));
try {
  const fixture={
    schema:1,grid:[100,100,101,101],
    sources:["electricity_distributor","water_corp"].map(layer=>({layer,url:"https://example.test",
      download:"https://opendata.maps.vic.gov.au/geoserver/wfs?"+layer,
      retrieved:"2026-12-14T00:00:00Z",sha256:"a".repeat(64)})),
    records:[{id:1,layer:"electricity_distributor",name:"A",role:"Electricity distributor"},
      {id:1,layer:"water_corp",name:"B",role:"Urban Water Corporation"}],
    cells:[{bounds:[0,0,2,2],areas:[[0,[polygon]],[1,[[square(1,1,1)]]]]}],
  };
  const pin={lon:1.005,lat:1.005};
  const read=()=>serviceAreasAt(pin,dir);
  assert.equal(await read(),undefined);
  const save=()=>{
    const text=JSON.stringify(fixture);
    writeFileSync(path.join(dir,"areas.json"),text);
    writeFileSync(path.join(dir,"areas.sha256"),createHash("sha256").update(text).digest("hex"));
  };
  save();
  const {summary,rows}=await read();
  assert.deepEqual(summary.areas.map(r=>r.relation),["nearby","inside"]);
  for(const value of ["constructor","toString","__proto__","gas",null,""])assert.equal(areaRole(value),undefined);
  assert.equal(areaRole("urban"),"urban");
  assert.equal(rolesAt(summary,"electricity").status,"No match at pin");
  assert.equal(rolesAt(summary,"urban").atPin[0].name,"B");
  const one={...rows[0].area,relation:"inside"};
  const two={...one,id:7,name:"C"};
  assert.notEqual(areaColour(one),areaColour(two));
  assert.equal(rolesAt({areas:[one,two]},"electricity").status,"Overlapping areas");
  assert.equal(rolesAt({areas:[{...one,relation:"boundary"}]},"electricity").status,"On a mapped boundary");
  const layer={serviceAreas:summary,features:rows.map(r=>({geometry:r.geometry,properties:{serviceArea:r.area}}))};
  // The outside is clipped. Only the real edge around the hole should be stroked.
  const [filled,lines]=areaShapes(layer,"electricity").features;
  assert.deepEqual(filled.geometry.coordinates,[polygon]);
  assert.equal(lines.geometry.type,"MultiLineString");
  assert.deepEqual(lines.geometry.coordinates,[polygon[1]]);
  assert.equal(areaShapes(layer,"urban").features.length,1);
  assert.equal(areaShapes(layer,"rural").features.length,0);
  // Don't join disconnected boundaries along an artificial clip edge.
  layer.features[0].geometry.coordinates=[[[[0,0],[2,.5],[2,1],[0,1],[0,0]]]];
  assert.deepEqual(areaShapes(layer,"electricity").features[1].geometry.coordinates,
    [[[0,0],[2,.5]],[[2,1],[0,1]]]);
  for(const lon of [0,1.01001,NaN,Infinity])assert.equal(await serviceAreasAt({lon,lat:1.005},dir),undefined);
  writeFileSync(path.join(dir,"areas.json"),"{}");
  assert.equal(await read(),undefined,"A file change must invalidate its cached result");
  fixture.cells[0].areas.push(fixture.cells[0].areas[0]);
  save();assert.equal(await read(),undefined);
  fixture.cells[0].areas=[];
  save();assert.deepEqual((await read()).summary.areas,[],"A checked empty window differs from a missing layer");
  fixture.sources.pop();
  save();assert.equal(await read(),undefined);
} finally {
  rmSync(dir,{recursive:true,force:true});
}

if(process.argv.includes("--pins")){
  const lookup=await serviceAreaLookup();
  assert(lookup,"Run task map:service-areas first");
  const results={};
  for(const [file,sql] of [
    ["data/australia_geo.db","SELECT uuid,lon,lat,state FROM addresses"],
    ["data/property-register/mooroolbark/current.sqlite",
      "SELECT 'vicmap-addr-'||pfi AS uuid,r.lon,r.lat,'VIC' AS state FROM record r JOIN official ON pfi=address_id WHERE active AND numbered AND inside_boundary"],
  ]) {
    const db=new DatabaseSync(file,{readOnly:true});
    try{
      for(const pin of db.prepare(sql).iterate()){
        const match=lookup(pin);
        if(pin.state!=="VIC"){assert.equal(match,undefined);continue;}
        assert(match,pin.uuid);
        const {summary}=match;
        results[pin.uuid]=summary.areas.filter(r=>r.relation!=="nearby").map(r=>[r.layer,r.id,r.relation]);
      }
    }finally{db.close();}
  }
  process.stdout.write(JSON.stringify(results));
}else console.log("Service areas passed for holes, boundary points, overlap, missing data, empty windows and changed files.");
