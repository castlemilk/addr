// No public data or running service required.
import { createHash } from "node:crypto";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import assert from "node:assert/strict";
import { load } from "./property-layer-fixtures.mjs";

const {stormwaterAt}=load("src/lib/stormwater.ts");
const {drainExport,drainSelection,drainShapes,gapLabel,labelOf,matchesDrains}=load("src/lib/stormwater-view.ts");
const {horizontalMetres}=load("src/lib/geodesy.ts");
const {completeLayer}=load("src/lib/sites/client.ts");
const pin={lon:144.95,lat:-37.81};
const uuid="example";
const coordinates=[pin.lon,pin.lat];
const pit={layer:"stormwater-pits",key:"pit-7",reference:7,name:"Pit",sourceRow:1,attributes:{a:"0"}};
const pipe={layer:"drainpipes",key:"pipe-local-"+"a".repeat(20),name:"Drainpipe",sourceRow:2,attributes:{},
  upstream:{number:7,endpointGapM:0},downstream:{number:11}};
const match=(key,distanceM)=>({key,distanceM,nearestLon:pin.lon,nearestLat:pin.lat});
const root="https://data.melbourne.vic.gov.au/";
const stamp="2026-12-14T01:00:00Z";
const fixture={
  schema:1,radiusM:60,
  sources:["stormwater-pits","drainpipes","municipal-boundary"].map(layer=>({
    title:layer,layer,url:root+"explore/dataset/"+layer+"/",records:2,
    download:root+"api/explore/v2.1/catalog/datasets/"+layer+"/exports/geojson",
    licence:"https://creativecommons.org/licenses/by/4.0/legalcode",retrieved:stamp,processed:stamp,
    sha256:"1".repeat(64),metadataSha256:"2".repeat(64),
  })),
  assets:[{asset:pit,geometry:{type:"Point",coordinates}},{asset:pipe,geometry:{type:"LineString",coordinates:[coordinates,[144.951,pin.lat]]}}],
  pins:[{...pin,matches:[match(pit.key,0),match(pipe.key,0)]},{...pin,lon:145,matches:[]}],
};
const dir=mkdtempSync(path.join(tmpdir(),"addr-drains-"));
const write=content=>{
  const text=JSON.stringify(content);
  writeFileSync(path.join(dir,"nearby.json"),text);
  writeFileSync(path.join(dir,"nearby.sha256"),createHash("sha256").update(text).digest("hex"));
};
const read=()=>stormwaterAt(pin,dir);
try{
  assert.equal(await read(),undefined);
  write(fixture);
  const {summary,rows}=await read();
  assert.equal(summary.pits,1);
  assert.equal(summary.nearestPipeM,0);
  assert.equal(summary.nearestPitM,0);
  assert.equal(rows[1].asset.upstream.endpointGapM,0);
  assert.equal(rows[1].asset.downstream.endpointGapM,undefined);
  const empty=await stormwaterAt({...pin,lon:145},dir);
  assert.deepEqual(empty.rows,[]);
  assert.equal(empty.summary.nearestPitM,undefined);
  assert.equal(await stormwaterAt({...pin,lon:pin.lon+.000001},dir),undefined);
  assert.equal(labelOf(rows[1].asset),"Pipe, row 2");
  assert.equal(gapLabel(0),"<0.01 m");
  assert.equal(gapLabel(3898.1),"3.90 km");
  const features=rows.map(({asset,geometry})=>({type:"Feature",geometry,properties:{stormwater:asset,addressUuid:uuid}}));
  const data={type:"FeatureCollection",uuid,layer:"stormwater",features,attribution:summary.attribution,stormwater:summary};
  assert(matchesDrains(data,uuid,summary));
  assert(!matchesDrains(data,"other",summary));
  assert(!matchesDrains(data,uuid,{...summary,version:"changed"}));
  assert(!matchesDrains({...data,features:[features[0],features[0]]},uuid,summary));
  assert(!matchesDrains({...data,features:[features[0],{...features[1],properties:null}]},uuid,summary));
  const linked=new URLSearchParams("stormwater=both&drain=pit-7&drainVersion=abc");
  assert.deepEqual(drainSelection(linked,true),{mode:"both",key:"pit-7",version:"abc",view:"record"});
  assert.deepEqual(drainSelection(linked,false),{mode:"both",view:"fit"});
  assert.equal(drainSelection(new URLSearchParams("stormwater=constructor"),true),undefined);
  const shapes=drainShapes(pin,60,features,rows[1].asset);
  const [circle,point,line,target,gap]=shapes.features;
  assert.deepEqual([circle,point,line,target,gap].map(f=>f.properties.kind),["search","pits","pipes","target","gap"]);
  assert(line.properties.selected && !point.properties.selected);
  assert.deepEqual(circle.geometry.coordinates[0],circle.geometry.coordinates.at(-1));
  for(const v of circle.geometry.coordinates)assert(Math.abs(horizontalMetres(coordinates,v)-60)<.001);
  for(const [mode,chosen] of [["both",features],["pits",[features[0]]],["pipes",[features[1]]]]){
    const exported=drainExport(data,mode);
    assert.deepEqual(exported.features,chosen);
    assert.equal(exported.attribution,summary.attribution);
    assert(!("page" in exported));
  }
  writeFileSync(path.join(dir,"nearby.json"),"{}");
  assert.equal(await read(),undefined);
  for(const change of [
    f=>f.assets.push(f.assets[0]),f=>f.pins.push(f.pins[0]),f=>f.pins[0].matches.push(match(pit.key,0)),
    f=>f.sources[0].url="https://example.net/",f=>f.assets[1].geometry.coordinates.pop(),
    f=>f.pins[0].matches[0].distanceM=60.01,f=>f.assets[0].asset.key=7,f=>f.assets[1].asset.upstream.endpointGapM=-1,
  ]){
    const copy=structuredClone(fixture);
    change(copy);
    write(copy);
    assert.equal(await read(),undefined,String(change));
  }
  write(fixture);
  assert.deepEqual((await read()).rows,rows);

  const layerVersion="a".repeat(24);
  const url="/api/v1/properties/example/layers/stormwater?limit=1";
  const first={...data,layerVersion,features:[features[0]],page:{limit:1,offset:0,total:2,nextOffset:1}};
  const second={...data,layerVersion,features:[features[1]],page:{limit:1,offset:1,total:2,nextOffset:null}};
  const fetch=globalThis.fetch;
  try{
    const walk=async(overrides={})=>{
      const pages=[first,{...second,...overrides}];
      globalThis.fetch=async request=>{
        assert.equal(request,pages.length===2 ? url : url+"&layerVersion="+layerVersion+"&offset=1");
        return Response.json(pages.shift());
      };
      return completeLayer(url,new AbortController().signal,r=>r.stormwater.version);
    };
    assert.deepEqual((await walk()).features,features);
    for(const page of [{uuid:"other"},{layer:"trees"},{layerVersion:"b".repeat(24)},{layerVersion:undefined},{stormwater:{version:"other"}},{features:[]},{page:{...second.page,offset:2}},
      {page:{...second.page,total:3}},{page:{...second.page,nextOffset:1}}]){
      await assert.rejects(walk(page),/layer changed/);
    }
  }finally{globalThis.fetch=fetch;}
}finally{rmSync(dir,{force:true,recursive:true});}
console.log("Verified drainage evidence, coverage, invalidation, ordered pages, map geometry and filtered exports.");
