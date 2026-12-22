// Synthetic pin intersections, release validation, map state and street labels.
import { createHash } from "node:crypto";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import assert from "node:assert/strict";
import { load } from "./property-layer-fixtures.mjs";

const {localTangent,horizontalMetres}=load("src/lib/geodesy.ts");
const {surroundingsAt,compareSurroundings,contextEndpoint}=load("src/lib/surroundings.ts");
const {activeGroups,nearestRoadRecords,contextStats,contextItem,contextMeasure,gapFor,labelFor,contextParams,contextShapes,contextView,groups,matchesContext,roadLabels}=load("src/lib/surroundings-view.ts");
const dir=mkdtempSync(path.join(tmpdir(),"addr-surroundings-"));
const uuid="test",lon=144.95,lat=-37.81;
const corner=[lon,lat];
const square=[corner,[lon+.001,lat],[lon+.001,lat+.001],[lon,lat+.001],corner];
const objects=[
  {record:{layer:"parcel_view",ufi:"111",pfi:"1"},geometry:{type:"MultiPolygon",coordinates:[[square]]}},
  {record:{layer:"road_casement_polygon",ufi:"222",pfi:"2"},geometry:{type:"Polygon",coordinates:[square]}},
  {record:{layer:"tr_road",ufi:"111",pfi:"3",name:"Test Lane",featureType:"road"},
    geometry:{type:"LineString",coordinates:[[lon,lat+.0001],[lon-.001,lat+.0001]]}},
];
// Deliberately place a closer unnamed road, an unnamed trail and a bridge
// above a named road. A named road can span several source segments.
const nearby=(ufi,distanceM,featureType,name,layer="tr_road")=>({properties:{surrounding:{
  layer,ufi,pfi:ufi,featureType,name,distanceM,relation:distanceM===0?"boundary":"nearby",
}}});
const nearestRows=[
  nearby("8",35.888,"road","Cambridge Road"), nearby("3",9.69,"trail","Unnamed"),
  nearby("7",42.31,"road","Cambridge Road"), nearby("4",22.046,"road"," UNNAMED "),
  nearby("2",6.95,undefined,undefined,"road_casement_polygon"), nearby("1",2,"bridge","Bridge Street"),
  nearby("5",24.301,"road"), nearby("6",11.5,"trail","Track"),
];
const closest=features=>nearestRoadRecords(contextStats(features.map(contextItem)).nearestTransport);
const picks=closest(nearestRows);
assert.deepEqual(contextStats(nearestRows.map(contextItem)).nearestTransport,{
  roadCasement:picks[0],trail:picks[1],unnamedRoad:picks[2],namedRoad:picks[3],
});
assert.equal(closest([nearby("20",3,"road","Lane"),nearby("11",3,"road","Lane")])[0].ufi,"11");
assert.deepEqual(picks.map(r=>r.ufi),["2","3","4","8"]);
assert.deepEqual(closest(nearestRows.toReversed()),picks);
assert.equal(labelFor(contextItem(nearby("1",3,"trail","Palmyra Way"))),"Palmyra Way (trail)");
assert.equal(labelFor(contextItem(nearby("1",3,"trail","Capital City Trail"))),"Capital City Trail");
assert.deepEqual(picks.slice(1).map(labelFor),["Unnamed trail","Unnamed road","Cambridge Road"]);
assert.deepEqual(picks.map(gapFor),["6.95 m from pin","9.69 m from pin","22.0 m from pin","35.9 m from pin"]);
assert.deepEqual(closest([nearestRows[1]]),[picks[1]]);
assert.deepEqual(closest([nearby("1",0,undefined,undefined,"parcel_view")]),[]);
assert.equal(gapFor(closest([nearby("1",0,undefined,undefined,"road_casement_polygon")])[0]),"On pin");

// A nearest point can lie between vertices, on a hole or on a detached part.
const frame=localTangent({lon,lat});
const point=(x,y)=>{
  const position=frame.unproject([x,y]);
  return [position.lon,position.lat];
};
const ring=(left,right,y)=>[point(left,-y),point(right,-y),point(right,y),point(left,y),point(left,-y)];
for(const [geometry,expected,distanceM] of [
  [{type:"LineString",coordinates:[point(-65,19),point(-65,19),point(55,19)]},point(0,19),19],
  [{type:"Polygon",coordinates:[ring(-45,45,60),ring(-10,5,16)]},point(5,0),5],
  [{type:"MultiPolygon",coordinates:[[ring(-330,-200,350)],[ring(119,180,85)]]},point(119,0),119],
]){
  const record={distanceM,relation:"nearby"};
  const end=contextEndpoint(frame,geometry,record);
  assert(horizontalMetres([end.lon,end.lat],expected)<.001);
  const annotation=contextMeasure({lon,lat},{...record,nearestPoint:end});
  assert.deepEqual(annotation.data.features[0].geometry.coordinates,[corner,[end.lon,end.lat]]);
  assert.deepEqual(annotation.data.features[1].geometry.coordinates,[end.lon,end.lat]);
  assert.equal(contextEndpoint(frame,geometry,{...record,distanceM:distanceM+1}),undefined);
  assert.equal(contextEndpoint(frame,geometry,{...record,relation:"inside"}),undefined);
  assert.equal(contextMeasure({lon,lat},{...record,relation:"boundary",nearestPoint:end}),undefined);
  assert.equal(contextMeasure({lon,lat},record),undefined);
}
const sources=objects.map(({record:{layer}})=>({
  layer,records:1,retrieved:"2026-12-14T00:00:00Z",sha256:"f".repeat(64),url:"https://discover.data.vic.gov.au/dataset/source",
  download:"https://opendata.maps.vic.gov.au/geoserver/wfs?srsName=EPSG:7855&typeNames=open-data-platform:"+layer+"&startIndex=0",
}));
const matches=objects.map(({record:{layer,ufi}},i)=>({layer,ufi,relation:i===2 ? "nearby" : "boundary",distanceM:i===2 ? 11.1 : 0}));
const snapshot={schema:1,radiusM:120,bounds:[144.9,-37.9,145,-37.8],sources,records:objects,pins:[
  {lon,lat,matches},{lon:lon+.02,lat,matches:[]},
]};
const write=(value=snapshot,folder=dir)=>{
  const raw=JSON.stringify(value);
  writeFileSync(path.join(folder,"nearby.json"),raw);
  writeFileSync(path.join(folder,"nearby.sha256"),createHash("sha256").update(raw).digest("hex"));
};
const read=()=>surroundingsAt({lon,lat},dir);
try {
  assert.equal(await read(),undefined);
  write();
  const {rows,summary}=await read();
  assert.equal(summary.atPin.length,2);
  assert.deepEqual(summary.nearestTransport,{roadCasement:rows[1].record,namedRoad:rows[2].record});
  const first={summary,rows:rows.slice(0,2)},second={summary,rows:rows.slice(1)};
  // The road and parcel use the same UFI. Only the casement is shared.
  assert.deepEqual(compareSurroundings(first,second),{
    version:summary.version,radiusM:120,localOnly:["parcel_view.111"],shared:["road_casement_polygon.222"],vicmapOnly:["tr_road.111"],
  });
  assert.equal(compareSurroundings(first,undefined),undefined);
  assert.equal(compareSurroundings(undefined,second),undefined);
  assert.equal(compareSurroundings(first,{...second,summary:{...summary,version:"other"}}),undefined);
  assert.equal(compareSurroundings(first,{...second,summary:{...summary,radiusM:50}}),undefined);
  const empty=await surroundingsAt({lon:lon+.02,lat},dir);
  assert.deepEqual(empty.summary.nearestTransport,{});
  assert.deepEqual(compareSurroundings(empty,empty),{
    version:summary.version,radiusM:120,localOnly:[],shared:[],vicmapOnly:[],
  });
  assert.equal((await surroundingsAt({lon:lon+.02,lat},dir)).summary.atPin.length,0);
  assert.equal(await surroundingsAt({lon:lon+.00001,lat},dir),undefined);
  const features=rows.map(({geometry,record})=>({type:"Feature",geometry,properties:{addressUuid:uuid,surrounding:record}}));
  const map={layer:"surroundings",type:"FeatureCollection",uuid,features,attribution:summary.attribution,surroundings:summary};
  assert(matchesContext(map,uuid,summary));
  assert(!matchesContext({...map,features:[features[0],features[1],features[0]]},uuid,summary));
  assert(!matchesContext(map,"other",summary));
  assert(!matchesContext(map,uuid,{...summary,version:"changed"}));
  assert(!matchesContext(map,uuid,{...summary,atPin:[]}));
  assert.deepEqual(activeGroups(null),[]);
  assert.deepEqual(activeGroups("lines,constructor,__proto__,lines,parcels"),["parcels","lines"]);
  assert.deepEqual(activeGroups("all"),groups);
  assert.deepEqual(contextParams(["lines"],rows[2].record,summary.version),{
    surroundings:"lines",vicmapFeature:"tr_road.111",vicmapVersion:summary.version,
  });
  assert.deepEqual(contextParams([]),{});
  const chosen=contextView(map,["lines"]).collection;
  assert.equal(chosen.features.length,1);
  assert.deepEqual(chosen.surroundings.nearestTransport,{namedRoad:rows[2].record});
  assert.deepEqual(chosen.surroundings.atPin,[]);
  assert.deepEqual([chosen.surroundings.parcels,chosen.surroundings.casements,chosen.surroundings.lines],[0,0,1]);
  assert.deepEqual(chosen.features[0].geometry,objects[2].geometry);
  assert.equal(chosen.attribution,summary.attribution);
  const peer="vicmap-addr-106",version=summary.version;
  const comparison=compareSurroundings({summary,rows},second);
  const candidate={address:{uuid:peer},nearby:comparison};
  const pair={vicmapAlternative:candidate};
  const filter={scope:"shared",peer,version};
  assert.deepEqual(contextParams(groups,undefined,version,filter),{
    surroundings:"all",vicmapScope:"shared",vicmapPeer:peer,vicmapVersion:version,
  });
  assert.deepEqual(contextParams([],undefined,version,filter),{});
  const {collection,parts}=contextView(map,groups,pair,filter);
  assert.deepEqual(collection.features,features.slice(1));
  assert.equal(collection.scope,"shared");
  assert.equal(collection.comparisonUuid,peer);
  assert.equal(collection.attribution,summary.attribution);
  assert.equal(parts.unique.length,1);
  assert.equal(parts.side,"localOnly");
  const reverse={localAlternative:{...candidate,nearby:{...comparison,localOnly:["tr_road.444"],vicmapOnly:comparison.localOnly}}};
  const back=contextView(map,groups,reverse,{...filter,scope:"vicmapOnly"});
  assert.deepEqual(back.collection.features,[features[0]]);
  assert.deepEqual(back.collection.surroundings.nearestTransport,{});
  assert.deepEqual(back.collection.surroundings.atPin,[rows[0].record]);
  assert.equal(summary.nearestTransport.namedRoad.ufi,"111");
  assert.equal(back.parts.peerKeys.length,1);
  assert.equal(back.parts.peerSide,"localOnly");
  assert.equal(contextView(map,["parcels"],reverse).parts.peerKeys.length,0);
  assert.equal(contextView(map,groups,reverse,{...filter,scope:"localOnly"}),undefined);
  assert.equal(contextView(map,groups,{...pair,...reverse},filter),undefined);
  assert.deepEqual(contextView(map,groups,pair,{...filter,scope:"localOnly"}).collection.features,[features[0]]);
  assert.deepEqual(contextView(map,["parcels"],pair,filter).collection.features,[]);
  assert.deepEqual(contextView(map,["lines"],pair).collection,chosen);
  assert.deepEqual(contextView(map,groups,undefined).collection.features,features);
  for(const invalid of [{scope:"unknown"},{scope:"constructor"},{peer:"wrong"},{version:""}])
    assert.equal(contextView(map,groups,pair,{...filter,...invalid}),undefined);
  for(const invalid of [{version:"old"},{radiusM:0},{localOnly:[]},{localOnly:["parcel_view.999"]},
    {localOnly:["tr_road.111"]},{vicmapOnly:["parcel_view.111"]}]){
    const other={vicmapAlternative:{...candidate,nearby:{...comparison,...invalid}}};
    assert.equal(contextView(map,["lines"],other,filter),undefined);
    assert.equal(contextView(map,groups,other).parts,undefined);
  }
  assert.equal(contextView(map,groups,undefined,filter),undefined);
  const painted=contextShapes(features,rows[1].record);
  assert.deepEqual(painted.features.map(f=>f.properties.atPin),[true,true,false]);
  assert.deepEqual(painted.features.map(f=>f.properties.selected),[false,true,false]);
  assert.deepEqual(painted.features.map(f=>f.properties.key),["parcel_view.111","road_casement_polygon.222","tr_road.111"]);
  // The same name on the reverse carriageway should label only once.
  const line=(name,y,reverse=false)=>({geometry:{type:"LineString",coordinates:reverse ? [[90,y],[-90,y]] : [[-90,y],[90,y]]},
    properties:{surrounding:{featureType:"road",name}}});
  const streets=[line("Test Lane",70,true),line("Test Lane",73),line("Unnamed",90),line("Short",150)];
  const labels=roadLabels(streets,p=>p,260,300,[]);
  assert.equal(labels.length,1);
  assert.equal(labels[0].name,"Test Lane");
  assert.equal(Math.abs(labels[0].angle),0);
  const blocked=Array.from({length:25},(_,i)=>[i*8-96,70]);
  assert.deepEqual(roadLabels(streets,p=>p,260,300,blocked),[]);
  writeFileSync(path.join(dir,"nearby.json"),"{}");
  assert.equal(await read(),undefined);
  for(const change of [
    obj=>obj.sources.pop(),obj=>obj.sources[0].download=obj.sources[0].download.replace("startIndex=0","startIndex=1"),
    obj=>obj.sources[0].download=obj.sources[0].download.replace("7855","4326"),
    obj=>obj.records.push(obj.records[0]),obj=>obj.records[2].record.ufi="",
    obj=>obj.records[0].geometry.coordinates[0][0].pop(),obj=>obj.pins[0].matches[2].distanceM=120.01,
    obj=>obj.pins[0].matches.push(obj.pins[0].matches[0]),obj=>obj.pins[0].matches[1].relation="other",
    obj=>obj.pins[1].lon=144.901,
  ]){
    const data=structuredClone(snapshot);
    change(data);
    write(data);
    assert.equal(await read(),undefined,String(change));
  }
  // The tile checksum, its manifest and the exact position must all agree.
  write();
  const district=path.join(dir,"mooroolbark");
  mkdirSync(path.join(district,"tiles"),{recursive:true});
  const content=JSON.stringify(snapshot);
  const hash=createHash("sha256").update(content).digest("hex");
  const tile=path.join(district,"tiles",hash+".json");
  const cell=Math.floor(lon*200)+"_"+Math.floor(lat*200);
  const manifest={schema:1,scale:200,tiles:{[cell]:hash}};
  write(manifest,district);
  assert.equal(await read(),undefined);
  writeFileSync(tile,content);
  const hit=await read();
  assert.equal(hit.summary.version,createHash("sha256").update(JSON.stringify(manifest)).digest("hex").slice(0,24));
  assert.deepEqual(hit.rows,rows);
  assert.equal(await surroundingsAt({lon:lon+.00001,lat},dir),undefined);
  writeFileSync(tile,"{}");
  assert.equal(await read(),undefined);
  writeFileSync(tile,content);
  assert.deepEqual((await read()).rows,rows);
  write({...manifest,tiles:{[cell]:"0".repeat(64)}},district);
  assert.equal(await read(),undefined);
} finally {
  rmSync(dir,{force:true,recursive:true});
}
console.log("Verified pin matches, holes in coverage, layer identities, toggles, labels, complete releases and exports.");

// Optional full-register check. Read the names and classes from the original
// WFS pages, then take the first of each type in distance order. The geometry
// comparisons are independent in scripts/ml/verify_surroundings.py.
if(process.argv.includes("--register")) {
  const key=row=>row.layer+"."+row.ufi;
  for(const district of [".","mooroolbark"]) {
    const folder=path.join("data/vicmap/surroundings",district);
    const read=file=>JSON.parse(readFileSync(path.join(folder,file),"utf8"));
    const manifest=read("nearby.json");
    const files=manifest.tiles ? Object.values(manifest.tiles).map(h=>"tiles/"+h+".json") : ["nearby.json"];
    const types=new Map();
    for(const {layer,download,sha256} of read(files[0]).sources) {
      if(layer==="parcel_view")continue;
      const offset=new URL(download).searchParams.get("startIndex");
      const body=readFileSync(path.join(folder,"source",layer+"-"+offset+".json"));
      assert.equal(createHash("sha256").update(body).digest("hex"),sha256);
      for(const {properties:p} of JSON.parse(body).features) {
        const name=p.ezi_road_name_label?.trim();
        const tag=layer==="road_casement_polygon" ? "casement" : p.feature_type_code;
        if(tag==="road" && (!name || /^unnamed$/i.test(name)))types.set(layer+"."+p.ufi,"unnamed");
        else if(["road","trail","casement"].includes(tag))types.set(layer+"."+p.ufi,tag);
      }
    }
    let checked=0,total=0,empty=0;
    for(const file of files) {
      const {records,pins}=read(file);
      const byId=new Map(records.map(({record})=>[key(record),record]));
      for(const {matches,lat,lon} of pins) {
        const roads=matches.filter(m=>m.layer!=="parcel_view");
        const sorted=roads.toSorted((a,b)=>a.distanceM-b.distanceM || (key(a)<key(b) ? -1 : 1));
        const expected=new Map();
        for(const row of sorted) {
          const type=types.get(key(row));
          if(type && !expected.has(type))expected.set(type,key(row));
        }
        const features=roads.reverse().map(m=>({properties:{surrounding:{...byId.get(key(m)),...m}}}));
        assert.deepEqual(closest(features).map(key),[...expected.values()],lat+", "+lon);
        checked++;
        total+=expected.size;
        if(!expected.size)empty++;
      }
    }
    assert(checked && total);
    console.log(folder,checked,"pins,",total,"road and trail shortcuts,",empty,"pins without shortcuts");
  }
}
