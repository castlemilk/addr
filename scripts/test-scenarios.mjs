// Deterministic reference cases. No local geo database, server or network required.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createRequire } from "node:module";
import { buildSync } from "esbuild";

const require=createRequire(import.meta.url);
const out={exports:{}};
const src=buildSync({stdin:{contents:'export * from "./src/lib/scenarios/wind-view"; export * from "./src/lib/scenarios/wind-reader"; export * from "./src/lib/scenarios/station-wind"; export * from "./src/lib/scenarios/grid"; export * from "./src/lib/scenarios/simulate"; export * from "./src/lib/scenarios/cartography"; export * from "./src/lib/scenarios/packet"; export * from "./src/lib/scenarios/planting"; export * from "./src/lib/scenarios/links"; export * from "./src/lib/property-links"; export * from "./src/lib/scenarios/roof-light"; export * from "./src/lib/roof-solid";',resolveDir:process.cwd()},
  bundle:true,platform:"node",packages:"external",format:"cjs",write:false});
new Function("module","exports","require",src.outputFiles[0].text)(out,out.exports,require);
const {groundField,lotTerrain,simulate,paint,sunPosition,comparison,compareSettings,pack,unpack,evaluate,readInput,propertyPath}=out.exports;

{
  const {rose,agreement,sectorIndex,frequency,windSelection,stationUrl}=out.exports;
  const selectedHours=(calendar,query)=>out.exports.selectedHours(calendar,query,{first:"2020-01-01",last:"2024-12-31"});
  assert.deepEqual(selectedHours([2011020321,2019123123,2020010100,2024123123,2025010100],{}),[2,3]);
  assert.deepEqual(out.exports.commonPeriods([["2011-02-01","2011-02-28"],["2022-01-01","2026-10-31"]],
    [{first:"2011-01-29",last:"2011-02-04"},{first:"2020-01-01",last:"2025-08-24"}]),
    [{first:"2011-02-01",last:"2011-02-04"},{first:"2022-01-01",last:"2025-08-24"}]);
  const choose=q=>windSelection(new URLSearchParams(q));
  assert.deepEqual(choose("bearing=13").query,{season:"all",hour:15});
  assert.deepEqual(choose("windHour=all&windYear=2024&windMinC=-2.5").query,{year:2024,season:"all",minAirC:-2.5});
  const midnight=choose("windHour=0&windSeason=winter&windYear=2022&windMinC=0&season=summer");
  assert(!midnight.invalid);
  assert.equal(stationUrl("28756",midnight.query),"/api/v1/properties/28756/station-wind?season=winter&hour=0&year=2022&minAirC=0");
  assert.equal(stationUrl("28756",{season:"all",hour:undefined}),"/api/v1/properties/28756/station-wind?season=all");
  for (const q of ["windHour=9&windHour=11","windHour=24","windHour=8.5","windHour=","windSeason=forecast",
    "windStation=neighbour","windYear=2025","windYear=-1","windMinC=NaN","windMinC=56","windMinC=-41"]) {
    assert(choose(q).invalid,q);
  }
  assert.deepEqual([0,22,22.5,23,337,338,359].map(sectorIndex),[0,0,1,1,7,0,0]);
  assert.equal(frequency(0,0),null);
  assert.equal(frequency(0,12),0);
  const stamps=[2023120100,2024010100,2024040702,2024040702,2024070100,2024100603];
  assert.deepEqual(selectedHours(stamps,{hour:0,year:2024,season:"summer"}),[1]);
  assert.deepEqual(selectedHours(stamps,{hour:2,season:"autumn"}),[2,3]);
  assert.deepEqual(selectedHours(stamps,{season:"winter"}),[4]);
  assert.deepEqual(selectedHours(stamps,{season:"spring",hour:2}),[]);
  const hours=[null,[null,null,405],[null,0,300],[0,27,305],[345,28,310],[5,55,299],
    [340,56,301],[359,83,320],[21,84,310],[45,17,null],[89,10,-10]];
  const all=rose(hours,hours.map((_,i)=>i));
  assert.deepEqual(all.summary.sectors[0],{bearing:0,count:6,under10:1,from10:2,from20:2,from30:1});
  assert.equal(all.summary.calm,1);
  assert.equal(all.summary.count,9);
  assert.equal(all.summary.air.count,8);
  assert.equal(all.summary.air.lowC,-1);
  assert.equal(all.summary.air.highC,32);
  const hot=rose(hours,hours.map((_,i)=>i),30);
  assert.equal(hot.summary.count,6);
  assert.equal(hot.summary.missing,1);
  assert.equal(hot.summary.rejected,1);
  assert.equal(hot.summary.belowMinimum,2);
  assert.equal(hot.summary.missingAir,1);
  assert.equal(hot.summary.air.count,6);
  assert.equal(hot.summary.air.lowC,30);
  assert.equal(rose(hours,[0,1]).summary.air,undefined);
  assert.deepEqual(agreement([null,-1,4,3,0,-1,7],[1,-1,0,3,7,5,null]),
    {both:5,bothCalm:1,bothDirectional:3,sameSector:1,oppositeSector:1});
}

{
  const {windDay,windDayCsv,windEventUrl,gaugeEventUrl,matchesGaugeDay,forGauge,windSelection}=out.exports;
  const date="2022-04-03";
  const id="94872099999";
  const hours=Array(25).fill(null);
  hours[0]=[0,24,205];
  hours[1]=[null,0,0];
  hours[2]=[null,null,64];
  hours[16]=[90,50,154];
  hours[17]=[120,40,130];
  const station={id,hours,name:"Sample",sources:[{year:2022,url:"2022.csv",sha256:"abc"}],location:{}};
  const calendar=hours.map((_,i)=>i<14 ? 2022040210+i : 2022040300+i-(i<17?14:15));
  const archive={periods:[{first:date,last:date,offset:0}],calendar,stations:[station]};
  const {timeline,indices}=windDay(date,archive);
  assert.deepEqual(indices,Array.from({length:24},(_,i)=>i+1));
  assert.equal(timeline[16].localTime,"2022-04-03T02:00:00+11:00");
  assert.equal(timeline[17].localTime,"2022-04-03T02:00:00+10:00");
  assert.equal(timeline[16].gaugeTime,"2022-04-03T01:00:00+10:00");
  assert.equal(timeline[16].readings[0].speedKmh,18);
  assert.equal(timeline[17].readings[0].fromDegrees,120);
  assert.deepEqual(timeline.slice(0,4).map(t=>t.readings[0].status),["directional","calm","rejected","missing"]);
  assert.throws(()=>windDay("2023-02-29",archive),/real gauge day/);
  assert.throws(()=>windDay("2022-04-02",archive),/outside/);
  assert.throws(()=>windDay("2022-04-04",archive),/outside/);
  assert.throws(()=>windDay(date,{...archive,calendar:[2022040208,...calendar.slice(1)]}),/inconsistent/);
  const version="f".repeat(24);
  const key={uuid:"abc",snapshot:"release",addressPfi:1};
  const report={...key,version,rainDate:date,scheduled:24,timeline,stations:[station]};
  assert(matchesGaugeDay(report,date));
  assert(!matchesGaugeDay({...report,timeline:timeline.slice(1)},date));
  assert(!matchesGaugeDay({...report,stations:[{id:"other"}]},date));
  const rain={...key,date,start:timeline[0].gaugeTime,end:timeline[24].gaugeTime,
    hours:timeline.slice(1).map(t=>({hour:t.step,end:t.gaugeTime}))};
  assert.equal(forGauge(report,rain),report);
  for (const mismatch of [{uuid:"def"},{snapshot:"stale"},{addressPfi:2},{date:"2022-04-04"},
    {end:timeline[23].gaugeTime},{hours:rain.hours.slice().reverse()}]) {
    assert.equal(forGauge(report,{...rain,...mismatch}),undefined);
  }
  const rows=windDayCsv(report).trim().split("\r\n");
  assert.equal(rows.length,26);
  assert(rows[1].includes('"directional",0,8.64,20.5,'));
  assert(rows[2].includes('"calm","",0,0,'));
  assert(rows[3].includes('"rejected","","",6.4,'));
  assert(rows[4].includes('"missing","","","",'));
  const folder=mkdtempSync(join(tmpdir(),"addr-station-test-"));
  try {
    const {readStationWind,weatherPeriods}=out.exports;
    const read=(version)=>readStationWind({
      uuid:"abc",site:{addresses:[{uuid:"abc",id:5,lat:-37.79,lon:145.31}]},release:{version:"test"},
    },{key:"abc",rainDate:date,version},folder);
    const path=join(folder,"wind.json");
    const coverage=()=>weatherPeriods([[date,date]],folder);
    const first={...station,lat:-37.88,lon:145.32,elevationM:100,history:[],sourceName:station.name,
      location:{bureauId:"A",inferred:false}};
    const second={...first,id:"95867099999",lat:-37.9,hours:Array(25).fill(null)};
    const data={...archive,schema:2,timeZone:"Australia/Melbourne",first:"2022-04-02",last:date,stations:[first,second]};
    const write=data=>{
      const body=JSON.stringify(data);
      writeFileSync(path,body);
      const digest=createHash("sha256").update(body).digest("hex");
      writeFileSync(join(folder,"wind.sha256"),digest);
      return digest.slice(0,24);
    };
    const unavailable=async()=>{
      await assert.rejects(read(),{status:422});
      assert.deepEqual(await coverage(),[]);
    };
    await unavailable();
    const original=write(data);
    assert.deepEqual(await coverage(),[{first:date,last:date}]);
    assert.equal((await read(original)).timeline[16].readings[0].fromDegrees,90);
    writeFileSync(path,"broken");
    await unavailable();
    write({...data,periods:[{first:date,last:date,offset:1}]});
    await unavailable();
    write({...data,stations:[first,first]});
    await unavailable();
    write({...data,stations:[first,{...second,history:undefined}]});
    await unavailable();
    const replaced=write({...data,stations:[{...first,hours:second.hours},second]});
    await assert.rejects(read(original),{status:422});
    assert.notEqual(original,replaced);
    assert.equal((await read(replaced)).timeline[16].readings[0].status,"missing");
  } finally {
    rmSync(folder,{force:true,recursive:true});
  }
  const event={date,through:17,gauge:"229249A",rainVersion:"b".repeat(24),flow:true,registry:true};
  const base="http://localhost/explore?address=1";
  const url=new URL(windEventUrl(base,report,event,id,120));
  const input=windSelection(url.searchParams);
  assert.deepEqual(input,{query:{rainDate:date,version},station:id,event,invalid:false});
  assert.equal(url.searchParams.get("bearing"),"120");
  const back=new URL(gaugeEventUrl(base,input.event));
  assert.equal(back.hash,"#hour-weather");
  assert.deepEqual(Object.fromEntries(back.searchParams),{address:"1",tool:"storms",rainDate:date,
    through:"17",creek:"flow",gauge:"229249A",rainVersion:event.rainVersion});
  for (const q of ["windThrough=24","windDay=bad","windDay="+date+"&windHour=15","windDay="+date+"&windMinC=3",
    "windDay="+date+"&windThrough=0","windDay="+date+"&windThrough=25","windDay="+date+"&windGauge=bad",
    "windDay="+date+"&windStation=abc","windDay="+date+"&windPin=invalid","windDay="+date+"&windVersion=10"]) {
    assert(windSelection(new URLSearchParams(q)).invalid,q);
  }
}

const origin={lat:-37.79,lon:145.31};
const box=(x,y,u,v)=>[[x,y],[u,y],[u,v],[x,v]];
const lot=[box(-5,-5,5,5)];
const plain=()=>groundField(origin,lot,()=>100);
const roof=(x,y,u,v,z)=>[x,y,z,u,y,z,u,v,z,u,v,z,x,v,z,x,y,z];
// A roof below a crown can regain light when crowns are excluded. A taller
// neighbour or nearby ridge must keep blocking in both cases.
const square={points:box(-2,-2,2,2).map(([x,y])=>[x,y,3]),groups:{roof:[0,1,2,2,3,0]}};
const facets=out.exports.roofFacets(square);
assert.equal(facets.length,1);
assert.equal(facets[0].bearing,null);
const selectedRoof={kind:"selected",positions:roof(-2,-2,2,2,3),base:100};
const cover=(kind,height=3.2)=>({kind,positions:roof(-7,-7,7,7,height),base:100});
const light=(mesh,field=plain(),dx=0)=>out.exports.roofLight(field,mesh,square,facets,{dx,dy:0,scale:1});
assert.equal(light([]),undefined);
assert.equal(light([selectedRoof],plain(),42),undefined);
const unblocked=light([selectedRoof])[0];
const canopy=light([selectedRoof,cover("tree")])[0];
const neighbour=light([selectedRoof,cover("neighbour")])[0];
const highTree=light([selectedRoof,cover("tree",1000)])[0];
const ring=groundField(origin,lot,(x,y)=>Math.hypot(x,y)>5 ? 200 : 100);
const ridge=light([selectedRoof],ring)[0];
for(const season of ["summer","winter"]) {
  assert.equal(unblocked[season].hours,9);
  assert.equal(unblocked[season].areaM2[18],16);
  assert.equal(canopy[season].hours,0);
  assert.equal(canopy[season].areaM2[0],16);
  assert.equal(canopy[season].withoutTreesHours,9);
  assert.equal(canopy[season].withoutTreesM2[18],16);
  assert.equal(neighbour[season].withoutTreesHours,0);
  assert.equal(highTree[season].hours,9);
  assert.equal(ridge[season].withoutTreesHours,0);
}
// Check the projection against direct ray/plane intersections at each minute.
// A sub-grid eave patch has one sample at (0,0,103). The two horizontal slabs
// cast overlapping shadows. Neither the ground raster nor a band midpoint
// should affect the sample's exposure.
const patch={points:[[-.08,-.04,3],[.08,-.04,3],[0,.08,3]],groups:{roof:[0,1,2]}};
const plates=[{kind:"tree",height:4,rect:[-2.2,-.6,2.9,5.8]},
  {kind:"neighbour",height:6,rect:[1.13,-2,3.28,10]}];
const screens=plates.map(({kind,height,rect})=>({kind,base:100,positions:roof(...rect,height)}));
const exposure=out.exports.roofLight(plain(),[selectedRoof,...screens],patch,out.exports.roofFacets(patch),
  {dx:0,dy:0,scale:1})[0];
assert.equal(exposure.samples,1);
for (const season of ["summer","winter"]) {
  let on=0,off=0;
  for (let minute=0;minute<=540;minute++) {
    const {azimuth,altitude}=sunPosition(origin,season,8+minute/60);
    const hits=plates.map(({height,rect:[west,south,east,north]})=>{
      const distance=(height-3)/Math.tan(altitude*Math.PI/180);
      const x=distance*Math.sin(azimuth*Math.PI/180),y=distance*Math.cos(azimuth*Math.PI/180);
      return distance<=40 && west<=x && x<=east && south<=y && y<=north;
    });
    const halfMinutes=minute===0 || minute===540 ? 1 : 2;
    if (!hits[1]) off+=halfMinutes;
    if (!hits.some(Boolean)) on+=halfMinutes;
  }
  const reading=exposure[season];
  assert(on<off && off<1080 && off%60!==0);
  assert(Math.abs(reading.hours-on/120)<1e-9);
  assert(Math.abs(reading.withoutTreesHours-off/120)<1e-9);
  assert.equal(reading.areaM2.findIndex(a=>a>0),Math.floor(on/60));
  assert.equal(reading.withoutTreesM2.findIndex(a=>a>0),Math.floor(off/60));
}
console.log("Verified minute sampling against direct rays, mesh overlap, crowns, terrain and missing coverage.");

const flood=rise=>({scenario:"flood",rise});
const heat={scenario:"heat",hour:13,season:"summer",trees:true};
const wind={scenario:"wind",bearing:0,trees:true};
const withoutTrees=input=>({...input,trees:false});
// A ground export can be complete on the lot while a simulation lacks its surroundings.
const yard=(x,y)=>Math.abs(x)<5 && Math.abs(y)<5 ? 112.349 : null;
assert.equal(groundField(origin,lot,yard),null);
const inside=lotTerrain(origin,lot,yard);
assert.equal(inside.values.length,100);
assert(inside.values.every(value=>value===112.35));
assert.equal(lotTerrain(origin,lot,x=>x<0 ? null : 100),null);
assert.equal(lotTerrain(origin,lot,()=>Infinity),null);
assert.equal(lotTerrain(origin,[box(0,0,1000,1)],()=>101),null);
assert.equal(lotTerrain(origin,[box(0,0,1,1)],()=>101),null);
const measured=shape=>lotTerrain(origin,shape,()=>100).values.filter(v=>v!=null).length;
assert.equal(measured([...lot,box(-1,-1,1,1)]),96);
assert.equal(measured([...lot,box(-1.5,-1.5,1.5,1.5)]),96,"include centres exactly on the hole boundary");
assert.equal(measured([box(-4.5,-5,5,5)]),100);
assert.equal(measured([box(-4.499,-5,5,5)]),90,"lot mask must not snap a centre 1 mm outside");
const holes=groundField(origin,[...lot,box(-1,-1,1,1)],()=>100);
assert.equal(simulate(holes,flood(.25),100).wetM2,96);
assert.equal(groundField(origin,lot,x=>x>12 ? null : 100),null);
assert.equal(groundField(origin,[box(0,0,1000,1)],()=>100),null);
assert.equal(groundField(origin,[box(0,0,1,1)],()=>100),null);
assert.equal(simulate(plain(),flood(0),100).wetM2,0);
assert.equal(simulate(plain(),flood(.25),100).maxDepth,.25);
const edge=simulate(plain(),flood(.003),100);
assert.equal(edge.levelAhd,100.003);
assert.equal(edge.maxDepth,.003);
assert.equal(edge.wetM2,edge.grid.values.filter(v=>v>0).length);
assert.equal(out.exports.label(edge,edge.grid.values[0]),"<0.01 m deep");
assert.equal(out.exports.cartography(edge).paths[0].d,"");
const grade=groundField(origin,lot,x=>100+x*.1);
const half=simulate(grade,flood(.5),99.5);
assert.equal(half.wetM2,50);
assert.deepEqual(half.grid.values.slice(0,10),[.45,.35,.25,.15,.05,0,0,0,0,0]);
const bowl=groundField(origin,lot,(x,y)=>Math.max(Math.abs(x),Math.abs(y))===7.5 ? 101 : 100);
assert.equal(simulate(bowl,flood(.5),100).wetM2,0);
assert.equal(simulate(bowl,flood(1.1),100).wetM2,100);
// No diagonal, wrapped-row or through-the-corner connectivity.
const diagonal=groundField(origin,lot,(x,y)=>x===y || Math.max(Math.abs(x),Math.abs(y))<6 ? 100 : 101);
assert.equal(simulate(diagonal,flood(.5),100).wetM2,0);
const wall=groundField(origin,lot,(x,y)=>Math.max(Math.abs(x),Math.abs(y))===7.5 && x!==.5 ? 101 : 100);
assert.equal(simulate(wall,flood(.5),100).wetM2,100);
const sun=sunPosition(origin,"summer",13);
assert(sun.altitude>72 && sun.altitude<75 && sun.azimuth>18 && sun.azimuth<25);
assert(sunPosition(origin,"winter",12).altitude<32);
assert(sunPosition(origin,"summer",9).azimuth<120);
assert(sunPosition(origin,"summer",16).azimuth>260);
const daylight=simulate(plain(),heat,100);
assert.equal(daylight.shadeM2,0);
assert(Math.abs(daylight.meanDirectPercent-100*Math.sin(sun.altitude*Math.PI/180))<.01);
const poleward=groundField(origin,lot,(_,y)=>100+y*.25);
assert(simulate(poleward,heat,100).meanDirectPercent<daylight.meanDirectPercent);
assert.equal(simulate(plain(),wind,100).openPercent,100);
assert(simulate(poleward,wind,100).openPercent<100);
const walled=plain();
paint(walled,roof(-35,6,35,9,12),100);
assert.equal(simulate(walled,wind,100).openPercent,0);
assert.equal(simulate(walled,{...wind,bearing:180},100).openPercent,100);
const courtyard=plain();
paint(courtyard,roof(-5,-5,0,5,6),100);
assert.equal(simulate(courtyard,heat,100).sampleAreaM2,50);
assert.equal(simulate(courtyard,wind,100).sampleAreaM2,50);
assert.equal(simulate(courtyard,flood(.5),100).wetM2,100);
const grove=plain();
paint(grove,[...roof(-10,-10,10,10,3),...roof(-10,-10,10,10,10)],100,true);
const shade=simulate(grove,heat,100);
assert.equal(shade.treeShadeM2,100);
assert.equal(shade.shadeM2,100);
assert.equal(simulate(grove,withoutTrees(heat),100).shadeM2,0);
const screen=simulate(grove,wind,100);
assert(screen.openPercent>0 && screen.openPercent<100,"there must be room under high crowns");
assert.equal(simulate(grove,withoutTrees(wind),100).openPercent,100);
assert(Math.abs(100-screen.openPercent-screen.treeScreenPoints)<.01);
paint(grove,roof(-5,-5,5,5,6),100);
assert.equal(simulate(grove,heat,100),null);
console.log("Scenario tests passed for gaps, holes, hills, surface connections, occlusion, sun angles, roof masks and crown clearance.");

const source={field:grade,uuid:"sample",lowAhd:99.5,relief:1,evidence:{},planning:null};
const copy=unpack(JSON.parse(JSON.stringify(pack(source))));
assert.deepEqual(copy,source);
assert.deepEqual(unpack(pack({uuid:"sample"})),{uuid:"sample"});
const trees=plain();
paint(trees,roof(-2,-2,2,2,8),100);
paint(trees,[...roof(2,-5,6,5,1),...roof(2,-5,6,5,9)],100,true);
// An older height belongs to one interval only, even in a mixed canopy cell.
const {cellPin,withCanopy,parsePlanting,insideCell}=out.exports;
const mixed=plain(),spans=[];
paint(mixed,[...roof(-1,-1,1,1,1),...roof(-1,-1,1,1,5)],100,true);
paint(mixed,[...roof(-1,-1,1,1,3),...roof(-1,-1,1,1,10)],100,true,spans);
mixed.matches.push({ufi:"tree",estimatedM:10,historicalM:15,base:100,spans});
const baseline={...source,field:mixed};
const survey=withCanopy(unpack(JSON.parse(JSON.stringify(pack(baseline)))),{historicalHeights:true});
const centre=mixed.indices[44];
assert.deepEqual(survey.field.foliage.get(centre),[101,105,104.5,115]);
assert.deepEqual(mixed.foliage.get(centre),[101,105,103,110]);
assert.throws(()=>withCanopy(source,{historicalHeights:true}),/No matching/);
const example={...cellPin(mixed.frame,44),heightM:8,diameterM:6,baseM:2};
const settings={planting:JSON.stringify([example])};
const trial=withCanopy(baseline,settings);
assert.equal(trial.canopy.planted[0].cell,44);
assert.equal(trial.field.foliage,trial.retained.foliage);
assert.deepEqual(trial.field.proposed,[{col:centre%mixed.stride,row:Math.floor(centre/mixed.stride),mid:105,radius:3,halfHeight:3}]);
assert.deepEqual(trial.retained.foliage.get(centre),[101,105,103,110]);
assert.equal(trial.retained.proposed,undefined);
assert(!insideCell(groundField(origin,[box(-4.499,-5,5,5)],()=>100),0));
for (const raw of ["[true]","[]","{","[{}]",JSON.stringify(Array(9).fill(example)),
  ...[{lat:91},{diameterM:0},{baseM:8},{heightM:true},{diameterM:null},{missing:true}]
    .map(v=>JSON.stringify([{...example,...v}]))]) assert.throws(()=>parsePlanting(raw));
assert.throws(()=>withCanopy(baseline,{planting:JSON.stringify([example,example])}),/different/);
assert.throws(()=>withCanopy(baseline,{planting:JSON.stringify([{...example,lon:144}])}),/inside/);
assert.throws(()=>withCanopy({...source,field:trees},settings),/roof/);
for (const input of [heat,wind]) {
  const installed={...input,...settings};
  const {result,canopy}=evaluate(trial,installed);
  const current=evaluate(baseline,input).result;
  assert.deepEqual(canopy.impact.retainedGrid,current.grid);
  if (input.scenario==="heat") assert.equal(canopy.impact.newShadeM2,result.shadeM2-current.shadeM2);
  else assert(canopy.impact.screenedPoints>0);
  const hidden=evaluate(trial,withoutTrees(installed));
  assert.equal(hidden.canopy.impact,undefined);
  // The paired tree-only metric still describes the optional trees. The
  // visible no-tree grid must be identical before and after planting.
  assert.deepEqual(hidden.result.grid,evaluate(baseline,withoutTrees(input)).result.grid);
  for (const p of comparison(trial,input.scenario).series.points) {
    assert(input.scenario==="heat" ? p.withTrees>=p.retained : p.withTrees<=p.retained);
  }
}
for (const season of ["summer","winter"]) {
  const existing=comparison(baseline,"heat",season).duration;
  const planted=comparison(trial,"heat",season).duration;
  assert.equal(existing.newShade,undefined);
  assert(planted.meanNewHours>0);
  assert.deepEqual(planted.newShade,comparison(trial,"heat",season,false).duration.newShade);
  assert.deepEqual(planted.newShade.values,existing.directSun.values.map((v,i)=>v==null ? null : v-planted.directSun.values[i]));
  assert.equal(planted.oneHourNewM2,planted.newShade.values.filter(x=>x>=1).length);
}
const treeSource={...source,field:trees};
const restored=unpack(JSON.parse(JSON.stringify(pack(treeSource))));
for (const input of [heat,wind,flood(.3)]) {
  assert.deepEqual(evaluate(treeSource,input),evaluate(restored,input));
  const curve=compareSettings(restored,input.scenario);
  for (const {at,percent} of curve.points) {
    const result=simulate(trees,{...input,[curve.axis]:at},treeSource.lowAhd);
    assert.equal(percent,result[curve.measure]);
  }
}
for (const season of ["winter","summer"]) {
  const paired=comparison(treeSource,"heat",season,true);
  const bare=comparison(treeSource,"heat",season,false);
  const {duration,series}=paired;
  assert.equal(series.points.length,10);
  assert.equal(duration.addedShade.unit,"h");
  assert.equal(duration.directSun.values.filter(v=>v===null).length,16);
  assert.deepEqual(duration.addedShade,bare.duration.addedShade);
  assert(duration.meanAddedHours>0 && duration.threeHourM2<=84);
  assert(duration.meanSunHours<bare.duration.meanSunHours);
  assert.equal(duration.threeHourM2,duration.addedShade.values.filter(v=>v>=3).length);
  for (const [i,sun] of duration.directSun.values.entries()) {
    if (sun==null) continue;
    const gain=duration.addedShade.values[i];
    assert(gain>=0 && gain<=9 && sun+gain<=9);
    assert.equal(sun+gain,bare.duration.directSun.values[i]);
  }
  for (const {at,percent,withTrees,withoutTrees} of series.points) {
    assert.equal(withTrees,percent);
    assert(withTrees>=withoutTrees);
    assert.equal(withoutTrees,simulate(trees,{...heat,hour:at,trees:false,season},100).shadePercent);
  }
  const style={kind:"addedShade",duration};
  assert.equal(out.exports.cartography(shade,style).max,9);
  assert.equal(out.exports.label(shade,2.5,style),"2.5 h added shade");
}
const clear=comparison({...source,field:plain()},"heat").duration;
assert.equal(clear.meanSunHours,9);
assert.equal(clear.meanAddedHours,0);
const noGround=comparison({...source,unavailable:"Missing"},"heat");
assert.equal(noGround.duration,undefined);
assert(noGround.series.points.every(p=>p.percent==null));
const bearings=comparison(treeSource,"wind",undefined,false).series.points;
assert.deepEqual(bearings.map(p=>p.at),[0,45,90,135,180,225,270,315]);
for (const point of bearings) {
  assert.equal(point.withoutTrees,point.percent);
  assert(point.withTrees<=point.withoutTrees);
  assert.equal(point.withTrees,simulate(trees,{...wind,bearing:point.at},100).openPercent);
}
console.log("Verified strict lot masks, partial surroundings, paired tree shelter and nine-hour summer and winter daylight integration.");
const sequence=compareSettings(source,"flood").points.map(p=>p.percent);
assert.deepEqual(sequence,sequence.toSorted((a,b)=>a-b));
assert.equal(sequence[0],0);
assert.equal(sequence.at(-1),100);
const screenGap={...source,screenIssue:"No photos."};
assert.equal(evaluate(screenGap,wind).result,null);
assert(evaluate(screenGap,flood(.5)).result);
assert.equal(evaluate({uuid:"sample",unavailable:"Missing"},heat).unavailable,"Missing");

// The browser uses generated parameter bounds. Transport rejection tests run
// against both the real Connect handler and its GET binding in internal/property.
for (const [mode,q] of [["heat","trees=0"],["flood","hour=9"],["flood","rise=NaN"],
  ["heat","hour=23"],["wind","bearing=360"],["wind","trees=true&trees=false"],
  ["heat","season=autumn"],["heat","hour="],["flood","rise=6"]]) {
  assert.equal(readInput(new URLSearchParams(q),mode).invalid,true);
}
const input=(mode,q="")=>readInput(new URLSearchParams(q),mode).input;
assert.deepEqual(input("wind","bearing=0&trees=false&series=true"),{scenario:"wind",bearing:0,trees:false});
assert.deepEqual(input("heat"),{scenario:"heat",season:"summer",hour:15,trees:true});
assert.deepEqual(input("heat","hour=8.5&season=winter"),{scenario:"heat",season:"winter",hour:8.5,trees:true});
assert.deepEqual(input("flood","rise=0"),{scenario:"flood",rise:0});
assert.equal(propertyPath("layer","vicmap-addr-123","trees"),"/api/v1/properties/vicmap-addr-123/layers/trees");
assert.equal(propertyPath("wind","abc"),"/api/v1/properties/abc/scenarios/wind");
const p=new URLSearchParams({historicalHeights:"true",...settings});
assert.deepEqual(readInput(p,"heat").input,{...input("heat",""),historicalHeights:true,...settings});
assert(readInput(p,"flood").invalid);
assert(readInput(new URLSearchParams({planting:"oops"}),"wind").invalid);
console.log("Generated links, browser packets, historical heights, added shade and wind comparisons passed.");
