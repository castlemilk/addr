// Reproducible site design checks. Synthetic metre frame and tiny terrain,
// independent of imagery, servers and network access. Only optional district checks use
// the opt-in local utility file, for a cross-check against its spatial index.
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { closeSync, copyFileSync, mkdirSync, openSync, mkdtempSync, renameSync, rmSync, writeFileSync, writeSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { buildSync } from "esbuild";
import { testRainfall } from "./test-rainfall.mjs";

const modules = ["../sites/controls","geometry","layers","planning","constraints","offsets","section","shadow","runoff","draft","scene","render","utilities","utility-fields","service-levels","sewer-search","utility-search","water","water-search","water-export","community","example","observations","cells","rainfall","rain-reader"];
const built = buildSync({
  stdin:{contents:modules.map(name=>'export * from "./src/lib/design/'+name+'"').join("\n"),resolveDir:process.cwd()},
  platform:"node",format:"cjs",bundle:true,write:false,
});
const out = {exports:{}};
const values = new Map();
const storage = {getItem:key=>values.get(key)??null,setItem:(k,v)=>values.set(k,v),removeItem:key=>values.delete(key),
  get length(){return values.size;}, key:i=>[...values.keys()][i]??null};
new Function("module","exports","require","localStorage",built.outputFiles[0].text)(out,out.exports,createRequire(import.meta.url),storage);
const {planArea,checkSketch,requestedSetbacks,readPlanning,groundSection,proposalShadow,siteFrame,footprint,roofOutlet,snapOutlet,screenProposal,relation,clipRoutes,readPaths,prepareSurface,addedCover,runEvent,
  rainReport,landscape,home,projection,fitSketch,decodeDraft,designUrl,designQuery,draftKeys,earlierDrafts,readDraft,storeDraft,exampleSketch} = out.exports;
const close = (a,b) => assert.ok(Math.abs(a-b)<1e-6,`${a} differs from ${b}`);
const rect = (x,y,w,h) => [[x,y],[x+w,y],[x+w,y+h],[x,y+h]];
const polygon = (...rings) => ({type:"Polygon",coordinates:rings.map(r=>[...r,r[0]])});
const outer = rect(0,0,10,10), courtyard = rect(4,4,2,2);
const frame = siteFrame({
  release:{metresLon:1,metresLat:1},
  site:{lot:polygon(outer,courtyard),addresses:[{lon:0,lat:0}],lotM2:96,footprintM2:4,planningM2:0,studyM2:null,
    layers:[{kind:"footprint",geometry:polygon(rect(1,1,2,2))}]},
});
const parsed = p=>footprint(frame,JSON.stringify(p));
const near = paths=>relation(paths,frame.lots);
const absent = readPlanning({site:frame.site,release:{}},"no-planning-file.sqlite");
const controls = [
  {code:"A",geometry:polygon(rect(0,0,4,10))},
  {code:"B",geometry:polygon(rect(2,0,5,10),rect(4,4,2,2))},
  {code:"C",geometry:polygon(rect(0,0,10,10),courtyard)},
];
const plan = {...absent,available:true,version:"v",controls,streetEdges:[
  {geometry:{type:"LineString",coordinates:[[0,0],[10,0]]}},
  {geometry:{type:"LineString",coordinates:[[10,0],[10,10]]}},
]};
// An atomically replaced or stale planning database must invalidate the lookup.
// A damaged site row should never be returned on the strength of the search index.
{
  const {planningDigest:hash,planningIndex}=out.exports;
  const dir=mkdtempSync(join(tmpdir(),"addr-constraints-"));
  const file=join(dir,"test.sqlite");
  const release={register:"r",streets:"s",planning:"p"};
  const assessment={site:{key:"one"},release};
  const stderr=console.error,problems=[];
  const replace=(damage="")=>{
    const db=new DatabaseSync(file+".new");
    try {
      db.exec("CREATE TABLE site (key TEXT, result TEXT, digest TEXT); CREATE TABLE metadata (key TEXT, value TEXT)");
      const coverage=JSON.stringify({A:{name:"Example",layer:"plan_zone",matches:[["one",40,100*40/96,controls[0].geometry,["ufi"]]]}});
      const result=JSON.stringify({...absent,controls});
      const raw=JSON.stringify({...release,version:"v",mappedSites:1,sources:[],credit:"",coverageDigest:hash(coverage)});
      db.prepare("INSERT INTO site VALUES (?,?,?)").run("one",damage==="detail"?"{}":result,hash("vone"+result));
      const put=db.prepare("INSERT INTO metadata VALUES (?,?)");
      put.run("release",raw);
      put.run("releaseDigest",JSON.stringify(hash(damage==="manifest"?"wrong":raw)));
      put.run("coverage",damage==="search"?"{}":coverage);
    } finally { db.close(); }
    renameSync(file+".new",file);
  };
  try {
    console.error=msg=>problems.push(msg);
    replace();
    assert.equal(readPlanning(assessment,file).available,true);
    const {match}=planningIndex(release,file).codes.get("A").get("one");
    assert.equal(match.areaM2,40);
    assert.deepEqual(match.repairedSourceIds,["ufi"]);
    const changed={...release,streets:"another"};
    assert.equal(readPlanning({...assessment,release:changed},file).available,false);
    assert.equal(planningIndex(changed,file),undefined);
    replace("search");
    assert.equal(planningIndex(release,file),undefined);
    assert.equal(readPlanning(assessment,file).available,true);
    replace("detail");
    assert.equal(readPlanning(assessment,file).available,false);
    assert.equal(planningIndex(release,file).info.options[0].sites,1);
    replace("manifest");
    assert.equal(readPlanning(assessment,file).available,false);
    assert.equal(planningIndex(release,file),undefined);
    assert.equal(problems.length,4);
    replace();
    assert.equal(planningIndex(release,file).info.version,readPlanning(assessment,file).version);
  } finally {
    console.error=stderr;
    rmSync(dir,{recursive:true,force:true});
  }
}
const {calculate,fit,measureSite} = await out.exports.loadOffsets();
const checked = (q,points=[],evidence=plan,f=frame) => checkSketch(f,evidence,planArea(f,evidence,requestedSetbacks(evidence,q),calculate),points);
assert.equal(absent.available,false);
close(checked({},[],absent).envelope.remainingM2,96);
assert.throws(()=>requestedSetbacks(absent,{streetSetbackM:5}),/street edge/);
assert.throws(()=>requestedSetbacks(absent,{avoidCodes:"A"}),/mapped/);
assert.throws(()=>requestedSetbacks(plan,{planningVersion:"other"}),/release/);
assert.throws(()=>requestedSetbacks(plan,{avoidCodes:"A,A"}),/once/);
assert.throws(()=>requestedSetbacks(plan,{avoidCodes:"UNKNOWN"}),/mapped/);
const setback = checked({setbackM:1},rect(.5,1,2,2));
const fitIn = frame.project(setback.envelope.remaining);
const moved = fit(fitIn,rect(.5,1,2,2));
assert.ok(moved && moved[0][0]>1 && moved[0][0]<1.001);
close(checked({setbackM:1},moved).envelope.proposalOutsideM2,0);
close(moved[1][0]-moved[0][0],2);
assert.equal(fit(fitIn,rect(0,0,10,10)),undefined);
const acrossHole = rect(2,4.5,6,1);
const above = fit(frame.lots,acrossHole);
assert.ok(above && Math.abs(above[0][1]-4.5)>=1.5);
close(checked({},above).envelope.proposalOutsideM2,0);
assert.ok(Math.abs(setback.envelope.remainingM2-(64-12-Math.PI))<.001);
close(setback.envelope.nearestEdgeM,.5);
close(setback.envelope.nearestStreetM,1);
close(setback.envelope.proposalOutsideM2,1);
assert.equal(setback.envelope.remaining.coordinates.length,2);
assert.equal(setback.planning.controls[0].proposalM2,4);
close(checked({streetSetbackM:2}).envelope.remainingM2,60);
close(checked({streetSetbackM:1,setbackM:1}).envelope.remainingM2,setback.envelope.remainingM2);
const combined = checked({avoidCodes:"B,A"},rect(6,2,2,2));
close(combined.envelope.remainingM2,30);
close(combined.envelope.avoidedAreaM2,66);
close(combined.envelope.proposalOutsideM2,2);
close(combined.planning.controls[1].proposalM2,2);
const empty = checked({avoidCodes:"C,B,A",setbackM:1},rect(1,1,2,2));
assert.equal(empty.envelope.remaining,undefined);
close(empty.envelope.remainingM2,0);
close(empty.envelope.proposalOutsideM2,4);
close(empty.envelope.setbackAreaM2+empty.envelope.avoidedAreaM2,96);
assert.equal(checked({setbackM:25}).envelope.proposalOutsideM2,null);
const detached = siteFrame({release:{metresLon:1,metresLat:1},site:{...frame.site,lotM2:200,
  lot:{type:"MultiPolygon",coordinates:[polygon(outer).coordinates,polygon(rect(15,0,10,10).reverse()).coordinates]}}});
const two = checked({setbackM:1},[],absent,detached);
assert.equal(two.envelope.remaining.type,"MultiPolygon");
// A channel inside a courtyard is off the lot. Edge touches have zero
// distance, disjoint pieces count, and the display window clips geometry
// without changing the measured distance.
{
  const {shapeArea,siteWater}=out.exports;
  const lot=[...frame.lots,detached.lots[1]];
  const regions=[[[rect(-1,-1,6,12)]],[[rect(5,-1,21,12)]]];
  const features=[
    {type:"LineString",coordinates:[[5,4.8],[5,5.2]]},
    polygon(rect(25,0,5,4)),
    polygon(rect(26,0,2,2)),
    polygon(rect(27.001,0,1,1)),
  ];
  const window=[rect(-2,-2,29,14)];
  const {portions,assets}=measureSite(lot,regions,features,window,2,true);
  assert.deepEqual(portions.map(shapeArea),[48,148]);
  close(assets[0].distanceM,.8);
  assert.deepEqual(assets.slice(1).map(a=>a?.distanceM),[0,1,undefined]);
  assert.equal(assets[1].endpoints,undefined);
  assert(assets[0].endpoints[0][1]===4 || assets[0].endpoints[0][1]===6);
  assert.equal(assets[2].endpoints[0][0],25,"nearest lot piece");
  assert.equal(assets[2].endpoints[1][0],26,"measured before clipping");
  assert.equal(shapeArea(assets[1].outline),8);
  assert.equal(shapeArea(assets[2].outline),2);
  // The courtyard is excluded from both polygons. Their intersection
  // (20 - 4) counts once. An edge touch and a point contribute no area.
  const mapped=[polygon(rect(0,0,6,10)),polygon(rect(4,0,6,10)),polygon(rect(10,0,2,2)),
    {type:"Point",coordinates:[1,1]},polygon(rect(4.5,4.5,1,1))];
  for (const detail of [true,false]) {
    const {assets:nearby,combined}=measureSite(frame.lots,[],mapped,window,2,detail,{coverage:true});
    assert.deepEqual(nearby.map(a=>a.distanceM),[0,0,0,0,.5]);
    assert.deepEqual(nearby.map(a=>a.overlap && shapeArea(a.overlap)),[56,56,0,undefined,0]);
    assert.equal(shapeArea(combined),96);
    assert.equal(combined[0].length,2);
  }
  const compact=measureSite(lot,regions,features,window,2,false);
  assert.deepEqual(compact.portions,portions);
  assert.deepEqual(compact.assets.map(a=>a?.distanceM),assets.map(a=>a?.distanceM));
  assert.ok(compact.assets.every(a=>!a?.outline.length && !a?.endpoints));
  const unavailable=await siteWater({site:frame.site,release:{},uuid:"missing"},false,true);
  assert.ok(!unavailable.available && !unavailable.nearby.length && !unavailable.catchments.length);
}
close(two.envelope.remainingM2,128);
assert.equal(two.envelope.nearestStreetM,null);
close(near([[[-1,5],[11,5]]]).insideM,8);
close(near([[[-1,4],[11,4]]]).insideM,8);
close(near([[[1,1],[9,1]],[[1,2],[9,2]]]).insideM,16);
close(near([[[5,5]]]).distanceM,1);
assert.equal(near([[[5,5]]]).relation,"nearby");
assert.equal(near([[[-1,0],[11,0]]]).relation,"boundary");
assert.equal(near([[[-1,1],[1,-1]]]).relation,"boundary");
assert.equal(near([[[5,6]]]).relation,"boundary");
assert.equal(near([[[0,7],[0,10],[10,10]]]).insideM,0);
assert.equal(near([[[2,2]]]).insideM,null);
assert.equal(near([[[1,1]]]).relation,"inside");
assert.deepEqual(clipRoutes([[[-1,1],[2,1],[2,2],[-1,2]]],{west:0,south:0,east:1,north:3}).map(a=>a.coordinates),
  [[[0,1],[1,1]],[[1,2],[0,2]]]);
for (const p of [rect(-1,0,2,2),rect(2,2,6,6),rect(1,5,8,2),[[0,0],[8,8],[8,0],[0,8]],[[1,1],[2,2],[3,3]]]) {
  assert.throws(()=>parsed(p));
}
const utility = {records:[{layer:"drain",sourceId:"a",relation:"inside",group:"drain",
  paths:[{type:"LineString",coordinates:[[-1,2],[11,2]]}]},
  {layer:"mark",sourceId:"b",relation:"inside",group:"water",paths:[{type:"Point",coordinates:[3,1]}]}]};
const proposal = parsed(rect(2,1,5,2));
const impact = screenProposal(frame,utility,proposal);
const observed = {...utility.records[0],layer:"osm_drains",group:"osmDrains"};
assert.deepEqual(screenProposal(frame,{...utility,observations:[observed]},proposal),impact);
assert.deepEqual(screenProposal(frame,{records:[],observations:[observed]},proposal).contacts,[]);
close(impact.areaM2,10);
close(impact.buildingM2,2);
close(impact.newCoverM2,8);
assert.equal(impact.planningM2,0);
assert.equal(impact.studyM2,null);
assert.equal(impact.contacts[0].insideM,5);
assert.equal(impact.contacts[1].relation,"boundary");
const same = screenProposal(frame,utility,parsed(rect(1,1,2,2)));
close(same.newCoverM2,0);
const grid = fn=>({origin:{lon:0,lat:0},cols:12,rows:12,step:1,unit:"m",west:-1,north:11,
  values:Array.from({length:144},(_,i)=>fn(i%12,Math.floor(i/12)))});
const slope = grid(x=>40-x/4);
const surface = prepareSurface(frame,slope);
assert.equal(surface.cells.length,96);
const cellRelease = {metresLon:2,metresLat:4,elevation:"test",credit:"Sample."};
const {designCells,cellFeatures} = out.exports;
const event = {rainMm:30,lossMm:10,storageL:180};
await testRainfall(out.exports,frame,event,impact);
const existing = runEvent(frame,surface,event);
const extra = addedCover(surface,proposal);
close(extra.reduce((a,b)=>a+b,0),8);
const proposed = runEvent(frame,surface,event,impact,extra);
const rain = rainReport(frame,event,existing,proposed);
close(rain.grossL,2880);
close(rain.existing.runoffL,1960);
close(rain.existing.edgeL,1960);
close(rain.proposed.capturedL,180);
close(rain.changeL,-100);
close(rain.proposed.groundLossL,840);
close(rain.proposed.runoffL,1860);
close(rain.proposed.remainingL,0);
assert.ok(existing.flow.east.some(n=>n>0));
assert.ok(!existing.flow.east.some(n=>n<0));
{
  const {flowArrows,flowLayers}=out.exports;
  assert.deepEqual(flowLayers(surface,existing.flow),["flowArrows","mainExits"]);
  assert.deepEqual(flowLayers(undefined,existing.flow),[]);
  const dry=runEvent(frame,surface,{...event,rainMm:0}).flow;
  assert.deepEqual(flowLayers(surface,dry),[]);
  // A small isolated source falls between the regular display grid points.
  const {i,area}=surface.cells[0];
  dry.east[i]=3;
  dry.water[i]=.5*area;
  assert.deepEqual(flowLayers(surface,dry),["flowArrows","surfaceWater"]);
  assert.deepEqual([...flowArrows(surface,dry,4).arrows].map(a=>a.i),[i]);
  assert.deepEqual([...flowArrows(surface,dry,1).arrows].map(a=>a.i),[i]);
}
// The position follows the drawn perimeter, including the closing segment.
assert.equal(roofOutlet(proposal),undefined);
assert.deepEqual(roofOutlet(proposal,100).point,proposal[0]);
assert.deepEqual(roofOutlet(proposal,50).point,proposal[2]);
for (const percent of [0,15.5,37.7,50,81,99.9]) {
  const outlet = roofOutlet(proposal,percent);
  close(snapOutlet(proposal,outlet.point),percent);
  const moved = roofOutlet(proposal.map(([x,y])=>[x+20,y-7]),percent);
  close(moved.point[0]-outlet.point[0],20);
  close(moved.point[1]-outlet.point[1],-7);
}
// Of a 10 m² proposal, 2 m² overlap the existing building. Only the
// remaining 8 m² feed the tank or land at the chosen perimeter point.
const outlet = roofOutlet(proposal,0);
const withOutlet = runEvent(frame,surface,event,impact,extra,outlet);
close(withOutlet.outlet.releasedL,60);
assert.ok(withOutlet.outlet.routed);
close(withOutlet.balance.runoffL,proposed.balance.runoffL);
assert.notDeepEqual(withOutlet.flow.east,proposed.flow.east);
assert.notDeepEqual(withOutlet.flow.east,runEvent(frame,surface,event,impact,extra,roofOutlet(proposal,50)).flow.east);
const noGrid = runEvent(frame,undefined,event,impact,undefined,outlet);
assert.equal(noGrid.outlet.routed,false);
close(noGrid.outlet.releasedL,60);
assert.equal(noGrid.balance.edgeL,null);
const bowl = grid((x,y)=>x===0||y===0||x===11||y===11||(x>=5&&x<=6&&y>=5&&y<=6) ? 1 : 0);
const trapped = runEvent(frame,prepareSurface(frame,bowl),event);
close(trapped.balance.edgeL,0);
close(trapped.balance.remainingL,1960);
const spill = runEvent(frame,prepareSurface(frame,{...bowl,values:bowl.values.map(z=>z*.005)}),event);
assert.ok(spill.balance.edgeL>0 && spill.balance.remainingL>0);
for (const rainMm of [0,1,30,1000]) for (const lossMm of [0,10,1000]) for (const storageL of [0,350,1e6]) {
  const sample = runEvent(frame,surface,{rainMm,lossMm,storageL},impact,extra).balance;
  close(sample.capturedL,Math.min(8*rainMm,storageL));
  close(sample.capturedL+sample.edgeL+sample.remainingL+sample.groundLossL,96*rainMm);
  assert.ok(sample.runoffL>=0 && sample.remainingL>=0);
  const routed = runEvent(frame,surface,{rainMm,lossMm,storageL},impact,extra,outlet);
  close(routed.outlet.releasedL,Math.max(0,8*rainMm-storageL));
  close(routed.balance.edgeL+routed.balance.remainingL,sample.runoffL);
  close(routed.balance.runoffL,sample.runoffL);
}

// Ground storage applies only to exposed ground and replaces the ordinary
// loss. The 27 m² patch overlaps 4 m² of buildings and 10 m² of sketch,
// including the same 2 m² under both roofs.
{
  const {prepareGround} = out.exports;
  const area = prepareGround(frame,surface,rect(.5,.5,9,3),proposal,calculate);
  close(area.drawnM2,27);
  close(area.appliedM2,15);
  close(area.byCell.reduce((a,b)=>a+b,0),15);
  const patch = {...area,type:"garden",retentionMm:40};
  const applied = runEvent(frame,surface,event,impact,extra,outlet,patch);
  const detail = rainReport(frame,event,existing,applied,patch,true);
  assert.equal(detail.surface.applied.type,"Polygon");
  close(detail.surface.retainedL,450);
  close(detail.surface.excessL,0);
  close(detail.surface.capacityL,600);
  close(detail.surface.changeL,-300);
  close(detail.proposed.groundLossL,1140);
  close(detail.proposed.runoffL,1560);
  close(detail.proposed.capturedL,180);
  close(applied.outlet.releasedL,60);
  close(detail.proposed.edgeL+detail.proposed.remainingL,1560);
  const cells = designCells(cellRelease,surface,existing,applied,{sun:{shadowM2:null}},extra);
  assert.equal(cells.shadow,undefined);
  assert.equal(cells.areaM2.length,144);
  close(cells.areaM2.reduce((a,b)=>a+b),frame.site.lotM2);
  for (const mode of ["existing","proposed"]) {
    const map = cells[mode];
    for (const field of Object.values(map)) {
      assert.equal(field.length,cells.areaM2.length);
      assert.ok(field.every((n,i)=>Number.isFinite(n) && (cells.areaM2[i]>0 || n===0)));
    }
    close(map.leavingL.reduce((a,b)=>a+b),detail[mode].edgeL);
    close(map.remainingL.reduce((a,b)=>a+b),detail[mode].remainingL);
  }
  const decoded = cellFeatures(cells,1,{snapshot:"release"});
  assert.equal(decoded.features.length,96);
  assert.equal(decoded.features[0].id,13);
  assert.deepEqual(decoded.features[0].geometry.coordinates,[.25,9.5/4]);
  assert.ok(!decoded.features.some(f=>f.id===5*12+5),"Courtyard is outside the lot");
  assert.ok(decoded.features.every(f=>f.properties.proposedEast===applied.flow.east[f.id]));
  assert.ok(!("shade" in decoded.features[0].properties));
  const volume = runEvent(frame,undefined,event,impact,undefined,undefined,patch);
  close(volume.balance.runoffL,1560);
  assert.equal(volume.balance.edgeL,null);
  const covered = prepareGround(frame,surface,proposal,proposal,calculate);
  close(covered.appliedM2,0);
  assert.deepEqual(runEvent(frame,surface,event,impact,extra,outlet,{...patch,...covered}),withOutlet);
  const garden = {...patch,...prepareGround(frame,surface,rect(7,1,2,3),[],calculate)};
  const rotated = [[7.0101004,2],[8.5101004,2.0000112],[8.33,3.9191841],[7.98,3.93]];
  const isolated = prepareGround(frame,surface,rotated,proposal,calculate);
  assert.equal(isolated.appliedM2,isolated.drawnM2,"An unrelated roof must not trim a clear patch");
  const paving = {...garden,type:"paving",retentionMm:0};
  const unknown = {...frame,site:{...frame.site,footprintM2:null}};
  const unsupported = {...garden,...prepareGround(unknown,undefined,rect(7,1,2,3),[],calculate)};
  assert.equal(rainReport(unknown,event,undefined,undefined,unsupported).surface.retainedL,null);
  for (const change of [garden,paving]) for (const depth of [0,9,20,40,41,1000]) {
    const input = {...event,rainMm:depth};
    const before = runEvent(frame,surface,input);
    const after = runEvent(frame,surface,input,undefined,undefined,undefined,change);
    const result = rainReport(frame,input,before,after,change);
    close(result.surface.excessL,6*Math.max(0,depth-change.retentionMm));
    close(result.changeL,6*(Math.min(depth,10)-Math.min(depth,change.retentionMm)));
    close(result.proposed.edgeL+result.proposed.remainingL,result.proposed.runoffL);
    assert.equal(result.surface.applied,undefined);
  }
  // With no buildings and the entire lot treated, the first excess litre
  // may reach the terrain only once storage is full.
  const clear = siteFrame({release:{metresLon:1,metresLat:1},
    site:{lot:polygon(outer),addresses:[{lon:0,lat:0}],layers:[],lotM2:100,footprintM2:0}});
  const ground = prepareSurface(clear,slope);
  const full = {...garden,...prepareGround(clear,ground,outer,[],calculate)};
  for (const rainMm of [0,39,40,40.01,42]) {
    const run = runEvent(clear,ground,{...event,rainMm},undefined,undefined,undefined,full);
    close(run.flow.edgeL+run.flow.remainingL,100*Math.max(0,rainMm-40));
    assert.equal(run.flow.east.some(n=>n!==0),rainMm>40);
  }
}
const incomplete = grid(()=>10);
incomplete.values[1] = null;
assert.equal(prepareSurface(frame,incomplete),undefined);
assert.equal(runEvent(frame,undefined,event).balance.edgeL,null);
assert.equal(runEvent({...frame,site:{...frame.site,footprintM2:null}},surface,event),undefined);
const sun = {hour:15,heightM:3,season:"winter"};
const addresses = [{uuid:"district-A",local:{uuid:"test-uuid"}},{uuid:"unit-B"}];
const article = {uuid:"test-uuid",snapshot:"aaa",rain:event,sun,assessment:{site:{addresses}}};
const stored = JSON.stringify({polygon:JSON.stringify(proposal),event,sun});
assert.deepEqual(decodeDraft(article,frame,stored),{points:proposal,event,sun});
const bottomCorner = JSON.stringify({...JSON.parse(stored),outletPercent:0});
const restored = decodeDraft(article,frame,bottomCorner);
assert.equal(restored.outletPercent,0);
assert.equal(designQuery("release",restored,JSON.stringify(proposal)).outletPercent,0);
assert.ok(!("outletPercent" in designQuery("release",restored)));
assert.equal(decodeDraft(article,frame,bottomCorner.replace('"outletPercent":0','"outletPercent":125')).outletPercent,undefined);
const melbourne = {...frame,origin:{lon:145.3,lat:-37.8}};
const flat = grid(()=>20), basin = prepareSurface(melbourne,flat);
const cast = settings=>proposalShadow(melbourne,flat,basin,proposal,extra,settings).sun;
close(cast(sun).topAhd,23);
assert.ok(cast(sun).altitude<cast({...sun,season:"summer"}).altitude);
assert.ok(cast(sun).shadowM2>0 && cast(sun).shadowM2>=cast({...sun,heightM:1}).shadowM2);
assert.equal(proposalShadow(melbourne,undefined,undefined,proposal,undefined,sun).sun.shadowM2,null);
// Independently intersect a rectangular prism on flat ground by clipping a
// ray against its east/west and north/south limits. Check actual shaded cells,
// including clipped shadows at low sun angles, not just a monotonic area.
const terrace = {...siteFrame({
  release:{metresLon:1,metresLat:1},
  site:{lot:polygon(rect(0,0,40,40)),addresses:[{lon:0,lat:0}],lotM2:1600,footprintM2:0,layers:[]},
}),origin:melbourne.origin};
const level = {...flat,cols:42,rows:42,north:41,values:Array(42*42).fill(20)};
const plot = prepareSurface(terrace,level), block = rect(17,18,6,4);
const fresh = addedCover(plot,block);
for (const season of ["winter","summer"]) for (let hour=9;hour<=16;hour++) {
  const sample = proposalShadow(terrace,level,plot,block,fresh,{season,hour,heightM:3});
  const az = sample.sun.azimuth*Math.PI/180;
  const reach = 3/Math.tan(sample.sun.altitude*Math.PI/180);
  const dx = Math.sin(az)*reach, dy = Math.cos(az)*reach;
  const expected = [];
  for (let row=0;row<40;row++) for (let col=0;col<40;col++) {
    const x = col+.5, y = 39.5-row;
    if (x>17 && x<23 && y>18 && y<22) continue;
    const t0 = (17-x)/dx, t1 = (23-x)/dx, t2 = (18-y)/dy, t3 = (22-y)/dy;
    if (Math.max(0,Math.min(t0,t1),Math.min(t2,t3))<=Math.min(1,Math.max(t0,t1),Math.max(t2,t3))) {
      expected.push((row+1)*42+col+1);
    }
  }
  assert.deepEqual(sample.mask,expected,season+" "+hour+" direction or extent");
  close(sample.sun.shadowM2,expected.length);
  // A sunlit centre adds one square metre here. A centre blocked by
  // both a crown and a building belongs to B, never to both buckets.
  const compare = (cells,tag=hour)=>proposalShadow(terrace,level,plot,block,fresh,
    {season,hour,heightM:3},{samples:[{season,hour:tag,cells}]}).sun.impact;
  const full = code=>code.repeat(level.values.length);
  assert.deepEqual(compare(full("T")),{addedM2:0,overlapM2:expected.length,treeM2:expected.length});
  assert.deepEqual(compare(full("B")),{addedM2:0,overlapM2:expected.length,treeM2:0});
  assert.deepEqual(compare(full("S")),{addedM2:expected.length,overlapM2:0,treeM2:0});
  assert.equal(compare(full("-")),undefined);
  assert.equal(compare(full("S"),hour+1),undefined);
  assert.equal(compare("S"),undefined);
  const mixed = Array.from(full("S"),(_,i)=>"SBT"[i%3]).join("");
  const split = proposalShadow(terrace,level,plot,block,fresh,{season,hour,heightM:3},
    {samples:[{season,hour,cells:mixed}]});
  for (const model of [sample,split]) {
    const {shadow} = designCells(cellRelease,plot,undefined,undefined,model,fresh);
    assert.equal(shadow.classes.length,level.values.length);
    assert.deepEqual(shadow.shadedM2.flatMap((a,i)=>a>0?[i]:[]),expected);
    close(shadow.shadedM2.reduce((a,b)=>a+b),model.sun.shadowM2);
    for (const [i,a] of shadow.shadedM2.entries()) {
      assert.equal(shadow.classes[i],!a ? "-" : model===sample ? "?" : "NBT"[i%3]);
    }
  }
  const tree = expected.filter(i=>i%3===2).length;
  const clear = expected.filter(i=>i%3===0).length;
  assert.deepEqual(compare(mixed),{addedM2:clear,overlapM2:expected.length-clear,treeM2:tree});
  // Independent Astral 3.2 reference at 27 Cambridge Road, 15th of
  // January and July 2026, Australia/Melbourne, refraction disabled.
  const reference = {summer:{9:[94.14,30.63],15:[303.52,64.09],16:[286.10,53.30]},
    winter:{9:[48.21,13.63],15:[321.54,20.37],16:[309.83,12.09]}}[season][hour];
  if (reference) {
    const cambridge = {...terrace,origin:{lon:145.312523926649,lat:-37.7904292680037}};
    const position = proposalShadow(cambridge,level,plot,block,fresh,{season,hour,heightM:3}).sun;
    assert.ok(Math.abs(position.azimuth-reference[0])<.65 && Math.abs(position.altitude-reference[1])<.25);
  }
  const meanColumn = expected.reduce((sum,i)=>sum+i%42,0)/expected.length;
  if (hour===9) assert.ok(meanColumn<20.5,"Morning shade belongs to the west");
  if (hour===16) assert.ok(meanColumn>20.5,"Afternoon shade belongs to the east");
}
const district = {...article,uuid:"district-A"}, unit = {...article,uuid:"unit-B"};
assert.deepEqual(draftKeys(article),draftKeys(district));
assert.notEqual(draftKeys(article)[0],draftKeys({...article,snapshot:"bbb"})[0]);
assert.notEqual(draftKeys(article)[0],draftKeys(unit)[0]);
// Supply isolated storage to the bundled client, leaving Node's native
// localStorage and the user's browser untouched.
// Recover a draft across releases only by verified address. Reading never migrates it.
const older={...district,snapshot:"3".repeat(24)};
values.set(draftKeys(older)[1],stored);
values.set(draftKeys({...older,snapshot:"1".repeat(24)})[0],"bad");
values.set(draftKeys({...older,snapshot:"2".repeat(24)})[0],JSON.stringify({...JSON.parse(stored),
  polygon:"[[4,5],[4,5],[4,5]]"}));
assert.deepEqual(readDraft(district,frame).points,[]);
assert.deepEqual(earlierDrafts(unit,frame),[]);
assert.deepEqual(earlierDrafts(older,frame),[]);
const prior=earlierDrafts(article,frame);
assert.equal(prior.length,1);
assert.equal(prior[0].release,older.snapshot);
assert.deepEqual(prior[0].draft.points,proposal);
assert.equal(values.size,3);
assert.ok(storeDraft(article,frame,prior[0].draft));
assert.equal(values.get(draftKeys(older)[1]),stored);
assert.deepEqual(readDraft(district,frame).points,proposal);
values.clear();
values.set(draftKeys(article)[1],stored);
assert.deepEqual(readDraft(article,frame).points,proposal);
assert.deepEqual(readDraft(unit,frame).points,[]);
assert.ok(storeDraft(district,frame,restored));
assert.equal(readDraft(article,frame).outletPercent,0);
assert.equal(values.size,2);
assert.ok(storeDraft(article,frame,{...restored,points:[]}));
assert.equal(readDraft(district,frame).points.length,0);
const patchOnly = {points:[],ground:{points:proposal,type:"paving",retentionMm:0},event,sun};
assert.ok(storeDraft(article,frame,patchOnly));
assert.deepEqual(readDraft(district,frame),patchOnly);
assert.equal(readDraft(unit,frame).ground,undefined);
const savedPatch = JSON.parse(values.get(draftKeys(district)[0]));
const savedBoth = {...JSON.parse(bottomCorner),...savedPatch};
assert.deepEqual(decodeDraft(article,frame,JSON.stringify(savedBoth)),{...restored,ground:patchOnly.ground});
for (const bad of [{surfacePolygon:"[]"}, {surfaceType:"other"}, {surfaceRetentionMm:null}, {surfaceRetentionMm:1001}]) {
  assert.deepEqual(decodeDraft(article,frame,JSON.stringify({...savedBoth,...bad})),restored);
}
assert.deepEqual(decodeDraft(article,frame,JSON.stringify({...savedBoth,polygon:"[]"})),patchOnly);
assert.deepEqual(designQuery("release",patchOnly,undefined,undefined,savedPatch.surfacePolygon),
  {...event,...sun,snapshot:"release",surfacePolygon:savedPatch.surfacePolygon,surfaceRetentionMm:0,surfaceType:"paving"});
const planned = {...article,planning:plan}, setbacks = {setbackM:1,streetSetbackM:3,avoidCodes:["A","C"]};
assert.ok(storeDraft(planned,frame,{...restored,setbacks,points:[]}));
assert.deepEqual(readDraft(planned,frame).setbacks,setbacks);
const outdated = readDraft({...planned,planning:{...plan,version:"new"}},frame);
assert.equal(outdated.setbacks,undefined);
assert.equal(outdated.staleSetbacks,true);
assert.ok(storeDraft(planned,frame,{...restored,setbacks}));
assert.deepEqual(readDraft({...planned,planning:{...plan,version:"new"}},frame).points,proposal);
const withPlan = designQuery("release",readDraft(planned,frame),undefined,"v");
assert.equal(withPlan.avoidCodes,"A,C");
assert.equal(withPlan.streetSetbackM,3);
assert.equal(withPlan.planningVersion,"v");
assert.ok(storeDraft(planned,frame,{...restored,points:[]}));
assert.equal(readDraft(planned,frame).setbacks,undefined);
assert.equal(values.size,0);
for (const value of ["not-json","[]",stored.replace("30","-3"),stored.replace("2,1","-5,0")]) {
  assert.deepEqual(decodeDraft(article,frame,value).points,[]);
}
assert.equal(designUrl("28374"),"/api/v1/properties/28374/design?detail=true");
assert.deepEqual(designQuery("release",{event,sun},JSON.stringify(proposal)),{...event,...sun,snapshot:"release",polygon:JSON.stringify(proposal)});
const model = landscape(frame,slope);
{
  const {checkPlan,nearestReference,observationReference,readObservation,writeObservation} = out.exports;
  const observationDistance = (point,paths)=>nearestReference(point,paths)?.distanceM;
  const outlet = {outlet:[5,4]};
  const line = {record:{layer:"drain",sourceId:"crossing",paths:[{type:"LineString",coordinates:[[1,3],[9,3]]}]},
    source:{sha256:"a".repeat(64)}};
  const reference = observationReference(article,model,line);
  assert.equal(observationReference(district,model,line).key,reference.key);
  assert.notEqual(observationReference(unit,model,line).key,reference.key);
  const before = observationReference(article,model,outlet);
  assert.notEqual(before.key,reference.key);
  assert.notEqual(before.basis,observationReference(article,model,{outlet:[6,4]}).basis);
  assert.notEqual(reference.basis,observationReference(article,model,{...line,source:{sha256:"b".repeat(64)}}).basis);
  const plan = checkPlan(model,reference.paths);
  for (const point of [[7,2],[2,9],[.7,4]]) {
    const image = plan.imagePoint(point);
    assert.ok(image.every(v=>v>0 && v<1));
    plan.worldPoint(image).forEach((v,i)=>close(v,point[i]));
  }
  assert.ok(plan.imagePoint([2,9])[1]<plan.imagePoint([2,3])[1],"North must be at the top");
  assert.deepEqual(nearestReference([5,4],reference.paths),{position:[5,3],distanceM:1});
  close(observationDistance([12,7],reference.paths),5);
  close(observationDistance([2,8],before.paths),5);
  close(observationDistance([2,8],[[[0,7],[0,7]],[[2,9]]]),1);
  assert.equal(observationDistance([2,8],[]),undefined);
  const entry = {point:[5,4],distanceM:1,note:"Isolated fixture",basis:reference.basis,savedAt:new Date().toISOString()};
  assert.equal(writeObservation(reference.key,null,entry),"");
  const saved = readObservation(reference.key);
  assert.deepEqual(saved.value,entry);
  assert.equal(readObservation(before.key).value,undefined);
  assert.match(writeObservation(reference.key,null),/Another tab/);
  assert.deepEqual(readObservation(reference.key),saved);
  assert.equal(writeObservation(reference.key,saved.raw),"");
  for (const invalid of ["bad",JSON.stringify({...entry,point:[181,4]}),JSON.stringify({...entry,distanceM:null})]) {
    values.set(reference.key,invalid);
    assert.ok(readObservation(reference.key).error);
    assert.equal(values.get(reference.key),invalid);
  }
  values.delete(reference.key);
  assert.equal(values.size,0);
}
const pole = {sourceId:"node/1",group:"osmPoles"};
const wire = {sourceId:"way/1",group:"osmPower"};
const hitTargets = [{record:pole,points:[[5,4]]},{record:wire,points:[[0,4],[60,4]]}];
assert.equal(out.exports.pickRecord(hitTargets,[5,4]),pole);
assert.equal(out.exports.pickRecord(hitTargets,[31,7]),wire);
assert.equal(out.exports.pickRecord(hitTargets,[30,17]),undefined);
const anchor = out.exports.recordAnchor(model,{paths:[{type:"LineString",coordinates:[[-70,35],[65,35]]}]});
assert.deepEqual(anchor,[5,35]);
{
  const {crossingPaths,lineRecords}=out.exports;
  const paths=[{type:"LineString",coordinates:[[-300,5],[3,5],[120,5]]}];
  const rows=["a","c","b"].map(sourceId=>({paths,sourceId,layer:"drains",group:"drain",relation:"inside",insideM:8,inset:sourceId!=="a"}));
  const lines=lineRecords([...rows,{...rows[0],insideM:null},{...rows[0],layer:"pipe"},{...rows[0],group:"osmDrains"},
    {...rows[0],relation:"boundary"},{...rows[0],insideM:0}],"drains");
  assert.deepEqual(lines.map(r=>r.sourceId),["b","c","a"]);
  const parts=crossingPaths(model,rows[0]);
  assert.equal(parts.length,2);
  const [[start,,exit],[enter,end]]=parts;
  close(start[0],0);
  close(exit[0],4);
  close(enter[0],6);
  close(end[0],10);
  assert.deepEqual(crossingPaths(model,{paths:[{type:"LineString",coordinates:[[-10,0],[20,0]]}]}),[]);
  assert.deepEqual(crossingPaths(model,{paths:[{type:"Point",coordinates:[1,2]}]}),[]);
  const wide={...model,points:[[-3850,-2127],[1013,2257]]};
  for (const size of [{width:300,height:328},{width:835,height:542}]) {
    const plan={...home(wide,"plan"),fitLine:true};
    const lens=projection(wide,size,plan,[],[anchor],parts);
    const normal=projection(wide,size,home(wide,"plan"),[],[anchor],parts);
    assert(lens.scale>normal.scale*100);
    assert.equal(lens.crossing,parts);
    assert.equal(normal.crossing,undefined);
    assert.equal(projection(wide,size,{...plan,view:"cut"},[],[],parts).crossing,undefined);
    for (const p of parts.flat()) {
      const [x,y]=lens.point(p);
      assert(x>35 && x<size.width-35 && y>35 && y<size.height-35);
      close(lens.flat([x,y])[0],p[0]);
      close(lens.flat([x,y])[1],p[1]);
    }
  }
}
const section = groundSection({...model,axis:0},50,[{paths:[{type:"LineString",coordinates:[[2,0],[2,10]]}]}]);
close(section.length,10);
assert.equal(section.pieces.length,2);
close(section.hits[0].position,2);
for (const [width,height] of [[320,310],[1440,800]]) {
  for (const mode of ["plan","model","cut"]) {
    const lens = projection(model,{width,height},home(model,mode),[],[anchor]);
    const [x,y] = lens.point(anchor);
    assert.ok(x>0 && x<width && y>0 && y<height);
  }
  const camera = projection(model,{width,height},{...home(model,"plan"),zoom:1.8,x:22,y:-11});
  for (const p of outer) camera.flat(camera.point(p)).forEach((v,i)=>close(v,p[i]));
  const ring = rect(.1,.2,1,1);
  const fit = fitSketch(model,{width,height},ring);
  const focussed = projection(model,{width,height},fit);
  assert.ok(fit.zoom>1 && fit.zoom<=6);
  close(focussed.point([.6,.7])[0],width/2);
  close(focussed.point([.6,.7])[1],height/2+6);
  const cut = projection(model,{width,height},home(model,"cut"));
  assert.ok(cut.gap>0);
  close(cut.deck([1,2])[1]-cut.point([1,2],model.min)[1],cut.gap);
}
// Unknown codes and level fields must not turn into measurements.
const {utilityAttributes,utilityFields,communityCandidates} = out.exports;
assert.deepEqual(utilityAttributes(utilityFields.yvw_sewer_pipes,{
  PIPE_MATERIAL:"UNKNOWN",NOMINAL_PIPE_SIZE:"0",PIPE_SHAPE:null,ESTIMATED_AVERAGE_DEPTH:2,
  UPSTREAM_INVERT:110,CONST_DATE:"",DATA_QUALITY_RATING:"D",
}),[{field:"DATA_QUALITY_RATING",label:"Quality code",value:"D"}]);
const temp = mkdtempSync(join(tmpdir(),"addr-community-"));
try {
  const data = join(temp,"community","OpenStreetMap");
  mkdirSync(data,{recursive:true});
  // A syntactically valid but unreviewed file fails just like a missing one.
  writeFileSync(join(data,"osm_drains.geojson"),'{"type":"FeatureCollection","features":[]}');
  const missing = await communityCandidates(temp,frame.bounds,"2026-12-13");
  assert.equal(missing.length,4);
  assert(missing.every(({source,candidates})=>!source.available && !candidates.length));
} finally { rmSync(temp,{recursive:true,force:true}); }
assert.throws(()=>readPaths(Uint8Array.of(12,13)));
const little = Buffer.alloc(29);
little.write("GP");little[3]=1;little.writeUInt32LE(4326,4);
little[8]=1;little.writeUInt32LE(1,9);little.writeDoubleLE(145,13);little.writeDoubleLE(-37,21);
assert.deepEqual(readPaths(little),[[[145,-37]]]);
little.writeUInt32LE(3857,4);
assert.throws(()=>readPaths(little));
// No levels, depths or inferred connections are returned from the checks.
{
  const {checkLevels,probeLevels}=out.exports;
  const at=[145,-38],other=[145.001,-38];
  const pipe={layer:"yvw_sewer_pipes",paths:[[at,other]],row:{
    DOWNSTREAM_INVERT:"91.79",UPSTREAM_INVERT:"92.09",ESTIMATED_DOWNSTREAM_DEPTH:"3.08",ESTIMATED_UPSTREAM_DEPTH:"2.81"}};
  const match=p=>[{at:p,level:p===at ? 94.87 : 94.9,id:p===at ? "a" : "b"}];
  const inspect=(item,lookup=match,samples=[95,95])=>checkLevels(probeLevels(item,lookup),samples);
  const consistent={sourceStatus:"agrees",terrainStatus:"within_limit",review:false};
  assert.deepEqual(inspect(pipe),consistent);
  assert.deepEqual(inspect({...pipe,paths:[[other,at]]}),consistent);
  assert.equal(inspect(pipe,()=>[]).sourceStatus,"unmatched");
  assert.equal(inspect(pipe,p=>[...match(p),...match(p)]).sourceStatus,"ambiguous");
  assert.equal(inspect(pipe,()=>match(at)).sourceStatus,"ambiguous");
  assert.equal(inspect({...pipe,row:{...pipe.row,cut_to_window:1}}).sourceStatus,"clipped");
  assert.deepEqual(inspect(pipe,match,[95,null]),{sourceStatus:"agrees",terrainStatus:"unavailable",review:false});
  assert.deepEqual(inspect(pipe,match,[95,88]),{sourceStatus:"agrees",terrainStatus:"outside_limit",review:true});
  const branch={layer:"yvw_sewer_branches",paths:[[at,other]],row:{SURF_LEV_AT_BR_EP:"95",INVERT_LEVEL_OF_BR:93.02,DEPTH_TO_BR_EP_IL:2}};
  assert.deepEqual(inspect(branch),consistent);
  assert.deepEqual(inspect(branch,match,[80,94]),{sourceStatus:"agrees",terrainStatus:"mixed",review:true});
  assert.equal(inspect(branch,match,[70,89]).terrainStatus,"outside_limit");
  const change=depth=>inspect({...branch,row:{...branch.row,DEPTH_TO_BR_EP_IL:depth}});
  for (const v of [null,undefined,NaN,""," ","unknown"]) assert.equal(change(v).sourceStatus,"missing");
  for (const v of [0,-1,-100,"0"]) assert.equal(change(v).sourceStatus,"nonpositive");
  assert.deepEqual(change(2.01),{sourceStatus:"disagrees",terrainStatus:"not_checked",review:true});
  const access={layer:"yvw_sewer_access",paths:[[at]],row:{COVER_LEVEL:"999.99"}};
  assert.equal(inspect(access,match,[72]).terrainStatus,"outside_limit");
  assert.equal(inspect(access,match,[null]).terrainStatus,"unavailable");
}
const example = exampleSketch({...frame,lots:[[outer]],buildings:[]},utility);
close(screenProposal(frame,utility,example).areaM2,24);
console.log("Design geometry, capture, routing, 16 shadow maps, missing data, draft and camera checks passed.");

function allLevelChecks(source,release) {
  const results={};
  for (const layer of ["yvw_sewer_access","yvw_sewer_branches","yvw_sewer_pipes"]) {
    const items=source.prepare("SELECT * FROM "+layer).all().map(row=>({layer,row,paths:readPaths(row.geom)}));
    const {method,checks}=out.exports.screenLevels(source,items,release,readPaths);
    assert.equal(method.elevationVersion,release.elevation);
    assert.equal(checks.length,items.length);
    results[layer]=Object.fromEntries(items.map(({row},i)=>[row.source_id,checks[i]]));
    assert.equal(Object.keys(results[layer]).length,items.length);
    const first=checks.findIndex(r=>r.terrainStatus==="within_limit");
    assert(first>=0);
    const stale=out.exports.screenLevels(source,[items[first]],{...release,elevation:"0000000000000000"},readPaths);
    assert.equal(stale.method.elevationVersion,"");
    assert.deepEqual(stale.checks,[{...checks[first],terrainStatus:"unavailable"}]);
  }
  return results;
}

if (process.argv.includes("--water")) {
  const {utilitySnapshot,verifiedUtilities,siteWater,drainageFile,searchDrainage}=out.exports;
  assert.ok(await verifiedUtilities(),"--water needs the verified local snapshot and ADDR_LOCAL_UTILITIES=1");
  const file=process.argv[process.argv.indexOf("--water")+1];
  const db=new DatabaseSync("data/property-register/analysis.sqlite",{readOnly:true});
  const source=new DatabaseSync(utilitySnapshot,{readOnly:true});
  const tmp=mkdtempSync(join(tmpdir(),"addr-drainage-"));
  const fd=openSync(file,"wx",0o600);
  try {
    const release=JSON.parse(db.prepare("SELECT value FROM metadata WHERE key='release'").get().value);
    const pins=new Map(source.prepare("SELECT address_pfi,drain_catchment_at_pin FROM address_lookup").all()
      .map(p=>[p.address_pfi,p.drain_catchment_at_pin]));
    const district=[],expected=new Map();
    const signal=new AbortController().signal;
    const find=(query,dir)=>searchDrainage(release,district,query,signal,dir);
    let count=0,exported=0,splitPaths=0;
    for (const {id,info,lot} of db.prepare("SELECT id,info,lot FROM site ORDER BY id").iterate()) {
      const site={...JSON.parse(info),lot:JSON.parse(lot),layers:[]};
      const ask=(address,detail,dir)=>siteWater({site,release,uuid:address.uuid},true,detail,dir);
      const [first,...linked]=site.addresses;
      district.push({id,record:site,lot:site.lot});
      const water=await ask(first,true);
      const {available,catchments,nearby,partial,addressId,sources}=water;
      assert.ok(available && sources.length===5 && sources.every(s=>s.available),String(id));
      expected.set(id,{catchments:catchments.map(({code,percent})=>({code,percent})),nearby});
      assert.equal(addressId,first.id);
      assert.equal(catchments.find(c=>c.atPin)?.name,pins.get(first.id),String(id));
      pins.delete(first.id);
      const design={sitePfi:id,snapshot:release.version,assessment:{release}};
      const parts=drainageFile(design,water,false,[]);
      assert.deepEqual(parts.features.map(f=>f.geometry),catchments.map(p=>p.geometry));
      assert.deepEqual(parts.features.map(f=>f.properties.at_pin),catchments.map(p=>p.atPin));
      assert.equal(drainageFile(design,water,false,["catchments"]),undefined);
      const files=drainageFile(design,water,true,[])?.features??[];
      assert.equal(files.length,nearby.length);
      for (const [i,{geometry,properties}] of files.entries()) {
        const a=nearby[i];
        assert.equal(properties.source_id,a.sourceId);
        assert.equal(properties.layer,a.layer);
        assert.equal(properties.distance_m,a.distanceM);
        assert.equal(properties.distance_method,"GRS80 midpoint");
        assert.equal(properties.area_scale,"site register");
        assert.equal(Boolean(a.distanceLine),a.distanceM>0);
        if (a.distanceLine) assert.deepEqual(a.distanceLine.coordinates,[
          [properties.site_nearest_lon,properties.site_nearest_lat],
          [properties.feature_nearest_lon,properties.feature_nearest_lat],
        ]);
        if (a.paths.length>1) {
          assert.equal(geometry.type,"MultiLineString");
          assert.deepEqual(geometry.coordinates,a.paths.map(line=>line.coordinates));
          splitPaths++;
        } else assert.deepEqual(geometry,a.paths[0]);
      }
      exported+=parts.features.length+files.length;
      const distribution=catchments.map(({sourceId,percent})=>[sourceId,percent]);
      for (const address of linked) {
        const other=await ask(address,false);
        assert.equal(other.addressId,address.id);
        assert.equal(other.catchments.find(c=>c.atPin)?.name,pins.get(address.id),String(address.id));
        assert.deepEqual(other.catchments.map(({sourceId,percent})=>[sourceId,percent]),distribution);
        assert.ok(other.catchments.every(c=>!c.geometry));
        assert.deepEqual(other.nearby,nearby.map(a=>{
          const summary={...a,paths:[]};
          delete summary.distanceLine;
          return summary;
        }));
        pins.delete(address.id);
      }
      if (!count) {
        const pathFor=layer=>join(tmp,layer+".geojson");
        for (const {layer} of sources) copyFileSync(join(dirname(utilitySnapshot),"geojson","Melbourne-Water",layer+".geojson"),pathFor(layer));
        assert.deepEqual(await ask(first,true,tmp),water);
        const before=await find({overview:"map"},tmp);
        assert.equal(before.info.sources.length,5);
        writeFileSync(pathFor("mw_waterways"),"{}");
        const damaged=await ask(first,true,tmp);
        assert.equal(damaged.available,true);
        assert.deepEqual(damaged.sources.filter(s=>!s.available).map(s=>s.layer),["mw_waterways"]);
        const changed=await find({overview:"map"},tmp);
        assert.notEqual(changed.info.version,before.info.version);
        for (const waterLayer of ["mw_waterways","any"]) await assert.rejects(find({waterLayer},tmp),/unavailable/);
        await assert.rejects(find({catchmentSplit:"multiple",drainageVersion:before.info.version},tmp),/changed/);
        rmSync(pathFor("mw_drain_catchments"));
        await assert.rejects(find({catchmentCode:"5560"},tmp),/unavailable/);
        assert.equal((await ask(first,true,tmp)).available,false);
        delete process.env.ADDR_LOCAL_UTILITIES;
        try { assert.equal((await ask(first,true)).available,false); }
        finally { process.env.ADDR_LOCAL_UTILITIES="1"; }
      }
      writeSync(fd,JSON.stringify({id,catchments,nearby,partial,sources:count===0 ? sources : undefined})+"\n");
      if (++count%1000===0) console.log("Checked drainage for",count,"sites");
    }
    assert.equal(pins.size,0);
    const {info}=await find({overview:"map"});
    async function verifySelection(q) {
      const {rows}=await find({...q,drainageVersion:info.version});
      let n=0;
      for (const [id,{catchments,nearby}] of expected) {
        if (q.catchmentCode && !catchments.some(c=>c.code===q.catchmentCode)) continue;
        if (q.catchmentSplit && catchments.filter(c=>c.percent>(q.catchmentSplit==="aboveOne" ? 1 : 0)).length<2) continue;
        const matches=nearby.filter(a=>(q.waterLayer==="any" || a.layer===q.waterLayer) && a.distanceM<=q.maxWaterDistanceM);
        if (q.waterLayer && !matches.length) continue;
        const closest=matches[0];
        assert.deepEqual(rows.get(id),{catchments,...(closest && {nearby:{count:matches.length,layer:closest.layer,
          sourceId:closest.sourceId,distanceM:closest.distanceM}})},JSON.stringify([id,q]));
        n++;
      }
      assert.equal(rows.size,n);
    }
    for (const catchmentSplit of ["multiple","aboveOne"]) await verifySelection({catchmentSplit});
    for (const {code} of info.catchments) await verifySelection({catchmentCode:code});
    for (const waterLayer of ["any",...info.sources.slice(1).map(s=>s.layer)]) {
      for (const maxWaterDistanceM of [0,30,info.radiusM]) await verifySelection({waterLayer,maxWaterDistanceM});
    }
    await verifySelection({catchmentCode:"5560",catchmentSplit:"aboveOne",waterLayer:"mw_waterways",maxWaterDistanceM:0});
    delete process.env.ADDR_LOCAL_UTILITIES;
    await assert.rejects(find({catchmentSplit:"multiple"}),/unavailable/);
    process.env.ADDR_LOCAL_UTILITIES="1";
    console.log("Matched district filters to every site, including ratios, nearest records and source changes");
    console.log("Verified all drainage address markers and",count,"whole-site maps");
    console.log("Checked",exported,"exported geometries including",splitPaths,"multi-part waterway records");
  } finally { closeSync(fd); db.close(); source.close(); rmSync(tmp,{force:true,recursive:true}); }
}

if (process.argv.includes("--lines")) {
  assert.equal(process.env.ADDR_LOCAL_UTILITIES,"1","--lines requires ADDR_LOCAL_UTILITIES=1");
  const db=new DatabaseSync("data/property-register/analysis.sqlite",{readOnly:true});
  try {
    const release=JSON.parse(db.prepare("SELECT value FROM metadata WHERE key='release'").get().value);
    const sites=db.prepare("SELECT id FROM site").all();
    const run=q=>out.exports.searchUtilityLines(release,sites,q);
    const {info}=await run({overview:"map"});
    const result={};
    for (const option of info.options) {
      const q={utilityLayer:option.layer,utilityDigest:info.sha256};
      const {rows}=await run(q);
      assert.equal(rows.size,option.sites);
      const pending=new Map(rows);
      for (const utilityInset of ["retained","below","unavailable"]) {
        const subset=await run({...q,utilityInset});
        for (const [id,match] of subset.rows) {
          assert.equal(pending.get(id),match);
          assert.equal(match.insetLines==null ? "unavailable" : match.insetLines>0 ? "retained" : "below",utilityInset);
          pending.delete(id);
        }
      }
      assert.equal(pending.size,0);
      result[option.layer]=Object.fromEntries(rows);
    }
    const q={utilityLayer:"vic_easements_approved"};
    await assert.rejects(run({...q,utilityDigest:"0".repeat(64)}),/changed/);
    delete process.env.ADDR_LOCAL_UTILITIES;
    try {
      assert.equal(await run({overview:"map"}),undefined);
      await assert.rejects(run(q),/unavailable/);
    } finally { process.env.ADDR_LOCAL_UTILITIES="1"; }
    writeFileSync(process.argv[process.argv.indexOf("--lines")+1],JSON.stringify({info,result}),{flag:"wx",mode:0o600});
  } finally { db.close(); }
}

if (process.argv.includes("--levels")) {
  assert.equal(process.env.ADDR_LOCAL_UTILITIES,"1","--levels requires ADDR_LOCAL_UTILITIES=1");
  const {utilitySnapshot}=out.exports;
  const file=process.argv[process.argv.indexOf("--levels")+1];
  const db=new DatabaseSync("data/property-register/analysis.sqlite",{readOnly:true});
  const source=new DatabaseSync(utilitySnapshot,{readOnly:true});
  try {
    const release=JSON.parse(db.prepare("SELECT value FROM metadata WHERE key='release'").get().value);
    writeFileSync(file,JSON.stringify(allLevelChecks(source,release)),{flag:"wx",mode:0o600});
  } finally {
    source.close();
    db.close();
  }
}

if (process.argv.includes("--district")) {
  assert.equal(process.env.ADDR_LOCAL_UTILITIES,"1","--district requires ADDR_LOCAL_UTILITIES=1");
  const { readUtilities, utilitySnapshot } = out.exports;
  const db = new DatabaseSync("data/property-register/analysis.sqlite",{readOnly:true});
  const source = new DatabaseSync(utilitySnapshot,{readOnly:true});
  try {
    const release = JSON.parse(db.prepare("SELECT value FROM metadata WHERE key='release'").get().value);
    const key = (id,layer,asset)=>JSON.stringify([String(id),layer,String(asset)]);
    // Compare line identity with the precomputed district overlay. Inset flags
    // are copied from that overlay, so they are deliberately not scored here.
    const expected = new Set();
    const noInset = new Set(source.prepare("SELECT DISTINCT site_pfi FROM address_lookup WHERE site_has_inset=0").all().map(s=>s.site_pfi));
    assert.equal(noInset.size,51);
    let unknownInsets=0;
    const screened=allLevelChecks(source,release);
    const district=[...db.prepare("SELECT id,lot,info FROM site ORDER BY id").iterate()].map(r=>({
      id:r.id,record:JSON.parse(r.info),lot:JSON.parse(r.lot),
    }));
    const signal=new AbortController().signal;
    const search=filter=>out.exports.searchSewer(release,district,filter,signal);
    const {rows:flagged,info}=await search("flagged");
    const {rows:unknown}=await search("incomplete");
    const {rows:interior}=await search("inside");
    const {rows:outside}=await search("outside");
    assert.equal(interior.size+outside.size,flagged.size);
    assert.match(info.version,/^[a-f0-9]{24}$/);
    // A hot cache never overrides the local opt-in.
    delete process.env.ADDR_LOCAL_UTILITIES;
    try {
      assert.deepEqual(await search(),{available:false});
      await assert.rejects(search("inside"),/unavailable/);
    } finally { process.env.ADDR_LOCAL_UTILITIES="1"; }
    console.log("Sewer search",{flagged:flagged.size,inside:interior.size,outside:outside.size,incomplete:unknown.size});
    function compareQueue(records,hit) {
      if (!records.length) return assert.equal(hit,undefined);
      const inside=records.filter(r=>r.relation==="inside");
      const boundary=records.filter(r=>r.relation==="boundary");
      const nearby=records.filter(r=>r.relation==="nearby");
      const first=inside[0]??boundary[0]??nearby[0];
      assert.deepEqual(hit,{inside:inside.length,boundary:boundary.length,nearby:nearby.length,
        firstLayer:first.layer,firstSourceId:first.sourceId});
    }
    const review={sites:0,inside:0,multiple:0,checks:0,flagged:0,insideFlags:0,incomplete:0};
    for (const row of source.prepare("SELECT site_pfi,layer,source_id FROM site_line_matches").iterate()) {
      expected.add(key(row.site_pfi,row.layer,row.source_id));
    }
    let sites = 0, points = 0, mapped = 0;
    const observations = new Map();
    let sources;
    const counts = {osm_power_poles:1562,osm_power_ways:997,osm_drains:283,osm_drain_covers:6};
    const total = expected.size;
    assert.ok(total>0,"District index has no interior lines");
    const index=await out.exports.searchUtilityLines(release,district,{overview:"map"});
    const lineMatches=new Map();
    for (const {layer} of index.info.options) {
      const {rows}=await out.exports.searchUtilityLines(release,district,{utilityLayer:layer});
      lineMatches.set(layer,rows);
    }
    for (const row of district) {
      const site = {...row.record,lot:row.lot,layers:[]};
      const assessment = {release,site,uuid:site.addresses[0].uuid};
      const localFrame=siteFrame(assessment);
      const utilities = await readUtilities(localFrame,assessment);
      for (const [layer,matches] of lineMatches) {
        const lines=out.exports.lineRecords(utilities.records,layer);
        const match=matches.get(row.id);
        assert.equal(lines.length,match?.lines??0);
        assert.equal(lines[0]?.sourceId,match?.firstSourceId);
        if (match?.insetLines!=null) assert.equal(lines.filter(r=>r.inset).length,match.insetLines);
        for (const line of lines) {
          const parts=out.exports.crossingPaths({frame:localFrame},line);
          const metres=parts.reduce((total,part)=>total+part.slice(1).reduce((sum,[x,y],i)=>
            sum+Math.hypot(x-part[i][0],y-part[i][1]),0),0);
          assert(parts.length>0);
          assert(Math.abs(metres-line.insideM)<1e-6,key(row.id,layer,line.sourceId));
        }
      }
      assert.ok(utilities.available,"Site "+row.id+" · "+utilities.note);
      sources ??= new Map(utilities.sources.map(s=>[s.layer,s]));
      assert.equal(sources.size,17);
      if (utilities.observations.length) mapped++;
      for (const feature of utilities.observations) {
        const layer = sources.get(feature.layer);
        assert.ok(layer.community && layer.available && feature.distanceM<=layer.radiusM);
        assert.equal(feature.inset,null);
        assert.equal(feature.levelCheck,undefined);
        assert.equal(feature.provider,"OpenStreetMap");
        const ids = observations.get(feature.layer) ?? new Set();
        const match = key(row.id,feature.layer,feature.sourceId);
        assert(!ids.has(match),match);
        ids.add(match);
        observations.set(feature.layer,ids);
      }
      let flags=0,insideFlags=0,checks=0;
      for (const record of utilities.records) {
        assert.equal(sources.get(record.layer).community,false);
        const bySource=screened[record.layer];
        assert.deepEqual(record.levelCheck,bySource?.[record.sourceId],key(row.id,record.layer,record.sourceId));
        if (bySource) {
          assert(record.levelCheck);
          checks++;
          if (record.levelCheck.review) {
            flags++;
            if (record.relation==="inside") insideFlags++;
          } else if (record.levelCheck.terrainStatus!=="within_limit") review.incomplete++;
        }
        assert.ok(record.attributes.every(a=>!/DEPTH|INVERT|LEVEL|GRADE/.test(a.field)));
        if (record.relation!=="inside") continue;
        if (record.insideM==null) { points++; continue; }
        assert.equal(record.inset==null,noInset.has(row.id));
        if (record.inset==null) unknownInsets++;
        assert.ok(expected.delete(key(row.id,record.layer,record.sourceId)),
          "Unexpected or repeated "+record.layer+" line on site "+row.id);
      }
      assert.equal(Boolean(utilities.levelMethod),checks>0);
      compareQueue(utilities.records.filter(r=>r.levelCheck?.review),flagged.get(row.id));
      compareQueue(utilities.records.filter(r=>r.levelCheck && !r.levelCheck.review &&
        r.levelCheck.terrainStatus!=="within_limit"),unknown.get(row.id));
      assert.equal(interior.has(row.id),insideFlags>0);
      assert.equal(outside.has(row.id),flags>0 && insideFlags===0);
      review.checks+=checks;
      review.flagged+=flags;
      review.insideFlags+=insideFlags;
      if (insideFlags) review.inside++;
      if (flags) review.sites++;
      if (flags>1) {
        if (!review.multiple) console.log("Multiple flagged records at",assessment.uuid);
        review.multiple++;
      }
      sites++;
    }
    console.log("Compared every site check with the untrimmed record",review);
    assert.equal(sites,source.prepare("SELECT COUNT(*) AS n FROM addr_site_outlines WHERE cut_to_window=0").get().n);
    assert.equal(expected.size,0,"Missing district line matches");
    assert.equal(unknownInsets,7);
    for (const [layer,count] of Object.entries(counts)) {
      assert.equal(observations.get(layer)?.size??0,sources.get(layer).available ? count : 0,layer);
    }
    if (observations.size===4) assert.equal(mapped,1033);
    console.log("Matched community features independently on %d sites across %d available layers.",mapped,observations.size);
    console.log("Matched all %d interior lines on %d sites. Also found %d interior points.",total,sites,points);
  } finally {
    source.close();
    db.close();
  }
}
