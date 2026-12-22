// Pure geometry, routing and URL tests run without any property datasets.
// --coverage also checks every distinct surface with elevation in the app.
import assert from "node:assert/strict";
import { load } from "./property-layer-fixtures.mjs";

const {groundFrame,intervals,interior}=load("src/lib/ground/frame.ts");
const {streetSection}=load("src/lib/ground/section.ts");
const {traceUpstream}=load("src/lib/ground/upstream.ts");
const {downhillCells,surroundingRunoff}=load("src/lib/ground/runoff.ts");
const {localMercator}=load("src/lib/local-mercator.ts");
const {groundLink,groundOptions,groundUrl,groundFeatures,areaRange,preferredSample,directionArrows}=load("src/lib/ground/view.ts");

assert.equal(directionArrows([[0,0],[Infinity,0],[0,0],[1e12,0]]),"");
assert.equal(directionArrows([[0,0],[22,0],[38,0]]),directionArrows([[0,0],[38,0]]));
assert(directionArrows([[0,0],[0,39]]).includes("L0 36"));

const ring=(l,b,r,t)=>[[l,b],[r,b],[r,t],[l,t]];
const box=(...p)=>[ring(...p)];
const full=box(-10,-12,10,12);
const hole=[full[0],ring(-2,-2,2,2)];
assert.deepEqual(intervals([hole],[0,-20],[0,20]),[[.2,.45],[.55,.8]]);
assert.deepEqual(intervals([full],[-10,-15],[-10,15]),[]);
assert.deepEqual(intervals([full],[-12,10],[-10,12]),[]);
assert.deepEqual(intervals([box(-4,0,1,3),box(0,0,4,3)],[-5,2],[5,2]),[[.1,.9]]);
assert(interior([full,box(0,-2,2,2)],[0,0]));
assert(!interior([hole],[2,0]));
assert(!interior([hole],[0,0]));

const projection=localMercator({lon:145.3,lat:-37.79});
const line=coords=>coords.map(([x,y])=>projection.unproject(x,y));
const closed=r=>line([...r,r[0]]);
const polygon=shape=>({type:"Polygon",coordinates:shape.map(closed)});
const building=box(-5,-4,5,6);
const slope=(_x,y)=>100-.05*y;
const frame=(sample=slope,lot=full,roofs=[building])=>groundFrame(polygon(lot),roofs.map(polygon),()=>sample);
const side={name:"SAMPLE ROAD",front:line([[-10,-12],[10,-12]]),length:20,roadId:41,
  strip:{outline:closed(ring(-10,-18,10,-12)),pathOutline:closed(ring(-10,-16,10,-15)),
    crossingOutlines:[closed(ring(3,-18,7,-12))]}};
const feature=(y,pfi,featureType="road",name="Sample Road")=>({
  record:{layer:"tr_road",pfi,name,ufi:"ufi-"+pfi,featureType},
  geometry:{type:"LineString",coordinates:line([[-50,y],[50,y]])},
});
const roads={rows:[feature(-19,"99"),feature(-21,"41"),feature(-14,"42","trail")]};
const cut=(f=frame(),percent=50,context=roads)=>streetSection(f,side,percent,context,[]);
const middle=cut();
const mark=(s,kind)=>s.marks.find(m=>m.kind===kind);
assert.equal(middle.roadUfi,"ufi-41");
assert.equal(middle.start,"road");
assert.equal(middle.samples.length,new Set(middle.samples.map(p=>p.distanceM)).size);
assert.deepEqual(middle.marks.map(m=>m.kind),["road","strip","path","trail","front","building","opposite"]);
assert.equal(middle.samples[mark(middle,"building").sample].distanceM,17);
assert.equal(middle.samples[mark(middle,"building").endSample].distanceM,27);
assert.equal(middle.fallToFrontM,.45);
assert.equal(middle.fallToBuildingM,.85);
assert.equal(middle.fallOnLotM,1.2);
assert.equal(preferredSample(middle,0),0);
assert.equal(preferredSample(middle,999),mark(middle,"building").sample);
assert(mark(cut(frame(),80),"crossing"));
assert(!mark(cut(frame(),80),"building"));
assert.equal(cut(frame(),0),undefined); // on the shared edge
assert.equal(cut(frame(),100),undefined);
assert.equal(cut(frame(),50,null).start,"strip");
assert.equal(cut(frame(),50,{rows:[feature(-19,"99")]}).start,"strip");
assert.equal(cut(frame(),50,{rows:[feature(-22,"41","road","Other Street")]}).start,"strip");
assert.equal(cut(frame(),50,{rows:[feature(-22,"41"),feature(-20,"41")]}).start,"strip");
assert.equal(streetSection(frame(),{...side,strip:null},50,null,[]).start,"front");
assert.equal(cut(frame((x,y)=>y< -14 && y> -17 ? null : slope(x,y))).fallToBuildingM,undefined);
assert.equal(cut(frame((x,y)=>y< -14 && y> -17 ? null : slope(x,y))).fallOnLotM,1.2);
assert.equal(cut(frame((_,y)=>100+.05*y)).fallToBuildingM,-.85);
assert.equal(cut(frame(slope,hole,[])).samples.at(-1).distanceM,19);

// A diagonal has to beat the cardinal neighbour after division by sqrt(2).
assert.equal(downhillCells([8.7,9,10,10,10,10,10,10,10],3)[4],1);
assert.equal(downhillCells([8.5,9,10,10,10,10,10,10,10],3)[4],0);
assert.equal(downhillCells([10,9,10,9,10,10,10,10,10],3)[4],-2);
assert.equal(downhillCells(Array(9).fill(10),3)[4],-1);
assert.equal(downhillCells(Array(9).fill(10),3)[0],-3);
assert.equal(surroundingRunoff(frame(()=>null),10,true),undefined);
assert.equal(surroundingRunoff(frame(slope,box(-200,-20,200,20)),10,true),undefined);
const flat=surroundingRunoff(frame(()=>10),20,true);
assert.equal(flat.incomingL,0);
assert.equal(flat.stoppedCells,flat.outsideCells);
const wet=surroundingRunoff(frame(),10,true);
const dry=surroundingRunoff(frame(),0,true);
assert.deepEqual(dry.grid,wet.grid);
assert.deepEqual(dry.shifts,wet.shifts);
assert.equal(dry.incomingL,0);
assert.equal(dry.toBuildingL,0);
assert.deepEqual(areaRange(wet,true),areaRange(dry,true));
assert.equal(wet.entries.length,10);
assert(wet.entries.every(e=>e.atEdge));
assert(wet.entries.some(e=>e.stop==="exit"));
assert(wet.entries.some(e=>e.stop==="building"));
const blind=surroundingRunoff(frame(slope,full,[]),2,false);
assert.equal(blind.grid,undefined);
assert.equal(blind.toBuildingL,undefined);
assert(blind.entries.every(e=>e.stop==="exit" && !e.trace));
const withHole=surroundingRunoff(frame(slope,hole,[]),1,true);
assert(withHole.entries.length>wet.entries.length);
assert(withHole.entries.some(e=>!e.atEdge && e.stop==="exit"));
for(const r of [dry,wet,withHole,flat])checkRunoff(r);
const wide=surroundingRunoff(frame(),10,true,80);
assert.equal(wide.comparison.contributingM2,wet.contributingM2);
assert.equal(wet.comparison.contributingM2,wide.contributingM2);
assert.equal(wide.grid.cols-wet.grid.cols,40);
assert.equal(wide.grid.rows-wet.grid.rows,40);
assert.equal(wide.entries.length,wet.entries.length);
assert.equal(wide.contributingM2-wet.contributingM2,20*40);
assert.equal(surroundingRunoff(frame(),10,true,60),undefined);
// A slope ending at a plateau outside 40 m. Rebuilding the entire 80 m
// grid must yield exactly the same contributing area and first-entry paths.
const plateau=(x,y)=>slope(x,Math.max(y,-72));
const extended=surroundingRunoff(frame(plateau),10,true,40,plateau);
const reference=surroundingRunoff(frame(plateau),10,true,80);
const ext=extended.upstream;
assert.deepEqual(extended.grid,wet.grid);
assert.equal(extended.contributingM2,wet.contributingM2);
assert.equal(ext.incomingL,reference.incomingL);
assert.equal(ext.toBuildingL,reference.toBuildingL);
assert.equal(ext.additionalCells*4,reference.contributingM2-wet.contributingM2);
assert.equal(ext.runs.reduce((a,b)=>a+b.cells,0),ext.additionalCells);
assert.equal(ext.terrainGaps,0);
assert(!ext.reachedDistanceLimit && !ext.reachedCellLimit);
for(const [i,e] of extended.entries.entries()) {
  assert.equal(e.cells+e.additionalCells,reference.entries[i].cells);
  assert.deepEqual(e.trace,reference.entries[i].trace);
}
const noMap=surroundingRunoff(frame(plateau),0,false,40,plateau);
assert.equal(noMap.upstream.incomingL,0);
assert.equal(noMap.upstream.contributingM2,ext.contributingM2);
assert.deepEqual(noMap.upstream.runs,[]);
assert(!noMap.grid && !noMap.entries.some(e=>e.trace));
const stopped=surroundingRunoff(frame(),10,true,40,(x,y)=>y< -54 ? null : slope(x,y));
assert(stopped.upstream.terrainGaps>0);
assert.equal(stopped.upstream.additionalCells,0);
const longSlope=surroundingRunoff(frame(),1,false,40,slope);
assert(longSlope.upstream.reachedDistanceLimit);
assert(!longSlope.upstream.reachedCellLimit);
const cap=traceUpstream(wet.grid,2,slope,structuredClone(wet.entries).sort((a,b)=>a.id-b.id),
  new Float64Array(wet.grid.heightsAhd.length),10,true,undefined,{cellLimit:9});
assert.equal(cap.additionalCells,9);
assert(cap.reachedCellLimit);
assert.equal(cap.contributingM2,wet.contributingM2+36);

// One exterior centre drains to the collar then returns. A tied descent
// to two lower neighbours and a flat must not be assigned by scan order.
const z=Array(49).fill(20),ids=Array(49).fill(-1);
z[8]=3;ids[8]=0;
z[14]=2;ids[14]=-2;
z[22]=1;ids[22]=1;
z[23]=0;
const returned=traceUpstream({cols:7,rows:7,entryIds:ids,heightsAhd:z,west:0,north:0},2,x=>x===-1 ? 20 : 0,
  [{id:1,cells:1}],new Float64Array(49),1,false);
assert.equal(returned.returnedCells,1);
assert.equal(returned.additionalCells,2);
assert.equal(returned.contributingM2,12);

const g=wet.grid;
const east=g.west+g.cols*wet.stepM;
const edgeGap=surroundingRunoff(frame((x,y)=>x>=east-.5 ? null : slope(x,y)),10,false);
assert(edgeGap && edgeGap.shifts.length===0);
assert.equal(areaRange(edgeGap),undefined);
const o={section:true,runoff:true,upstream:true,marginM:80,excessMm:0,alongPercent:0,frontage:2,groundSample:0,entry:4,groundVersion:"f".repeat(24)};
const url=new URL(groundLink("/map?address=1234",o),"https://example.test");
assert.deepEqual(groundOptions(url.searchParams),o);
assert.deepEqual(groundOptions(url.searchParams,false),{section:true,runoff:true});
assert(!groundUrl("1234",o).includes("entry="));
assert(groundUrl("1234",o).includes("includeUpstream=true"));
assert(!groundUrl("1234",{...o,runoff:false}).includes("includeUpstream"));
assert.equal(groundFeatures({features:[],runoff:extended},o).features.filter(f=>f.properties.kind==="upstream").length,ext.runs.length);
assert(groundUrl("1234",o).includes("excessMm=0"));
assert(groundUrl("1234",o).includes("alongPercent=0"));
const section={features:[],runoff:wet,section:middle};
const both=groundFeatures(section,o).features;
const cuts=both.filter(f=>f.properties.kind==="cutoff");
assert.deepEqual(new Set(cuts.map(f=>f.properties.id)),new Set(wet.entries.filter(e=>e.atEdge).map(e=>e.id)));
assert(both.filter(f=>f.properties.rank).every(f=>wet.entries[f.properties.rank-1].id===f.properties.id));
assert.equal(both.filter(f=>f.properties.kind==="entry").length,wet.entries.length);
assert.equal(both.filter(f=>f.properties.kind==="sample").length,middle.samples.length);
assert(!groundFeatures(section,{section:true,runoff:false}).features.some(f=>f.properties.kind==="source"));
assert(!groundFeatures(section,{section:false,runoff:true}).features.some(f=>f.properties.kind==="section"));
let represented=0;
const local=localMercator(g.origin);
for(const f of both.filter(f=>f.properties.kind==="source")) {
  const [a,,b]=f.geometry.coordinates[0].map(p=>local.project(...p));
  represented+=Math.abs((a[0]-b[0])*(a[1]-b[1]));
}
assert(Math.abs(represented-wet.contributingM2)<.0001);
console.log("Ground sections, road identity, open interiors, D8, shifted windows, dry inputs and layer links passed.");

function checkRunoff(r) {
  const g=r.grid;
  assert.equal(r.contributingCells+r.stoppedCells+r.leavingCells,r.outsideCells);
  assert.equal(r.contributingCells,r.entries.reduce((sum,e)=>sum+e.cells,0));
  assert.equal(r.incomingL,r.excessMm*r.contributingM2);
  assert([0,3].includes(r.shifts.length));
  assert.equal(g.cols*g.rows,g.heightsAhd.length);
  assert.equal(g.entryIds.length,g.downstream.length);
  assert.equal(g.downstream.length,g.heightsAhd.length);
  const counts=new Map();
  for(const [i,j] of g.downstream.entries()) {
    if(j>=0)assert(g.heightsAhd[j]<g.heightsAhd[i]);
    const k=g.entryIds[i];
    if(k>0)counts.set(k,(counts.get(k) ?? 0)+1);
  }
  assert.equal(counts.size,r.entries.length);
  for(const e of r.entries) {
    assert.equal(counts.get(e.id),e.cells);
    assert(e.trace?.coordinates.length>=2);
    assert.deepEqual(e.trace.coordinates.at(-1),[e.end.lon,e.end.lat]);
  }
}

if(process.argv.includes("--coverage")) {
  const {addressCatalogue}=load("src/lib/address-catalogue.ts");
  const {propertyMapping}=load("src/lib/property-register.ts");
  const {isDistrictAddress}=load("src/lib/explorer/street.ts");
  const {districtFile}=load("src/lib/mooroolbark.ts");
  const {readGroundSection}=load("src/lib/ground/read.ts");
  const seen=new Set(),warnings=[];
  const counts={wide:0,extended:0,nowInside:0,stillEdge:0,limited:0,estimated:0,unique:0,section:0,gaps:0,strip:0,road:0,building:0,runoff:0,both:0,
    noEntry:0,edge:0,shifts:0,firstContact:0,entries:0};
  let worst=0,high=0;
  for(const {address} of addressCatalogue().rows) {
    const district=isDistrictAddress(address.uuid);
    const m=propertyMapping(address,district ? districtFile : undefined);
    if(!m?.elevation || !m.surfaceKey)continue;
    counts.estimated++;
    if(seen.has(m.surfaceKey))continue;
    seen.add(m.surfaceKey);
    try {
      const report=await readGroundSection(address,district,{key:address.uuid,includeMap:true});
      assert.equal(report.uuid,address.uuid);
      const {section:s,runoff:r}=report;
      counts.unique++;
      if(s) {
        counts.section++;
        if(s.start==="road")counts.road++;
        if(s.start==="strip")counts.strip++;
        if(s.fallToBuildingM!=null)counts.building++;
        if(s.samples.some(p=>p.groundAhd==null))counts.gaps++;
        assert(s.samples.every((p,i)=>!i || p.distanceM>s.samples[i-1].distanceM));
        for(const p of s.marks) {
          assert(s.samples[p.sample]);
          if(p.endSample!=null)assert(p.endSample>=p.sample && s.samples[p.endSample]);
        }
        const profile=m.elevation.profiles[0];
        if(s.fallOnLotM!=null && profile?.street?.toUpperCase()===report.frontages[report.frontage-1]?.name?.toUpperCase()) {
          const length=s.samples.at(-1).distanceM-s.samples[mark(s,"front").sample].distanceM;
          if(Math.abs(profile.length-length)<.02) {
            const discrepancy=Math.abs(s.fallOnLotM-profile.samples[0]+profile.samples.at(-1));
            worst=Math.max(worst,discrepancy);
            if(discrepancy>.03 && warnings.length<8)warnings.push([address.id,discrepancy]);
          }
        }
      }
      if(r) {
        counts.runoff++;
        checkRunoff(r);
        if(s)counts.both++;
        const limited=r.entries.some(e=>e.atEdge);
        if(limited)counts.edge++;
        if(r.comparison){
          counts.wide++;
          assert(r.comparison.contributingM2>=r.contributingM2);
          if(limited){
            if(r.comparison.atEdge)counts.stillEdge++;
            else counts.nowInside++;
            if(r.comparison.contributingM2>r.contributingM2)counts.extended++;
          } else {
            assert.equal(r.comparison.contributingM2,r.contributingM2);
            assert.equal(r.comparison.toBuildingL,r.toBuildingL);
          }
        } else if(limited)counts.limited++;
        if(!r.entries.length)counts.noEntry++;
        if(r.toBuildingL>0)counts.firstContact++;
        if(r.shifts.length===3)counts.shifts++;
        counts.entries+=r.entries.length;
        high=Math.max(high,r.entries.length);
      }
      if(counts.unique%1000===0)console.log("Ground coverage",counts.unique,"surfaces",counts.runoff,"routed");
    } catch(error) {
      console.error("Failed on",address.uuid,address.id,address.full_address);
      throw error;
    }
  }
  console.log(JSON.stringify({...counts,maxEntries:high,worstFallDiscrepancyM:worst,warnings}));
  assert(counts.both>0);
}
