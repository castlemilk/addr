// Synthetic surface checks need no address, street or Vicmap downloads.
// --register follows the same property across the local register, map and Explorer.
// --coverage checks all visible addresses and profiles, once per distinct site.
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { buildSync } from "esbuild";
import * as three from "three";

const require = createRequire(import.meta.url);
const bundle = buildSync({
  stdin: { contents: ["elevation","elevation-store","studio-terrain","studio-site","roof-surface",
    "map-estimates/coverage","map-estimates/plan","map-estimates/mesh","map-estimates/site",
    "explorer/index-read","explorer/display","explorer/geometry","address-catalogue","address-details",
    "property-register","mooroolbark","explorer/street"]
    .map(name => 'export * from "./src/lib/' + name + '"').join("\n"), resolveDir:process.cwd() },
  platform:"node", format:"cjs", packages:"external", bundle:true, write:false,
}).outputFiles[0].text;
const out={exports:{}};
new Function("module","exports","require",bundle)(out,out.exports,name=>name==="three" ? three : require(name));
const { groundPixel, localGround, NO_GROUND, foundation, downhill, profileDrop, studioFrame, studioTerrain, GRID_SIZE,
  buildingSurface, meshBatches, siteMeshes, Footprints, placeRoof, planObjects, elevationGrid, elevationTile,
  elevationItems, profileCsv, featureCollection, areaSnapshot, addressSuggestions, resolveAddress, addressDetails }=out.exports;
const close=(actual,expected,tolerance=1e-4)=>{
  assert(Number.isFinite(actual) && Math.abs(actual-expected)<tolerance,actual+" != "+expected);
};
const origin={lat:-37.79044,lon:145.312523};
const {x,y,step}=groundPixel(origin);
const size=121;
const grid={x:Math.floor(x)-60,y:Math.floor(y)-60,size,values:new Int16Array(size*size)};
const level=(east,north)=>103+.04*east-.10*north;
for (let j=0;j<size;j++) for (let i=0;i<size;i++) {
  grid.values[j*size+i]=Math.round(level((grid.x+i+.5-x)*step,(y-grid.y-j-.5)*step)*100);
}
const ground=localGround(grid,origin);
for (const [a,b] of [[0,0],[9,5],[-8.45,11],[-20,-31]]) close(ground(a,b),level(a,b),.006);
assert.equal(ground(160,0),null);
const voids=grid.values.slice();
voids[60*size+60]=NO_GROUND;
const gap={...grid,values:voids};
assert.equal(localGround(gap,origin)(0,0),null);
assert.equal(downhill(null),undefined);
assert.equal(downhill(23),"NNE");
assert.equal(downhill(359),"N");

const square=(x,y,w)=>[[x,y],[x+w,y],[x+w,y+w],[x,y+w]];
const ring=square(-7,-7,14);
const building={centroid:origin,ringMeters:ring,widthMeters:14,depthMeters:14,eaveHeight:3,
  ridgeHeight:5,roofType:"gabled",roofMaterial:"tile"};
const pad=foundation(ground,ring,3);
close(pad.base,103,.006);
close(pad.min,102.02,.006);
close(pad.max,103.98,.006);
assert.equal(foundation(()=>null,ring,3),null);
const steep=foundation((x,y)=>103-.8*y,ring,3);
assert(steep.base+3>=steep.max+.299,"uphill wall has clearance");
const sections=buildingSurface(building);
const roof={...placeRoof(building,origin,sections),selected:true,source:"Synthetic"};
const supports=new Footprints();
supports.add(roof);
const object=(kind,ring,height)=>({kind,id:kind,scene:"fixture",ring,holes:[],
  model:{height_m:height,base_m:0,height_source:"class-prior",color:"#607653"}});
const objects=[object("tree",square(8,5,5),7),object("driveway",square(10,-9,5),.05),
  object("solar_panel",square(-4,-4,2),.12)];
const planned=planObjects(objects,supports);
assert.equal(planned.find(o=>o.kind==="solar_panel")?.support,roof);
const packet={origin,roofs:[roof],objects:planned};
const flat=meshBatches(packet);
const hill=meshBatches(packet,undefined,undefined,ground);
const part=(data,role,kind)=>data.batches.find(b=>b.role===role && (!kind || b.kind===kind));
const z=(batch)=>batch.positions.filter((_,i)=>i%3===2);
for (const [role,kind] of [["selection"],["object","solar_panel"],["trunk"],["crown"],["object","driveway"]]) {
  const fixed=part(flat,role,kind), placed=part(hill,role,kind);
  assert(placed && fixed,role+" "+kind);
  const datum=placed.hits[0].info.ground;
  if (role==="selection" || kind==="solar_panel") close(datum,pad.base);
  for (let i=0;i<placed.positions.length;i+=3) {
    const p=placed.positions, q=fixed.positions;
    close(p[i],q[i]); close(p[i+1],q[i+1]);
    close(p[i+2]-q[i+2],kind==="driveway" ? ground(p[i],p[i+1]) : datum);
  }
}
const trunk=part(hill,"trunk");
close(Math.min(...z(trunk)),trunk.hits[0].info.ground);
close(part(hill,"crown").hits[0].info.ground,trunk.hits[0].info.ground);
close(Math.min(...z(part(hill,"wall"))),pad.min-.2);
assert.equal(meshBatches(packet,undefined,undefined,()=>null).batches.length,0);

const frame=studioFrame({...origin,building});
const surface=studioTerrain(frame,grid,3);
close(surface.base+surface.datum,pad.base);
assert(surface.values[0]<surface.values[(GRID_SIZE-1)*GRID_SIZE],"north is downhill");
assert.equal(studioTerrain(frame,gap,3),null);
const studio=siteMeshes(frame,objects,building,sections,surface);
close(part(studio,"trunk").hits[0].info.ground+surface.datum,trunk.hits[0].info.ground);
close(part(studio,"object","solar_panel").hits[0].info.ground+surface.datum,pad.base);
console.log("Ground sampling, missing data, building, panel, tree and driveway alignment passed.");

if (process.argv.includes("--register")) {
  async function site(address,addressUuid) {
    const found=resolveAddress(new URLSearchParams({address:String(address),addressUuid}));
    assert.equal(found.address?.uuid,addressUuid);
    const details=await addressDetails(found.address,true,found.district);
    return {address:found.address,elevation:details.mapping?.elevation};
  }
  const data=await site(29790,"32db808e-1bd3-454c-a020-8512ee05b6e5");
  const hill=data.elevation;
  assert(hill);
  assert.equal(addressSuggestions("27 Cambridge Rd")[0].preview.grade,hill.grade);
  close(hill.grade,9.73,.25);
  assert.equal(downhill(hill.bearing),"NNE");
  const path=hill.profiles[0];
  assert.match(path.street,/Cambridge Road/i);
  close(path.length,39.57,.15);
  close(profileDrop(path),3.85,.2);
  const raw=elevationGrid(data.address,180,hill.version);
  const values=new Int16Array(raw.buffer,raw.byteOffset+12,(raw.length-12)/2);
  const raster={x:raw.readInt32LE(),y:raw.readInt32LE(4),size:raw.readInt32LE(8),values};
  for (const [i,[lon,lat]] of path.ends.entries()) {
    close(localGround(raster,{lat,lon})(0,0),path.samples[i ? path.samples.length-1 : 0],.02);
  }
  const p=groundPixel(data.address);
  const tile=elevationTile(16,Math.floor(p.x/256),Math.floor(p.y/256),hill.version);
  assert.equal(Buffer.from(tile).toString("hex",0,8),"89504e470d0a1a0a");
  assert(!elevationGrid(data.address,180,"stale"));
  assert(!elevationGrid({lon:0,lat:0},180,hill.version));
  const items=elevationItems(hill,data.address);
  const csv=profileCsv(data,path).trim().split("\r\n");
  assert.equal(csv.length,path.samples.length+1);
  assert.match(csv[1],/,0,145\./);
  assert(csv.at(-1).includes(","+path.length+","));
  const exported=featureCollection(data,items);
  assert.deepEqual(exported.features[0].properties.groundMetresAhd,path.samples);
  assert.equal(exported.features[0].geometry.coordinates[0].length,2);
  for (const [metric,expected] of [["grade",hill.grade],["elevation",hill.mean],["relief",hill.high-hill.low]]) {
    const area=await areaSnapshot(metric,"MOOROOLBARK");
    close(area.rows.find(r=>r.uuid===data.address.uuid).value,expected,.01);
  }
  const second=await site(50998190,"vicmap-addr-50998190");
  assert(profileDrop(second.elevation.profiles[0])<0,"Sheldon rises from the street");
  const third=await site(15912,"9be74790-58d5-40fb-ba20-75230b9c8a56");
  assert(third.elevation.grade>10 && !third.elevation.profiles[0].street);
  assert.equal((await site(2027,"5d231741-7bdc-40ae-9645-de8db2bb10e8")).elevation,undefined);
  console.log("Registered ground checks passed for Cambridge Road, Sheldon Avenue, Ringwood and an unsupported site.");
}

// Optional exhaustive pass through the app's own identity checks and property joins.
// Sample the raw grid again at the exported coordinates, including holes and tile seams.
if (process.argv.includes("--coverage")) {
  const { addressCatalogue, propertyMapping, isDistrictAddress, districtFile }=out.exports;
  const counts={records:0,estimated:0,profiles:0,street:0,directed:0,boundaries:0,lines:0,samples:0,tooWide:0};
  const seen=new Set();
  const releases=new Set();
  let worst=0;
  for (const {address} of addressCatalogue().rows) {
    if (++counts.records%5000===0) console.log("Checked",counts.records,"address records");
    const mapping=propertyMapping(address,isDistrictAddress(address.uuid) ? districtFile : undefined);
    const site=mapping?.elevation;
    if (!site) continue;
    counts.estimated++;
    releases.add(site.version);
    if (site.bearing!=null) counts.directed++;
    if (site.profiles.length) counts.profiles++;
    if (site.profiles.some(p=>p.street)) counts.street++;
    const lots=mapping.outlines.features.filter(feature=>feature.properties.role==="property");
    assert.equal(lots.length,1,address.uuid);
    const key=JSON.stringify(lots[0].geometry);
    if (seen.has(key)) continue;
    seen.add(key);
    counts.boundaries++;
    for (const line of site.profiles) {
      const [[a,b],[c,d]]=line.ends;
      const centre={lon:(a+c)/2,lat:(b+d)/2};
      const origin=groundPixel(centre);
      const width=Math.ceil(line.length+4);
      if (width>1100) { counts.tooWide++; continue; }
      const raw=elevationGrid(centre,width,site.version);
      assert(raw,"Missing grid for "+address.uuid);
      const values=new Int16Array(raw.buffer,raw.byteOffset+12,(raw.length-12)/2);
      const sample=localGround({x:raw.readInt32LE(),y:raw.readInt32LE(4),size:raw.readInt32LE(8),values},centre);
      counts.lines++;
      for (const [i,z] of line.samples.entries()) {
        const t=i/(line.samples.length-1);
        const p=groundPixel({lon:a+t*(c-a),lat:b+t*(d-b)});
        const actual=sample((p.x-origin.x)*origin.step,(origin.y-p.y)*origin.step);
        assert(actual!==null,"Unsupported sample for "+address.uuid);
        worst=Math.max(worst,Math.abs(actual-z));
        counts.samples++;
      }
    }
  }
  console.log(JSON.stringify({releases:[...releases],...counts,maxDifferenceMetres:worst}));
  assert.equal(releases.size,1,"Expected a single installed terrain release");
  assert(counts.samples>0 && worst<.025,"Stored profiles should agree with the centimetre grid");
}
