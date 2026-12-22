// Synthetic, offline explorer checks. --register also samples the read-only local releases.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { buildSync } from "esbuild";
import * as three from "three";

const require = createRequire(import.meta.url);
const modules = ["explorer/display","explorer/geometry","explorer/plan","explorer/scans",
  "explorer/street","explorer/street-read","explorer/index-read","address-details","property-register"];
const code = buildSync({
  stdin: { contents: modules.map(name => 'export * from "./src/lib/'+name+'"').join("\n"), resolveDir: process.cwd() },
  platform: "node", format: "cjs", packages: "external", bundle:true, write:false,
}).outputFiles[0].text;
const out = {exports:{}};
new Function("module","exports","require",code)(out,out.exports,name=>name==="three" ? three : require(name));
const { areaOf, areaSnapshot, boundStudy, comparisonLink, csv, defaultItem, displayOutlines, explorerLink, featureCollection,
  filterLayer, itemCsv, localPoint, coversPlan, streetBounds, surveyFrame, mapLink, metricLayer, rankedPhotos, contextPhotos, streetForGeometry,
  streetItems, surveyItems, uniqueSites, addressQuery, propertyMapping, indexedSite } = out.exports;
const close = (x,y,eps=.00001) => assert(Math.abs(x-y)<eps, x+" differs from "+y);
const address = { id:29790, uuid:"32db808e-1bd3-454c-a020-8512ee05b6e5", full_address:"27 CAMBRIDGE ROAD, Mooroolbark VIC 3138",
  lon:145.3125228881836, lat:-37.79043960571289, state:"VIC", suburb:"Mooroolbark" };
const centre = [address.lon,address.lat];
const url = new URL(explorerLink(address,"street"),"http://localhost");
assert.equal(addressQuery(url.searchParams).id,address.uuid);
assert(addressQuery(new URLSearchParams({address:"1x"})).error);
assert(addressQuery(new URLSearchParams({address:"1",addressUuid:"../"})).error);
assert.equal(new URL(mapLink({ address },true,true),url).searchParams.get("street"),"1");
const front = [centre,[centre[0]+.0001,centre[1]]];
const frontage = { name:"Example St", front, length:8.8, strip:null, reading:"unresolved", roadId:1 };
const line = streetItems([frontage],address)[0];
assert.equal(line.shape,"line");
assert.equal(line.width,undefined);
assert.equal(line.area,undefined);
const roadEdge = front.map(([x,y])=>[x,y-.00004]);
const strip = { outline:[...front,roadEdge[1],roadEdge[0],front[0]],roadEdge,width:4.45,area:39.16,
  crossingOutlines:[],crossings:[],path:null };
const street = [frontage,{...frontage,strip,reading:"estimated"}];
const [first,second] = streetItems(street,address);
assert.equal(defaultItem([first,second],"street"),second);
assert.equal(defaultItem([first],"street"),first);
const mapped = { type:"FeatureCollection",features:[] };
const display = displayOutlines({street,outlines:mapped},address.uuid);
assert.equal(mapped.features.length,0);
assert.equal(display.features[1].properties.id,second.key);
assert.equal(new URL(explorerLink(address,"street",second.key),url).searchParams.get("item"),second.key);
assert.deepEqual(display.features.map(f=>f.geometry.type),["LineString","Polygon"]);
assert.equal(displayOutlines({outlines:mapped}),mapped);
const tree = { kind:"tree",group:"trees",key:"a",label:"Tree",rings:[[[-2,-2],[2,-2],[2,2],[-2,2]]],
  lotShare:.8,stripShare:.2,model:{height_m:4,base_m:0,height_source:"class-prior"},holes:[] };
tree.ring = tree.rings[0];
const [point] = surveyItems([{ufi:"test",height:null,lat:address.lat,lon:address.lon,radius:1.8}],true,address);
const [onLot] = surveyItems([{ufi:"test2",height:4,lat:address.lat,lon:address.lon}],false,address);
const items = [first,second,point,tree,onLot];
assert.equal(point.height,undefined);
assert.deepEqual(filterLayer(items,"street"),[first,second,point,tree]);
assert.deepEqual(filterLayer(items,"survey"),[point,onLot]);
assert.equal(areaOf(tree.rings),16);
const entry = { one:{aerial:7},nearby:{aerial:6},prior:4,centre:address,radius:Math.sqrt(16/Math.PI) };
assert.equal(boundStudy(entry,tree,address).one.aerial,7);
assert.equal(boundStudy(entry,{...tree,reviewed:true},address),undefined);
assert.equal(boundStudy({...entry,prior:5},tree,address),undefined);
assert.equal(boundStudy({...entry,radius:5},tree,address),undefined);
assert.equal(boundStudy(entry,tree,{...address,lat:address.lat+.00001}),undefined);
const row = {surface:1,value:0};
assert.deepEqual(uniqueSites([row,row,{surface:2,value:null}],"survey"),[row]);
assert.equal(uniqueSites([row,row],"solar").length,2);
assert.equal(metricLayer("aerialRoof"),"roofs");
assert.equal(metricLayer("green"),"street");
assert.equal(new URL(comparisonLink(address,"green"),url).searchParams.get("cover"),"1");
assert.equal(new URL(comparisonLink(address,"solar"),url).searchParams.get("metric"),"solar");
assert.equal(defaultItem([{kind:"car"}],"objects","solar"),undefined);
const pool={kind:"pool"};
assert.equal(defaultItem([{kind:"road"},pool],"ground","pool"),pool);
assert.equal(csv([['=unsafe',' +cmd','with "quotes"',-2]]),'"\'=unsafe","\' +cmd","with ""quotes""",-2\r\n');
const data = {address};
assert.match(itemCsv(data,[point]),/Vicmap Tree Urban/);
const {features} = featureCollection(data,items);
assert.equal(features.length,items.length);
assert.deepEqual(features.map(f=>f.geometry.type),["LineString","Polygon","Point","Polygon","Point"]);
assert(!("segments" in features[1].properties));
assert(second.segments, "export does not remove source geometry");
for (const [x,y] of features[1].geometry.coordinates[0]) {
  const [a,b] = localPoint(address,x,y);
  assert(second.rings[0].some(([u,v])=>Math.hypot(u-a,v-b)<.00001));
}
close(features[2].geometry.coordinates[0],address.lon);
close(features[2].geometry.coordinates[1],address.lat);
// The best house crop clips the kerb. Auto background should use a wider
// image and only fill the remaining space with a matching provider.
const photo=(name,width,dx,provider="esri")=>({
  scene:name,sha:name,provider,width,height:80,pixelToMeters:[[1,0],[0,-1],[dx,40]],
});
const narrow=photo("narrow",18,-9), wide=photo("wide",44,-22);
const same=photo("neighbour",18,21), other=photo("other",120,-60,"google");
assert.equal(rankedPhotos([narrow,wide],[[0,0],[1,-16],[12,0]])[0],wide);
assert.deepEqual(contextPhotos([wide,same,other],wide,70,70,35,35,1),[same]);
assert.equal(coversPlan(narrow,[[0,0],[12,0]]),false);
assert.equal(coversPlan(wide,[[0,0],[12,0]]),true);
const bbox=streetBounds(address,250).split(",").map(Number);
for(const i of [0,2]) {
  const corner=localPoint(address,bbox[i],bbox[i+1]);
  close(corner[0],i===0?-430:430);
  close(corner[1],i===0?-430:430);
}
// The pin and mark share the aerial frame. Reserve space for the longest
// local label, the right-hand controls and the scale in both orientations.
for(const [w,h] of [[274,356],[345,377],[420,445],[659,540],[659,713]]) {
  for(let a=0;a<360;a+=5) for(const length of [8.59,42.39,211.44,249.975]) {
    const x=Math.sin(a*Math.PI/180)*length,y=Math.cos(a*Math.PI/180)*length;
    const {scale,shift}=surveyFrame({w,h},[x,y]);
    const run=scale*length;
    assert(run>=97 && run<=340.001);
    for(const sign of [-1,1]) {
      const px=w/2+shift+sign*scale*x/2,py=h/2-sign*scale*y/2;
      assert(px-44>=20 && px+44<=w-60 && py-38>=69 && py+38<=h-69);
    }
  }
}
const sandbox=mkdtempSync(path.join(tmpdir(),"addr-frontage-"));
try {
  const file=path.join(sandbox,"current.sqlite");
  assert.equal(streetForGeometry("lot",file),undefined);
  const db=new DatabaseSync(path.join(sandbox,"street-frontages.sqlite"));
  db.exec("PRAGMA user_version=1; CREATE TABLE street(key TEXT PRIMARY KEY,details TEXT)");
  db.prepare("INSERT INTO street VALUES(?,?)").run(createHash("sha256").update("lot").digest("hex"),JSON.stringify(street));
  db.close();
  assert.equal(streetForGeometry("lot",file).length,2);
  assert.equal(streetForGeometry("other",file),undefined);
  const root=process.cwd();
  try {
    process.chdir(sandbox);
    mkdirSync("data/property-register",{recursive:true});
    mkdirSync("docs/mooroolbark-residential",{recursive:true});
    const decisions="docs/mooroolbark-residential/reviewed-land-use.json";
    writeFileSync(decisions,"original");
    const index=new DatabaseSync("data/property-register/explore.sqlite");
    index.exec(`PRAGMA user_version=1;
      CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT);
      CREATE TABLE address(id,uuid,name,lat,lon,suburb,status,surface,metrics);
      CREATE TABLE site(surface,lot,street);`);
    const meta=index.prepare("INSERT INTO metadata VALUES(?,?)");
    for (const key of ["register","district","survey","streets"]) meta.run(key,"null");
    meta.run("decisions",JSON.stringify(createHash("sha256").update("original").digest("hex")));
    index.prepare("INSERT INTO address VALUES(?,?,?,?,?,'MOOROOLBARK','',1,?)")
      .run(address.id,address.uuid,address.full_address,address.lat,address.lon,JSON.stringify({strip:75,aerialRoof:120}));
    index.close();
    assert.equal((await indexedSite(address,null)).metrics.aerialRoof,120);
    writeFileSync(decisions,"changed footprint eligibility");
    assert.deepEqual((await indexedSite(address,null)).metrics,{strip:75});
    await assert.rejects(()=>areaSnapshot("aerialRoof","ALL"),/Source changed/);
    assert.equal((await areaSnapshot("strip","ALL")).rows[0].value,75);
  } finally { process.chdir(root); }
} finally {
  rmSync(sandbox,{recursive:true,force:true});
}
console.log("Passed street selection, scoped features, source binding, shared sites, georeferenced photos and exports.");
if (process.argv.includes("--register")) {
  const mapping=propertyMapping(address);
  assert(mapping?.street?.length);
  const extra=await indexedSite(address,mapping);
  assert.equal(extra.street.length,6);
  assert.equal(extra.lot.length,14);
  close(extra.metrics.frontage,35.2,.02);
  close(extra.metrics.width,26.5,.02);
  assert.equal(extra.metrics.strip, mapping.street[0].strip.area);
  assert.equal(extra.metrics.streetTrees,extra.street.length);
  const local=await areaSnapshot("strip","ALL");
  assert.equal(local.rows.find(r=>r.id===address.id)?.value,extra.metrics.strip);
  assert.equal(local.rows.find(r=>r.id===25070)?.value,null,"unclear road edge");
  assert.equal(local.rows.find(r=>r.id===29839)?.value,null,"service lane");
  const district=await areaSnapshot("aerialRoof","MOOROOLBARK-VICMAP");
  assert(district.rows.every(r=>r.uuid==="vicmap-addr-"+r.id));
  assert(district.rows.find(r=>r.id===50998190)?.value>0);
  assert.equal(local.otherArea,undefined);
  const solar=await areaSnapshot("solar","MOOROOLBARK-VICMAP");
  assert(solar.rows.every(r=>r.value===null));
  assert.equal(solar.otherArea.suburb,"MOOROOLBARK");
  const available=await areaSnapshot("solar",solar.otherArea.suburb);
  assert.equal(available.rows.filter(r=>r.value!=null).length,solar.otherArea.count);
  console.log(local.rows.length,"local records and",district.rows.length,"separate district records.");
}
