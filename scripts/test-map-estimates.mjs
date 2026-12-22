// Read-only synthetic regression checks. --register also checks the actual
// georeferenced Cambridge Road scan and the saved/Studio alternatives.
import assert from "node:assert/strict";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { createRequire } from "node:module";
import { buildSync } from "esbuild";
import * as three from "three";

const require = createRequire(import.meta.url);
const code = buildSync({
  stdin: {
    contents: ["map-estimates/catalogue", "map-estimates/coverage", "map-estimates/mesh",
      "map-estimates/read", "map-estimates/plan", "map-estimates/display", "map-estimates/snapshot", "map-estimates/vicmap", "map-estimates/site",
      "map-estimates/tree-prediction", "address-scene-roof", "property-roof", "property-register", "roof-surface", "studio-site"]
      .map(name => `export * from "./src/lib/${name}"`).join("\n"),
    resolveDir: process.cwd(),
  },
  platform: "node", format: "cjs", packages: "external", bundle: true, write: false,
}).outputFiles[0].text;
const out = { exports: {} };
new Function("module", "exports", "require", code)(out, out.exports, name => name === "three" ? three : require(name));
const { roofUV, insidePhoto, registerScan, combineScans, chooseFrames, Footprints, planModels, buildMapMeshes, MapModels,
  registration, propertyRoof, readNeighbourhood, buildingSurface, planArea, roofMeasurements, matchHeights, treePoints } = out.exports;
const { siteObjects, siteMeshes, studioFrame } = out.exports;
const close = (n, expected, epsilon = 1e-6) => assert(Math.abs(n - expected) < epsilon, n + " != " + expected);
const origin = { lon: 145.3, lat: -37.8 };
const square = (x, y, d) => [[x,y],[x+d,y],[x+d,y+d],[x,y+d]];

const index = new Footprints();
index.add({ ring: square(-5,-5,10), holes: [square(-3,-3,6)] });
assert(!index.match({ ring: square(-2,-2,4), holes: [] }), "a building in a courtyard is separate");
assert(!index.match({ ring: square(5.1,0,2), holes: [] }), "neighbours do not disappear at a fixed radius");
assert(index.match({ ring: square(-5,-5,2), holes: [] }), "a clipped copy of a roof is hidden");

const model = { height_m: 4, base_m: 0, height_source: "class-prior", color: "#609363" };
const object = (id, kind, ring, edits = {}) =>
  ({ id, kind, ring, status: "candidate", model, geometry_reviewed: false, ...edits });
const roof = object("home", "building", square(25,25,30), {
  roof_type: "gabled", roof_parts: [
    { ring: [[-25,-25],[5,-25],[5,-10],[-25,-10]], z: [4,4,7,7] },
    { ring: [[-25,-10],[5,-10],[5,5],[-25,5]], z: [7,7,4,4] },
  ],
});
const trees = [
  object("tree", "tree", square(60,60,12)), object("clipped", "tree", square(0,35,10)),
  object("hole", "tree", square(65,15,15), { holes: [square(70,20,3)] }),
  object("partial", "car", square(65,37,6), { visibility: "occluded" }),
];
const bank = object("bank", "solar_panel", square(30,30,4), { parent_id: roof.id, model: { ...model, height_m: .12 } });
const seed = {
  id: "one", image_sha256: "a".repeat(64), model_signature: "b".repeat(64), image_width: 100, image_height: 100,
  centroid: origin, pixel_to_meters: [[1,0],[0,1],[-50,-50]],
  scans: Object.fromEntries(["tree","car","building","solar_panel"].map(k => [k, { status: "complete" }])),
  objects: [roof, ...trees, bank, { ...bank, id: "outside", ring: square(54,32,5) },
    object("incomplete", "building", square(0,50,12)), object("superseded", "car", square(60,12,4), {status:"superseded"})],
};
const frame = {
  scene: seed.id, signature: seed.model_signature, image_sha: seed.image_sha256, west:-50, east:50,
  north:50, south:-50, resolution:.12, classes:4,
};
const review = { objects:seed.objects, model_signature:seed.model_signature, revision:1 };
// Isolate the read cache from real scene storage and exercise live revision changes.
const fakeRoot = mkdtempSync(path.join(tmpdir(), "map-snapshot-"));
try {
  const local = { exports:{} };
  new Function("module", "exports", "require", "process", code)(local,local.exports,
    name=>name==="three"?three:require(name),{...process,cwd:()=>fakeRoot});
  const dir=path.join(fakeRoot,"data/scenes",seed.id);
  mkdirSync(dir,{recursive:true});
  writeFileSync(path.join(dir,"latest.json"),JSON.stringify({...seed, property_roofs:["unused"]}));
  const read=()=>local.exports.mapSnapshot(seed.id);
  const [first,second]=await Promise.all([read(),read()]);
  assert.equal(first,second);
  assert(!first.review && !("property_roofs" in first.model));
  const file=path.join(dir,"review.json");
  writeFileSync(file,JSON.stringify({...review,history:[review]}));
  const changed=await read();
  assert.equal(changed.review.revision,1);
  assert(!("history" in changed.review));
  writeFileSync(file,"{");
  await assert.rejects(read);
  writeFileSync(file,JSON.stringify({...review,revision:2}));
  assert.equal((await read()).review.revision,2);
  await assert.rejects(()=>local.exports.mapSnapshot("../elsewhere"));
  assert.deepEqual(treePoints(origin,path.join(fakeRoot,"missing.sqlite")),[]);

  const { DatabaseSync } = await import("node:sqlite");
  const surveyFile = path.join(fakeRoot,"survey.sqlite");
  const db = new DatabaseSync(surveyFile);
  try {
    db.exec("PRAGMA user_version=1; CREATE TABLE provenance(details TEXT); CREATE TABLE tree(ufi, lon, lat, radius, height)");
    const data = {
      source:"https://discover.data.vic.gov.au/dataset/vicmap-vegetation-tree-urban-point",
      sourceId:"ANZVI0008103701", sourceDates:["2019-10-23","2019-11-05"],
      heightId:"ANZVI0008103503", heightDates:["2017-11-28","2018-10-27"],
      bounds:[145,-38,146,-37],
    };
    db.prepare("INSERT INTO provenance VALUES (?)").run(JSON.stringify(data));
    db.prepare("INSERT INTO tree VALUES (?,?,?,?,?)").run("a".repeat(32),origin.lon,origin.lat,3,8);
    assert.equal(treePoints(origin,surveyFile).length,1);
    for (const invalid of [{heightDates:["2020","2021"]},{sourceId:"other"},{bounds:null},
      {bounds:[146,-38,145,-37]}, {bounds:[145,-38,146,-37.9]}]) {
      db.prepare("UPDATE provenance SET details=?").run(JSON.stringify({...data,...invalid}));
      assert.deepEqual(treePoints(origin,surveyFile),[]);
    }
  } finally { db.close(); }
} finally {
  rmSync(fakeRoot,{recursive:true,force:true});
}
const registered = registerScan(origin, frame, seed, review);
assert(registered);
assert(!registerScan(origin, frame, seed, {...review,model_signature:"stale"}));
assert(!registerScan(origin, {...frame,image_sha:"c".repeat(64)}, seed, null));
assert(!registerScan(origin, frame, {...seed,pixel_to_meters:[[0,0],[1,1],[0,0]]}, null));
const other = registerScan(origin, {...frame,scene:"two"}, {...seed,id:"two"}, null);
const data = await combineScans(origin,[registered,other],[],[seed.id]);
assert.equal(data.roofs.length,1);
assert.equal(data.objects.length,6);
assert.equal(data.objects.find(o=>o.id==="tree").scene,seed.id);
for (const name of ["partial", "hole", "clipped"]) assert(data.objects.find(o=>o.id===name).footprintOnly);
const veto = registerScan(origin, frame, seed, {...review,objects:[{...roof,status:"rejected"}]});
assert.equal((await combineScans(origin,[other,veto],[],[])).roofs.length,0);
const weak = { ...bank, id:"possible", model:{...bank.model, width_m:2, length_m:2.1, area_m2:4} };
const pavement = { ...model, area_m2:25, color:"#97979b" };
const water = { ...pavement, color:"#477498" };
const extra = registerScan(origin, frame, {
  ...seed,
  scans: {...seed.scans, water:{status:"complete"}, pool:{status:"complete"}},
  objects: [
    roof, weak, {...weak, id:"known", status:"confirmed", geometry_reviewed:true,ring:square(40,43,2)},
    object("grey","pool",square(77,15,5), {model:pavement}),
    object("dark-circle","pool",square(10,20,4), {model:{...pavement,color:"#4b575b"},score:.75}),
    object("fragment","car",square(10,40,2), {model:{...model,width_m:1.5,length_m:1.9,area_m2:2.2}}),
    object("blue","pool",square(78,25,5), {model:water}),
    object("copy","water",square(78,25,5), {model:water}),
    object("verified","water",square(78,35,5), {status:"confirmed",geometry_reviewed:true,model:pavement}),
  ],
}, null);
const dense = registerScan(origin,frame,{...seed,objects:Array.from({length:551},(_,i)=>
  object("dense-"+i,"tree",square(4+i%24*3.8,4+Math.floor(i/24)*3.8,3)))},null);
const displayOnly = await combineScans(origin,[dense],[],[]);
const forProperty = await combineScans(origin,[dense],[],[],"property");
assert(displayOnly.limited && displayOnly.objects.length===550,"map keeps its rendering budget");
assert(!forProperty.limited && forProperty.objects.length===551,"the server can intersect the full set with a lot and strip");
const details = await combineScans(origin,[extra],[],[]);
assert(!details.objects.some(o=>o.id==="grey"),"no water volume over unverified grey pavement");
assert(!details.objects.some(o=>["dark-circle","fragment"].includes(o.id)));
assert(details.objects.some(o=>o.id==="verified"),"reviewed geometry takes priority over colour");
assert.equal(details.objects.filter(o=>["copy","blue"].includes(o.id)).length,1);
assert.deepEqual(details.objects.filter(o=>o.possibleFixture).map(o=>o.id),["possible"]);
const shifted = { ...origin, lon:origin.lon+.0003, lat:origin.lat+.00015 };
const roll = {...seed,pixel_to_meters:[[.1,.04],[.03,-.12],[-5,6]]};
const captured = registerScan(shifted,frame,roll,null).photo;
const {scale,dx,dy}=registration(origin,shifted.lon,shifted.lat);
const uv = roofUV([dx+scale*(.1*15+.03*60-5),dy+scale*(.04*15-.12*60+6),12],captured);
close(uv[0],.15);close(uv[1],.60);
assert(insidePhoto(dx+scale*(.1*15+.03*60-5),dy+scale*(.04*15-.12*60+6),captured,1));
assert(!insidePhoto(dx-4.9*scale,dy+9.9*scale,captured,0),"a rotated frame does not own its bounding box");
assert.equal(roofUV([900,900,12],captured),null);
const list = Array.from({length:60},(_,i)=>({...frame,scene:String(i)}));
const distant = {...frame,scene:"east",east:140,west:55};
const chosen = chooseFrames([...list,distant],["50"],[]);
assert(chosen.length<=14 && chosen[0].scene==="50" && chosen.includes(distant));

const input={origin,data,selected:null,records:[],experimental:false,coverage:[]};
const tree=data.objects.find(o=>o.id==="tree");
const point={xy:[16,16],ufi:"source",height:14,radius:6};
const [matched]=matchHeights([tree],[point]);
assert.deepEqual(matched.vicmap,{height:14,ufi:"source"});
assert(!tree.vicmap && matched.model===tree.model,"a comparison must preserve the source model");
for (const points of [
  [{...point,xy:[25,16]}], [{...point,xy:[10.1,16]}], [{...point,radius:2}],
  [{...point,height:0}], [point,{...point,ufi:"second",height:null}],
]) assert(!matchHeights([tree],points)[0].vicmap);
for (const t of [
  {...tree,footprintOnly:true}, {...tree,holes:[square(15,15,2)]},
  {...tree,model:{...tree.model,height_verified:true}}, {...tree,model:{...tree.model,height_source:"edited"}},
]) assert(!matchHeights([t],[point])[0].vicmap);
assert(!matchHeights([tree,{...tree,id:"second"}],[point]).some(o=>o.vicmap),"one point cannot raise two crowns");

// The development estimator must be able to predict without its own historical
// match, and must not acquire an input from the height it is trying to predict.
{
  const { estimateFrame, predictTreeHeight } = out.exports;
  const trained = {
    version: "vicmap-crown-v2", method: "local-size",
    mapScale: { method: "other-crown-median", minOthers: 5 },
    range: [1, 7], bounds: [145.294, -37.8055, 145.3564, -37.7555], annulus: [8, 24],
    curves: [
      { context: 0, radii: [1, 7], percentiles: [[2, 5], [3, 9], [5, 12]] },
      { context: 6, radii: [1, 7], percentiles: [[3, 6], [5, 11], [7, 14]] },
    ],
  };
  assert.deepEqual(predictTreeHeight(trained, { radius: 4, neighbours: 2, sum_r2: 18 }),
    { low: 4, height: 7, high: 9.5 });
  for (const radius of [0, 8, NaN]) assert.equal(predictTreeHeight(trained, { radius, neighbours: 0, sum_r2: 0 }), null);
  const frame = Array.from({ length: 6 }, (_, i) => ({ ...tree, reviewed: false, id: "c"+i,
    ring: square(i*16-3, -3, 6), holes: [] }));
  const radius = 6 / Math.sqrt(Math.PI);
  const points = frame.map(({ id }, i) => ({ ufi: id, xy: [i*16, 0], radius: radius*.8, height: i+5 }));
  const estimate = (ps, objects = frame, originAt = origin) =>
    estimateFrame(trained, originAt, objects, ps).get(objects[0]);
  const row = estimate(points);
  close(row.inputs.radius, radius);
  close(row.scale, .8);
  close(row.centre.lon, origin.lon);
  close(row.centre.lat, origin.lat);
  assert.equal(row.others, 5);
  assert.equal(row.inputs.neighbours, 1);
  assert(row.prediction);
  assert.deepEqual(estimate(points.slice(1)), row, "same result with no target survey point");
  assert.deepEqual(estimate(points.map(p => ({ ...p, height: 40 }))), row);
  assert.deepEqual(estimate([{ ...points[0], radius: radius*1.3 }, ...points.slice(1)]), row);
  assert.equal(estimate(points.slice(0,5)).prediction, null, "never use self to reach five other anchors");
  assert.equal(estimate(points, [...frame.slice(0,5), { ...frame[5], scene: "foreign" }]).prediction, null);
  assert.equal(estimate([...points, { ...points[1], ufi: "second" }]).prediction, null);
  assert.equal(estimate(points, frame, { ...origin, lon: 145.29401 }), undefined);
  assert.throws(() => estimateFrame({ ...trained, version: "unknown" }, origin, frame, points));
  for (const first of [{...frame[0],reviewed:true}, {...frame[0],footprintOnly:true},
    {...frame[0],model:{...tree.model,height_verified:true}}, {...frame[0],model:{...tree.model,height_source:"edited"}}]) {
    assert.equal(estimate(points, [first,...frame.slice(1)]), undefined);
  }
  const move = ([x,y]) => [dx + x*scale, dy + y*scale];
  const panned = estimate(points.map(p => ({ ...p, xy: move(p.xy) })),
    frame.map(o => ({ ...o, ring: o.ring.map(move) })), shifted);
  close(panned.inputs.radius, row.inputs.radius);
  close(panned.scale, row.scale);
  assert.equal(panned.prediction.height, row.prediction.height);
}
const yard = { ...origin, width:80, parcel:[square(-20,-20,25), square(-10,-10,6)] };
const outlines = { features:[{ properties:{role:"canopy",scene:tree.scene,id:tree.id} }] };
const cars = [square(-18,-18,4),square(-9,-9,3),square(4,-8,5)].map((ring,i)=>({
  ...tree, kind:"car", id:"car"+i, ring,
}));
const context = siteObjects(yard,outlines,{ ...data,objects:[
  matched, {...matched,scene:"other"}, {...matched,footprintOnly:true}, ...cars,
] });
assert.deepEqual(context.map(o=>o.id),[matched.id,"car0"],"keep the selected crown, exclude partial, duplicate, courtyard and neighbouring objects");
assert.deepEqual(siteObjects({...yard,width:34},outlines,data).filter(o=>o.kind==="tree"),[]);
assert.deepEqual(siteObjects(yard,undefined,data),[]);
assert.deepEqual(siteObjects(yard,outlines,null),[]);
assert.deepEqual(siteMeshes(yard,context,null,null).counts,{tree:1,car:1});
const plan=planModels(origin,data,null,[],false);
assert.equal(plan.roofs.length,1);
assert(plan.roofs[0].registered);
const mounted=plan.objects.find(o=>o.id==="bank");
assert(mounted?.mounted.length && mounted.elevation>4.2 && mounted.tilt>10);
assert(!plan.objects.some(o=>o.id==="outside"),"unmounted array is not displayed on the lawn");
const crossing = {...data.objects.find(o=>o.id==="bank"),ring:square(-15,-14,8),id:"crossing"};
const absolute = {...crossing,id:"rack",model:{...mounted.model,placement:"absolute",base_m:9,solar:{tilt_deg:15}}};
const supports = planModels(origin,{...data,objects:[crossing,absolute]},null,[],false);
const [patch,rack] = supports.objects;
assert(patch.roofPatch && !patch.elevation && patch.tilt==null);
for (let i=0;i<patch.mounted.length;i+=3)
  close(patch.mounted[i+2],7-Math.abs(patch.mounted[i+1]+10)*.2+.035,.00005);
close(rack.tilt,15);
assert(rack.elevation>9 && !rack.roofPatch);
const mesh=buildMapMeshes(input);
assert.equal(mesh.counts.tree,3);
assert.equal(mesh.counts.car,1);
assert.equal(mesh.counts.solar_panel,1);
assert.equal(mesh.batches.filter(b=>b.role==="crown").flatMap(b=>b.hits).length,1);
assert(mesh.batches.every(b=>b.positions.every(Number.isFinite)&&b.colors.length===b.positions.length));
const crown = mesh.batches.find(b=>b.role==="crown");
assert(crown.indices?.length && crown.normals.every(Number.isFinite));
let projectedArea=0;
for(let i=0;i<crown.indices.length;i+=3){
  const [a,b,c]=Array.from(crown.indices.slice(i,i+3),j=>crown.positions.slice(3*j,3*j+3));
  projectedArea+=Math.abs((b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]))/2;
}
close(projectedArea,2*144,.001); // One upper and one lower shell, same source polygon.
const view = new MapModels(()=>{});
view.install(mesh);
const camera = new three.Matrix4().makeOrthographic(-50,50,50,-50,.1,100)
  .multiply(new three.Matrix4().makeTranslation(0,0,-50));
assert.equal(view.pick(camera,16/50,16/50)?.id,"tree");
const params={kinds:["solar_panel"],edges:true,texture:false,canopyOpacity:60};
view.setDisplay(params);
assert(!view.pick(camera,16/50,16/50));
assert.equal(view.pick(camera,-18/50,-18/50)?.id,"bank");
const bankGeometry=view.group.children.find(c=>c.name==="solar_panel/object").geometry;
view.setDisplay({...params,kinds:[]});
assert(view.group.children.every(c=>!c.visible));
view.setDisplay({...params,kinds:["tree","solar_panel"]});
assert.equal(view.group.children.find(c=>c.name==="solar_panel/object").geometry,bankGeometry);
view.clear();
assert.equal(view.group.children.length,0);
const historical=buildMapMeshes({...input,data:{...data,objects:[matched]}});
view.install(historical);
const canopy=view.group.children.find(o=>o.name==="tree/crown");
const position=canopy.geometry.getAttribute("position"), original=position.array.slice();
const withTree={...params,kinds:["tree"]};
view.setDisplay({...withTree,historicalHeights:true});
const high=view.pick(camera,16/50,16/50);
close(high.point.z,14,.001);
assert(position.array.every((v,i)=>i%3===2 || v===original[i]),"LiDAR changes only Z");
view.setDisplay({...withTree,historicalHeights:false});
assert.deepEqual(position.array,original,"restore every crown coordinate exactly");
close(view.pick(camera,16/50,16/50).point.z,tree.model.height_m,.001);
view.clear();

// A single merged mask can span a wetland. Record the plan once and allow
// historical markers without inventing one trunk or treating dots as matches.
{
  const patch = object("grove","tree",square(12,12,70),{
    model:{ ...model, area_m2:4900, height_m:24 },
  });
  const survey = [{ ...point,xy:[-15,-15] }, { ...point,ufi:"other",xy:[-9,-9],height:8 }];
  const scan = obj => registerScan(origin,frame,{ ...seed,objects:[obj] },null);
  const collect = async obj => (await combineScans(origin,[scan(obj)],[],[seed.id])).objects[0];
  const grove = await collect(patch);
  assert(grove.canopyPatch && grove.footprintOnly);
  assert.equal(grove.model,patch.model);
  assert.equal(grove.model.height_m,24,"do not mutate the original estimate");
  assert(!matchHeights([grove],survey)[0].vicmap);
  assert(!matchHeights([grove],[{...point,xy:[-3,-3],radius:40}])[0].vicmap);
  for (const accepted of [
    {...patch,model:{...patch.model,height_verified:true}},
    {...patch,model:{...patch.model,height_source:"edited"}},
    {...patch,status:"confirmed",geometry_reviewed:true},
    {...patch,ring:square(20,20,12),model:{...patch.model,area_m2:144}},
  ]) {
    const item=await collect(accepted);
    assert(!item.canopyPatch && !item.footprintOnly);
  }
  const complete={left:-150,right:150,bottom:-150,top:150};
  assert.deepEqual(out.exports.patchHeights(grove,survey,complete),{count:2,low:8,high:14,median:11});
  assert.deepEqual(out.exports.patchHeights({...grove,holes:[square(-10,-10,3)]},survey,complete),
    {count:1,low:14,high:14,median:14});
  assert.equal(out.exports.patchHeights(grove,survey,{...complete,top:20}),undefined);
  assert.equal(out.exports.patchHeights(grove,[],complete),undefined);
  assert.equal(out.exports.patchHeights({...grove,ring:square(-125,-125,150)},survey,complete),undefined);
  const eligible = out.exports.surveyMarkers([...survey,{...point,height:null},{...point,height:47},
    {...point,xy:[144,144]}, {...point,height:NaN}, {...point,radius:null}]);
  assert.deepEqual(eligible,survey);
  const district={...data,objects:[grove],survey};
  const strong=buildMapMeshes({...input,data:district});
  assert.equal(strong.counts.tree,1);
  assert.equal(strong.counts.tree_survey,2);
  const trees=strong.batches.filter(b=>b.kind==="tree");
  assert.deepEqual(trees.map(b=>b.role),["outline"]);
  assert(!trees[0].hits[0].info.height);
  assert(trees[0].hits[0].info.canopyPatch);
  view.install(strong);
  view.setDisplay(withTree);
  const target=view.pick(camera,-15/50,-15/50);
  assert(target.canopyPatch && target.point.z<.1);
  view.setDisplay({...params,kinds:["tree_survey"]});
  const measurement=view.pick(camera,-15/50,-15/50);
  assert.equal(measurement.survey.ufi,survey[0].ufi);
  assert.equal(measurement.kind,"tree_survey");
  close(measurement.point.z,14,.001);
  const screen={clientWidth:1000,clientHeight:800};
  const nearby=view.pick(camera,-15/50+.015,-15/50,screen);
  assert.equal(nearby.survey.ufi,survey[0].ufi);
  close(nearby.point.z,14);
  assert(!view.pick(camera,-15/50+.025,-15/50,screen));
  view.setDisplay({...params,kinds:[]});
  assert(!view.pick(camera,-15/50,-15/50,screen),"hidden tip is not pickable");
  assert(view.group.children.every(m=>!m.visible || !m.castShadow));
  view.clear();
  const siteSurvey=out.exports.siteSurvey(yard,district);
  assert.equal(siteSurvey.length,1,"ignore a point in the parcel courtyard");
  close(siteSurvey[0].xy[0],-15);
  close(siteSurvey[0].xy[1],-15);
  assert.deepEqual(siteMeshes(yard,[],null,null,null,siteSurvey).counts,{tree_survey:1});
  const slope=out.exports.meshBatches({origin,roofs:[],objects:[]},undefined,undefined,(x,y)=>x===-15?y+35:null,survey);
  assert.equal(slope.counts.tree_survey,1,"do not guess a ground height outside terrain coverage");
  const z=slope.batches[0].positions.filter((_,i)=>i%3===2);
  close(Math.min(...z),20);
  close(Math.max(...z),34);
}

console.log("Map estimates passed capture binding, frame selection, overlap, visibility, roof support, registration, layer isolation and picking.");

if (process.argv.includes("--register")) {
  const { DatabaseSync } = await import("node:sqlite");
  const db = new DatabaseSync("data/property-register/mooroolbark/current.sqlite", { readOnly: true });
  const address = db.prepare(`SELECT l.local_id id,l.local_uuid uuid,l.full_address,l.lon,l.lat,a.scene,a.object_id objectId,
    i.image_sha imageSha,i.signature FROM local_link l JOIN coverage c USING(pfi)
    JOIN aerial a ON a.id=c.aerial_id JOIN imagery i ON i.scene=a.scene
    WHERE c.address_result='both_sources' AND l.local_id=29790`).get();
  db.close();
  const { readAddressSceneRoof, propertyMapping } = out.exports;
  const capture = await readAddressSceneRoof(address,address);
  const mapping = propertyMapping(address);
  const records = JSON.parse(readFileSync("public/address-roofs.json","utf8"));
  const result = propertyRoof(address,records,capture.roof,mapping.outlines);
  const neighbourhood = await readNeighbourhood({lon:address.lon,lat:address.lat}, [mapping.canopy.scene]);
  const matching = neighbourhood.roofs.find(r=>r.match?.id===address.id);
  assert.deepEqual(matching.building,capture.roof.building,"independent camera data uses the same Studio faces");
  const crowns = mapping.outlines.features.filter(f=>f.properties.role==="canopy");
  // A pan beyond the fetch buffer changes the local origin and surrounding
  // scans. The property must still agree with the original 2D evidence.
  const panned = await readNeighbourhood({lon:address.lon+.00059,lat:address.lat+.00039}, [mapping.canopy.scene]);
  function checkCrowns(area) {
    const distance = registration(area.origin,address.lon,address.lat);
    return crowns.map(f => {
      const seen = area.objects.filter(o=>o.id===f.properties.id&&o.scene===f.properties.scene);
      assert.equal(seen.length,1,"the selected crown must be represented once");
      const shape = seen[0];
      for (let i=0;i<shape.ring.length;i++) {
        const [lon,lat] = f.geometry.coordinates[0][i];
        const actual = registration({lon,lat},address.lon,address.lat);
        close(shape.ring[i][0]*distance.scale+distance.dx,actual.dx,.001);
        close(shape.ring[i][1]*distance.scale+distance.dy,actual.dy,.001);
      }
      return [shape.model.height_m,shape.vicmap];
    });
  }
  assert.deepEqual(checkCrowns(panned),checkCrowns(neighbourhood),"panning changed the selected trees' height estimates");
  // Check the final indexed worker buffers too. Smooth normals must not
  // lose corners, close a courtyard or weld two overlapping crowns together.
  const complete = new Map(neighbourhood.objects.filter(o=>o.kind==="tree" && !o.footprintOnly)
    .map(o=>[o.scene+"/"+o.id,o]));
  const view = buildMapMeshes({...input,origin:neighbourhood.origin,data:neighbourhood,records});
  let vertices = 0;
  for (const {role,hits,positions,indices} of view.batches) {
    if (role !== "crown") continue;
    let start=0;
    for (const {end,info} of hits) {
      const key = info.scene+"/"+info.id, tree = complete.get(key);
      assert(tree,key);
      const edges = new Map(), points = new Map();
      let area=0;
      for (let i=start;i<end;i++) {
        const face = indices.subarray(3*i,3*i+3);
        face.forEach((a,k)=>{
          const b=face[(k+1)%3];
          const edge=Math.min(a,b)+":"+Math.max(a,b);
          edges.set(edge,1+(edges.get(edge)??0));
          points.set(a,positions.subarray(3*a,3*a+3));
        });
        const [a,b,c]=Array.from(face,id=>points.get(id));
        area+=Math.abs((b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]))/4;
      }
      assert([...edges.values()].every(n=>n===2),"open crown " + key);
      close(area,planArea(tree.ring,tree.holes),.001);
      const samples = [...points.values()];
      close(Math.max(...samples.map(p=>p[2])),tree.model.base_m+tree.model.height_m,.001);
      for (const ring of [tree.ring,...tree.holes]) for (const [x,y] of ring) {
        assert(samples.some(p=>Math.hypot(x-p[0],y-p[1])<.001),"lost corner " + key);
        vertices++;
      }
      complete.delete(key);
      start=end;
    }
  }
  assert.equal(complete.size,0,"missing full crown meshes");
  const plans=[];
  for(const building of [result.building,result.aerial.building]) {
    const selected = { ...result, building, address, surface:buildingSurface(building) };
    const models = planModels(neighbourhood.origin,neighbourhood,selected,records,false);
    const frame = studioFrame({ ...selected, outlines:mapping.outlines });
    const objects = siteObjects(frame,mapping.outlines,neighbourhood);
    const studio = siteMeshes(frame,objects,building,selected.surface);
    assert.equal(studio.counts.tree,crowns.length);
    assert.equal(studio.counts.building,undefined,"Studio already owns the selected roof");
    for (const { positions, uv } of studio.batches.filter(b=>b.role==="crown")) {
      assert.equal(uv.length,positions.length*2/3);
      for (let i=0;i<positions.length;i+=3) {
        close((uv[i/3*2]-.5)*frame.width,positions[i],.00001);
        close((uv[i/3*2+1]-.5)*frame.width,positions[i+1],.00001);
      }
    }
    const hits = studio.batches.flatMap(b=>b.hits.map(h=>h.info));
    const panels = hits.filter(h=>h.kind==="solar_panel");
    assert(panels.length);
    for (const hit of hits) {
      const original = models.objects.find(o=>o.id===hit.id && o.scene===hit.scene);
      assert(original,"site layer must come from the same map detection");
      assert.deepEqual(hit.vicmap,original.vicmap);
      if (hit.elevation != null) close(hit.elevation,original.elevation,.001);
    }
    for (const roof of models.roofs) close(roofMeasurements(roof.roof).plan,planArea(roof.ring,roof.holes),.01);
    const drawn = models.roofs.filter(r=>r.address===address.id);
    assert.equal(drawn.length,1,"the selected source replaces the other candidate");
    const own=drawn[0];
    assert(own.registered && own.selected);
    close(own.area,selected.surface.measurements.plan);
    close(planArea(own.ring,own.holes),own.area,.01);
    const next = models.roofs.filter(r=>r.address===29786);
    assert.equal(next.length,1);
    const match=neighbourhood.roofs.find(r=>r.match?.id===29786).match;
    assert(next[0].pin.uuid && next[0].pin.name===match.name);
    close(next[0].pin.lon,match.lon);
    close(next[0].pin.lat,match.lat);
    assert.equal(next[0].source,"Aerial outline","an unsupported correction across a driveway is not drawn next door");
    plans.push({area:own.area,registered:models.roofs.filter(r=>r.registered).length,objects:models.objects.length});
  }
  const matches=neighbourhood.objects.filter(o=>o.vicmap);
  assert(matches.every(o=>o.kind==="tree" && !o.footprintOnly && !o.model.height_verified));
  assert.equal(new Set(matches.map(o=>o.vicmap.ufi)).size,matches.length);
  console.log(JSON.stringify({crowns:crowns.length,neighbourhoodCrownVertices:vertices,plans,
    historical:matches.length,overlapping:matches.filter(o=>crowns.some(f=>f.properties.id===o.id && f.properties.scene===o.scene)).length}));
}
