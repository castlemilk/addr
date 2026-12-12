// Run from the repo root. Synthetic by default. --register also exercises
// the local, read-only address and capture snapshots. No services needed.
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { buildSync } from "esbuild";
import * as three from "three";

const require = createRequire(import.meta.url);
const code = buildSync({
  stdin: {
    contents: ["roof-surface", "roof-solid", "property-roof", "property-register", "roof-geometry", "address-roofs", "address-scene-roof", "studio-site"]
      .map(name => `export * from "./src/lib/${name}"`).join("\n"),
    resolveDir: process.cwd(),
  },
  platform: "node", format: "cjs", packages: "external", bundle: true, write: false,
}).outputFiles[0].text;
const target = { exports: {} };
new Function("require", "module", "exports", code)(name => name === "three" ? three : require(name), target, target.exports);
const { buildingSurface, planArea, replacementTest, propertyRoof, sceneRoofForAddress, photoTransform,
  studioFrame, displayFit, roofMeasurements, previewBuilding, buildRoofSections, buildRooflineMesh,
  triangulateRoofFace, localRidgeAngle, roofSolid } = target.exports;
const near = (n, wanted, tolerance = 1e-7) => assert.ok(Math.abs(n - wanted) < tolerance, `${n} != ${wanted}`);
// Check the rendered triangles independently of the declared footprint.
// Every source edge must be covered end to end, even when folds split it.
function verifyEaves(roof, rings, id) {
  const segments = [];
  for (let p = 0; p < roof.length; p += 9) {
    for (let k = 0; k < 9; k += 3) {
      const q = p + (k + 3) % 9;
      segments.push([roof[p+k], roof[p+k+1], roof[q], roof[q+1]]);
    }
  }
  const tolerance = .001;
  for (const ring of rings) for (const [index, [x,y]] of ring.entries()) {
    const [x1,y1] = ring[(index+1) % ring.length];
    const length = Math.hypot(x1-x, y1-y);
    if (length < tolerance) continue;
    const dx = (x1-x)/length, dy = (y1-y)/length;
    const intervals = [];
    for (const [a,b,c,d] of segments) {
      if (Math.abs((a-x)*dy-(b-y)*dx) > tolerance || Math.abs((c-x)*dy-(d-y)*dx) > tolerance) continue;
      const t = (a-x)*dx + (b-y)*dy;
      const u = (c-x)*dx + (d-y)*dy;
      intervals.push([Math.min(t,u), Math.max(t,u)]);
    }
    let covered = 0;
    for (const [start,end] of intervals.sort((one,two)=>one[0]-two[0])) {
      if (start > covered + tolerance) break;
      covered = Math.max(covered,end);
    }
    assert(covered >= length-tolerance, `Mesh missing an eave on ${id} at edge ${index} (${covered} of ${length} m)`);
  }
}
const box = (x, y, w, h) => [[x,y],[x+w,y],[x+w,y+h],[x,y+h]];
const ring = box(0, 0, 12, 8);
const parts = [
  { ring: box(0, 0, 12, 4), z: [3,3,6,6] },
  { ring: box(0, 4, 12, 4), z: [6,6,3,3] },
];
const building = { ringMeters: ring, widthMeters: 12, depthMeters: 8, eaveHeight: 3, ridgeHeight: 6,
  roofType: "gabled", ridgeAngle: 0, rooflineParts: parts };
const trial = previewBuilding(building, { roofType: "gabled", eaveHeight: 4, ridgeHeight: 8 });
assert.deepEqual(trial.rooflineParts[0].z, [4,4,8,8]);
assert.deepEqual(building.rooflineParts[0].z, [3,3,6,6]);
assert(buildingSurface(trial).registered);
assert.equal(previewBuilding(building, { roofType: "hipped", eaveHeight: 3, ridgeHeight: 5 }).rooflineParts, null);
for (const outline of [ring, [...ring].reverse()]) {
  const result = buildingSurface({ ...building, ringMeters: outline });
  assert(result.registered);
  near(result.measurements.plan, 96);
  near(result.measurements.surface, 120);
  near(result.measurements.peak, 6);
  near(result.measurements.volume, 432);
  near(result.measurements.pitch, Math.atan(.75) * 180 / Math.PI);
  for (let i = 0; i < result.wall.length; i += 3) {
    const [, y, z] = result.wall.slice(i, i+3);
    if (z > 0) near(z, 3 + .75 * Math.min(y, 8-y));
  }
}

// The same 96 m² reported twice for the southern half would previously pass an area-sum gate.
for (const bad of [[parts[0], parts[0]], [parts[0]], [{...parts[1],z:[3,3,NaN,5]}], [
  { ring, z: [3,3,90,90] },
], [{ring:box(1, 0, 12, 8),z:[3,3,3,3]}]]) {
  const result = buildingSurface({ ...building, rooflineParts: bad });
  assert(!result.registered);
  near(result.measurements.plan,96);
  near(result.measurements.surface,120);
}
const gap = box(4, 2, 4, 4);
const withGap = buildingSurface({ ...building, holesMeters: [gap] });
assert(withGap.registered, "retain complete slopes across a new courtyard");
near(withGap.measurements.plan, 80);
near(withGap.measurements.surface, 100);
for (let i = 0; i < withGap.roof.length; i += 9) {
  const p = withGap.roof.slice(i,i+9);
  const x = (p[0]+p[3]+p[6])/3, y = (p[1]+p[4]+p[7])/3;
  assert(!(x > 4 && x < 8 && y > 2 && y < 6), "no face spanning the gap");
}
const sameRoof = replacementTest(ring, [gap]);
assert(sameRoof(box(-.4,.4,12,8)));
assert(!sameRoof(box(5,3,2,2)), "courtyard object remains");
assert(!sameRoof(box(12.5,2,3,3)), "detached garage remains");
assert.equal(localRidgeAngle({ridge_angle:32, boundary_source:"extracted"}),-32);
assert.equal(localRidgeAngle({ridge_angle:32, boundary_source:"crm"}),32);
const closed = buildingSurface({ ...building, ringMeters:[...ring,ring[0]], holesMeters:[[...gap,gap[0]]] });
near(closed.measurements.plan,80);
// A roof junction touches a long edge. Its two triangles meet only at the existing vertex.
const touching = [[0,0],[3,3],[5,0],[10,3],[10,0]];
const heights = touching.map(([x]) => 3 + .25*x);
const folded = triangulateRoofFace(touching, heights);
assert.equal(folded.length, 2);
near(folded.reduce((sum, indices) => sum + planArea(indices.map(i => touching[i])),0),15);
assert(folded.every(indices => indices.includes(2)));

// Both sections of an uneven junction are closed to their actual heights.
function endArea(positions) {
  let area = 0;
  for (let i=0; i<positions.length; i+=9) {
    const [x,y,z,xx,yy,zz,xxx,yyy,zzz] = positions.slice(i,i+9);
    if (x === xx && xx === xxx) area += Math.abs((yy-y)*(zzz-z)-(yyy-y)*(zz-z))/2;
  }
  return area;
}
const west = {ring:box(0,0,3,6), z:[3,3,3,3]};
const low = {ring:box(3,0,4,2), z:[2,2,2,2]};
const high = {ring:box(3,2,4,4), z:[3.15,3.15,3.15,3.15]};
near(endArea(buildRooflineMesh([west, low, high])), 2.6);
near(endArea(buildRooflineMesh([west, {ring:box(3.04,0,3,6), z:[5,5,5,5]}])),0);
near(endArea(buildRooflineMesh([west, {ring:box(3,0,3,6), z:[2,2,4,4]}])),3);

// An end wall with three different heights needs its T joins split both
// horizontally and vertically. Check the solid independently of the viewport.
function checkSolid(building, label) {
  const shell = roofSolid(building);
  assert(shell, `Unable to close ${label}`);
  const directed = new Set();
  for (const triangles of Object.values(shell.groups)) {
    assert(triangles.length && triangles.length % 3 === 0);
    for (let i = 0; i < triangles.length; i+=3) for (let k = 0; k < 3; k++) {
      const a = triangles[i+k], b = triangles[i+(k+1)%3];
      const p = shell.points[a];
      assert(p[2] >= 0 && p.every(Number.isFinite));
      const key = a + "/" + b;
      assert(!directed.has(key) && a !== b, "repeated or collapsed edge");
      directed.add(key);
    }
  }
  for (const key of directed) assert(directed.has(key.split("/").reverse().join("/")), "unmatched edge");
  return shell;
}
const stairs = checkSolid({...building, ringMeters:box(0,0,7,6),rooflineParts:[west,low,high]},"three-level junction");
near(stairs.measurements.volume, 18*3 + 8*2 + 16*3.15);
const courtyard = checkSolid({...building,holesMeters:[gap]},"courtyard");
near(courtyard.measurements.surface,100);
assert(courtyard.groups.base.every(i => courtyard.points[i][2] === 0));

// Every rotated orientation must cover even a 0.15 m² step without overlap.
const stepped = [[0,0],[12,0],[12,4],[4,4],[4,8],[3.7,8],[3.7,8.5],[3.4,8.5],[3.4,8],[0,8]];
for (const roofType of ["gabled","hipped","flat"]) for (let a = 0; a < 180; a += 7) {
  const c = Math.cos(a * Math.PI / 180), s = Math.sin(a * Math.PI / 180);
  const rotate = ([x,y]) => [c*x-s*y, s*x+c*y];
  const holes = [box(1,1,2,2).map(rotate)];
  const shape = stepped.map(rotate);
  const result = buildRoofSections({ring:shape,holes,roofType,eave:3,ridge:5,ridgeAngleDeg:a});
  near(roofMeasurements(result.roof).plan,planArea(shape,holes));
  verifyEaves(result.roof, [shape,...holes], roofType+" "+a);
  checkSolid({ ...building, ringMeters:shape, holesMeters:holes, roofType, ridgeHeight:5, ridgeAngle:a, rooflineParts:null },
    roofType+" "+a);
  assert(result.roof.every(Number.isFinite));
  assert(result.wall.every(Number.isFinite));
}

// A rotated and translated photograph of a roof saved in a neighbouring address's capture.
const address = { id:19, full_address:"Example", lon:145, lat:-37 };
const obj = { id:"obj", address_id:19, kind:"building", status:"candidate",
  ring:box(10,20,8,12), holes:[], model:{height_m:3,base_m:0,height_source:"class-prior"} };
const model = {id:"neighbour",address_id:22,image_sha256:"b".repeat(64), model_signature:"a".repeat(64),
  image_width:160,image_height:160,pixel_to_meters:[[0,1],[1,0],[-20,-10]],centroid:{lon:145,lat:-37},objects:[obj]};
const capture={scene:model.id,objectId:obj.id,imageSha:model.image_sha256,signature:model.model_signature};
const review={revision:2,model_signature:model.model_signature,objects:[obj]};
const binding={format:"address-surface-v1",...capture,revision:2,ring:obj.ring,holes:[],eave:3};
const fit={binding,audit:{passed:true,drainage:{passed:true}},annotation:{schema_version:1,roof_type:"gabled",
  vertices:[[0,0,3],[12,0,3],[12,4,6],[0,4,6],[12,8,3],[0,8,3]],faces:[[0,1,2,3],[3,2,4,5]],edges:[]}};
const data=sceneRoofForAddress(address,obj.id,model,review,capture,fit);
assert(data.roof.fitted);
const b=data.roof.building, surface=buildingSurface(b);
assert(surface.registered);
near(surface.measurements.plan,96);
near(surface.measurements.surface,120);
const frame=studioFrame({ ...address, aerial:data.roof,building:b });
// Two independent chains between the same XYZ endpoints overlap by 0.072 m².
// Joining their planes should recover the original gable without editing the source.
const split = {
  ...obj, source:"sam3-text-onnx", roof_geometry_source:"image-guided-prior",
  roof_parts:[
    {ring:[[0,0],[12,0],[12,4],[6,4.006],[0,4]], z:[3,3,6,6.0045,6]},
    {ring:[[0,4],[6,3.994],[12,4],[12,8],[0,8]], z:[6,6.0045,6,3,3]},
  ],
};
const before = structuredClone(split);
const resolveSeam = (entry, saved = null) =>
  sceneRoofForAddress(address,obj.id,{...model,objects:[entry]},saved,capture).roof;
for (const reverse of [false,true]) {
  const entry = structuredClone(split);
  if (reverse) { entry.roof_parts[0].ring.reverse(); entry.roof_parts[0].z.reverse(); }
  const joined = resolveSeam(entry);
  assert(joined.reconciledSeam && joined.uncertain);
  const model = buildingSurface(joined.building);
  assert(model.registered);
  near(model.measurements.plan,96);
  near(model.measurements.surface,120);
  near(model.measurements.peak,6);
  verifyEaves(model.roof,[joined.building.ringMeters],"rejoined gable");
}
assert.deepEqual(split,before);
for (const change of [
  o => {o.roof_parts[0].z[2] += .01;},   // different endpoint heights
  o => {o.roof_parts[0].z[3] += .01;},   // a genuine change of plane
  o => {o.roof_parts[0].ring[3][1] = 4.1; o.roof_parts[0].z[3] = 6.075;},
  o => {o.roof_geometry_source = "reviewer-template";},
  o => {o.geometry_reviewed = true; o.status = "confirmed";},
  o => {o.roof_line_edits = {};},
  o => {o.roof_feedback = {};},
]) {
  const entry = structuredClone(split);
  change(entry);
  const candidate = resolveSeam(entry);
  assert(!candidate.reconciledSeam && !buildingSurface(candidate.building).registered);
}
const nonfinite = structuredClone(split);
nonfinite.roof_parts[0].z[3] = NaN;
assert.equal(sceneRoofForAddress(address,obj.id,{...model,objects:[nonfinite]},null,capture),null);
assert(!resolveSeam(split,{...review,objects:[split]}).reconciledSeam);
const [a,b1,c,d,e,f]=photoTransform(frame.photo.pixelToMeters,frame.width,1024);
obj.ring.forEach(([u,v],i)=>{
  near((a*u+c*v+e)/1024,frame.footprint.ring[i][0]);
  near((b1*u+d*v+f)/1024,frame.footprint.ring[i][1]);
});
// A correction saved with a different origin must not shift the photo or the
// secondary trace relative to one another.
const shifted = { ...b, centroid:{ lon:b.centroid.lon + .0001, lat:b.centroid.lat - .00005 } };
const comparison = studioFrame({ ...address, aerial:data.roof, building:shifted, correction:shifted });
const matrix = comparison.photo.pixelToMeters;
assert.equal(comparison.comparison.length,1);
assert(comparison.comparison[0][0][0] < b.ringMeters[0][0] - 8);
assert(comparison.comparison[0][0][1] > b.ringMeters[0][1] + 5);
obj.ring.forEach(([u,v],i)=>{
  for (let axis=0;axis<2;axis++) {
    near(u*matrix[0][axis]+v*matrix[1][axis]+matrix[2][axis],comparison.comparison[0][i][axis]);
  }
});
assert.deepEqual(frame.comparison,[]);
const otherLot = { ...b, centroid:{ lon:b.centroid.lon + .0009, lat:b.centroid.lat } };
const separated = studioFrame({ ...address, aerial:data.roof, building:b, correction:otherLot });
assert(separated.width > frame.width);
assert(separated.comparison[0].every(([x,y]) => Math.max(Math.abs(x),Math.abs(y)) < separated.width / 2));
assert(!replacementTest(b.ringMeters,[])(separated.comparison[0]));
assert.equal(data.outline.coordinates[0].length,5);
assert.deepEqual(data.outline.coordinates[0].at(-1),data.outline.coordinates[0][0]);
for (const stale of [{imageSha:"c".repeat(64)}, {revision:1}, {ring:[]}, {objectId:"different"}, {holes:[gap]}, {eave:4}])
  assert.equal(displayFit({...fit,binding:{...binding,...stale}},model,obj,2),null);
assert.equal(displayFit({...fit,audit:{passed:false}},model,obj,2),null);
assert.equal(displayFit({...fit,audit:{passed:true,drainage:{passed:false}}},model,obj,2),null);
for (const change of [{kind:"tree"}, {address_id:20}, {structure_kind:"shade-sail"}, {clipped_by_frame:[1,2,3,4]},
  {ring:box(0,0,10,20)}, {visibility:"occluded"}, {status:"rejected"}, {status:"superseded"}, {review_issues:["outline"]}])
  assert.equal(sceneRoofForAddress(address,obj.id,model,{...review,objects:[{...obj,...change}]},capture),null);
assert.equal(sceneRoofForAddress(address,obj.id,model,review,{...capture,signature:"d".repeat(64)}),null);
assert.equal(sceneRoofForAddress(address,obj.id,model,{...review,model_signature:"old"},capture),null);
assert.equal(propertyRoof({...address,id:22},[],data.roof),null,"never inherit a neighbouring roof");
const legacy={address_id:address.id,full_address:address.full_address,address_point:address,centroid:address,ring_meters:ring};
assert.equal(propertyRoof(address,[legacy],data.roof).building,b);
assert.equal(propertyRoof(address,[{...legacy,boundary_source:"crm"}],data.roof).source,"Saved correction");
const displaced = { ...legacy, boundary_source:"crm", ring_meters:b.ringMeters, centroid:otherLot.centroid };
assert.equal(propertyRoof(address,[displaced]).correction.centroid,otherLot.centroid);
const footprint = {properties:{role:"building",supported:true},geometry:data.outline};
const agreed = propertyRoof(address,[displaced],data.roof,{features:[footprint]});
assert.equal(agreed.building,b);
assert.deepEqual(agreed.correction.ringMeters,b.ringMeters,"keep the saved drawing available");
assert(agreed.mappedSupport.aerial > .99 && agreed.mappedSupport.correction === 0);
for (const features of [[],[footprint,footprint],[{...footprint,properties:{role:"building",supported:false}}]]) {
  assert.equal(propertyRoof(address,[displaced],data.roof,{features}).source,"Saved correction");
}
const aligned = {...displaced, centroid:b.centroid};
assert.equal(propertyRoof(address,[aligned],data.roof,{features:[footprint]}).source,"Saved correction");
assert.equal(propertyRoof(address,[aligned],{...data.roof,source:"reviewed"},{features:[footprint]}).building,b);
console.log("Roof projection, 78 rotated shapes, gaps, walls, metric integration, image registration and source guards passed.");

if (process.argv.includes("--register")) {
  const { DatabaseSync } = await import("node:sqlite");
  const { createHash } = await import("node:crypto");
  const { readFile } = await import("node:fs/promises");
  const { readAddressSceneRoof } = target.exports;
  const db = new DatabaseSync("data/property-register/mooroolbark/current.sqlite", { readOnly: true });
  const rows = db.prepare(`SELECT l.local_id id,l.local_uuid uuid,l.full_address,l.lon,l.lat,a.scene,a.object_id objectId,
    i.image_sha imageSha,i.signature FROM local_link l JOIN coverage c USING(pfi)
    JOIN aerial a ON a.id=c.aerial_id JOIN imagery i ON i.scene=a.scene
    WHERE c.address_result='both_sources' ORDER BY a.scene,l.local_id`).all();
  db.close();
  assert(rows.length, "the current register has no matched addresses");
  const images = new Set();
  const records = JSON.parse(await readFile("public/address-roofs.json","utf8"));
  const audit = { matched: rows.length, registered: 0, newFits: 0, rejoined: [], outlineOnly: [], fallback: [], withheld: [],
    previouslyInCatalogue: 0, correctionsRetained: 0, preferMappedTrace: [], defaultEaves: 0, withHoles: 0,
    closedModels: 0, maxJoinToleranceM: 0, maxAreaDifferenceM2: 0, maxCornerDifferenceM: 0 };
  for (const row of rows) {
    const scene = await readAddressSceneRoof(row, row);
    if (!scene) { audit.withheld.push(row.id); continue; }
    const { building, photo } = scene.roof;
    const previous = propertyRoof(row,records);
    if (previous) audit.previouslyInCatalogue++;
    const outlines = previous?.correction ? target.exports.propertyMapping(row)?.outlines : undefined;
    const selected = propertyRoof(row,records,scene.roof,outlines);
    assert.equal(selected.aerial,scene.roof);
    if (selected.correction) audit.correctionsRetained++;
    if (selected.mappedSupport) audit.preferMappedTrace.push(row.id);
    if (scene.roof.heightSource === "class-prior") audit.defaultEaves++;
    if (building.holesMeters.length) audit.withHoles++;
    assert.equal(scene.roof.objectId, row.objectId);
    assert.equal(photo.sha, row.imageSha);
    if (!images.has(photo.sha)) {
      const bytes = await readFile(`data/scenes/${photo.scene}/${photo.sha}.png`);
      assert.equal(createHash("sha256").update(bytes).digest("hex"), photo.sha);
      assert.equal(bytes.readUInt32BE(16), photo.width);
      assert.equal(bytes.readUInt32BE(20), photo.height);
      images.add(photo.sha);
    }
    const mesh = buildingSurface(building);
    for (const candidate of [building,selected.correction].filter(Boolean)) {
      const solid = checkSolid(candidate, row.id);
      audit.closedModels++;
      audit.maxJoinToleranceM = Math.max(audit.maxJoinToleranceM,solid.tolerance);
    }
    assert(mesh.roof.length && mesh.wall.length && mesh.roof.every(Number.isFinite) && mesh.wall.every(Number.isFinite));
    if (mesh.registered) audit.registered++;
    else if (building.rooflineParts?.length) audit.fallback.push(row.id);
    else audit.outlineOnly.push(row.id);
    if (scene.roof.fitted && mesh.registered) audit.newFits++;
    if (scene.roof.reconciledSeam) {
      assert(mesh.registered && scene.roof.uncertain && scene.roof.source === "detection");
      audit.rejoined.push(row.id);
    }
    const areaError = Math.abs(building.areaM2 - mesh.measurements.plan);
    assert(areaError < .01, `Footprint area mismatch for ${row.id}: ${areaError}`);
    audit.maxAreaDifferenceM2 = Math.max(audit.maxAreaDifferenceM2, areaError);
    // Reproject the actual GeoJSON shown in 2D into the model's local frame.
    // Each eave and hole corner must agree, even if two areas happen to match.
    const { lon, lat } = building.centroid;
    const scale = 6378137 * Math.cos(lat * Math.PI / 180);
    const north = degrees => Math.asinh(Math.tan(degrees * Math.PI / 180));
    const rings = [building.ringMeters, ...building.holesMeters];
    verifyEaves(mesh.roof, rings, row.id);
    assert.equal(scene.outline.coordinates.length, rings.length);
    for (const [n, boundary] of rings.entries()) {
      const projected = scene.outline.coordinates[n];
      assert.equal(projected.length, boundary.length + 1);
      boundary.forEach(([x,y], i) => {
        const [lng,latitude] = projected[i];
        const delta = Math.hypot((lng-lon)*Math.PI/180*scale-x, (north(latitude)-north(lat))*scale-y);
        assert(delta < .01, `Map and model corners disagree at ${row.id}: ${delta} m`);
        audit.maxCornerDifferenceM = Math.max(audit.maxCornerDifferenceM, delta);
      });
    }
  }
  console.log(JSON.stringify({ ...audit, photos: images.size }, null, 2));
}
