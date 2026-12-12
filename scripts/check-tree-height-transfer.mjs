// Check a frozen training run on registered model outlines. The learning job
// never opens the scene register, imagery or review files.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { parseArgs } from "node:util";
import { buildSync } from "esbuild";
import * as three from "three";

const { values } = parseArgs({ options: {
  run: { type: "string" }, out: { type: "string" },
  source: { type: "string", default: "data/vicmap/tree-urban-mooroolbark.sqlite" },
} });
if (!values.run || !values.out) throw new Error("Supply --run RUN_DIR --out CHECK.json");
const register = "data/property-register/mooroolbark/current.sqlite";
const digest = bytes => createHash("sha256").update(bytes).digest("hex");
const read = (name, sha) => {
  const buffer = readFileSync(path.join(values.run, name));
  if (sha) assert.equal(digest(buffer), sha, name + " changed");
  return buffer;
};
const report = JSON.parse(read("report.json"));
const model = JSON.parse(read("model.json", report.modelSha256));
const corpus = JSON.parse(read("corpus.json", report.corpusSha256));
assert.equal(model.sourceSha256, digest(readFileSync(values.source)), "Use the original Vicmap index");
assert.equal(model.sourceSha256, corpus.sourceSha256);
assert.equal(model.trainSha256, corpus.splits.train.sha256);
const eligible = new Map(), seen = new Set();
for (const split of ["train", "validation", "test", "transfer", "east"]) {
  const bytes = read(split + ".jsonl", corpus.splits[split].sha256);
  for (const line of bytes.toString().trim().split("\n")) {
    const r = JSON.parse(line);
    assert(!seen.has(r.ufi), "Repeated tree across splits");
    seen.add(r.ufi);
    if (split === "transfer" || split === "east") eligible.set(r.ufi, { ...r, split });
  }
}

const imports = ["map-estimates/read", "map-estimates/vicmap", "map-estimates/tree-prediction",
  "map-estimates/coverage", "property-register", "studio-site"];
const code = buildSync({
  stdin: {
    contents: imports.map(name => 'export * from "./src/lib/' + name + '"').join("\n"),
    resolveDir: process.cwd(),
  },
  platform: "node", format: "cjs", packages: "external", bundle: true, write: false,
}).outputFiles[0].text;
const out = { exports: {} };
const require = createRequire(import.meta.url);
new Function("module", "exports", "require", code)(out, out.exports, name => name === "three" ? three : require(name));
const { registerScan, combineScans, treePoints, estimateFrame, extent, matchHeights,
  registration, propertyMapping, unmeasuredTree } = out.exports;

const db = new DatabaseSync(register, { readOnly: true });
const scenes = db.prepare('SELECT i.* FROM imagery i JOIN canopy_scene c ON c.id=i.scene AND c.model_signature=i.signature AND c.image_sha=i.image_sha ORDER BY i.scene').all();
assert.equal(scenes.length, db.prepare("SELECT count(*) n FROM canopy_scene").get().n);
const pin = db.prepare("SELECT local_id id, local_uuid uuid, lon, lat, full_address FROM local_link WHERE local_id=29790").get();
// The district register supplies scan bindings, while the address register
// supplies the selected parcel shown on the live map.
const mapping = propertyMapping(pin);
assert(mapping?.canopy && scenes.some(f => f.scene === mapping.canopy.scene &&
  f.image_sha === mapping.canopy.imageSha && f.signature === mapping.canopy.modelSignature),
  "The example lot and district register refer to different captures");
const lot = new Set(mapping.outlines.features.filter(f => f.properties.role === "canopy")
  .map(f => f.properties.scene + "/" + f.properties.id));
const ids = db.prepare("SELECT object_id FROM canopy WHERE scene=? ORDER BY object_id");
const source = new DatabaseSync(values.source, { readOnly: true });
const position = source.prepare("SELECT lon,lat FROM tree WHERE ufi=?");
const best = new Map(), views = new Map(), example = [], bindings = [], outlines = [];
let trees = 0, complete = 0, paired = 0, estimated = 0, unmatched = 0, estimatedUnmatched = 0;
for (const frame of scenes) {
  const { scene } = frame;
  assert.match(scene, /^[a-zA-Z0-9_-]+$/);
  const snapshot = readFileSync(path.join("data/scenes", scene, "latest.json"));
  const raw = JSON.parse(snapshot);
  const origin = raw.centroid;
  const scan = registerScan(origin, frame, raw, null);
  assert(scan && raw.scans.tree?.status === "complete", "Unbound tree scan " + scene);
  const registered = new Set(ids.all(scene).map(r => r.object_id));
  raw.objects = raw.objects.filter(o => o.kind === "tree" && registered.has(o.id));
  assert.equal(raw.objects.length, registered.size);
  const { objects } = await combineScans(origin, [scan], [], [scene]);
  const points = treePoints(origin, values.source);
  // Predict every eligible crown first, including trees with no reference.
  const predictions = estimateFrame(model, origin, objects, points.map(({ xy, radius, ufi }) => ({ xy, radius, ufi })));
  const matched = matchHeights(objects, points);
  bindings.push({ scene, signature: frame.signature, image: frame.image_sha, snapshot: digest(snapshot) });
  trees += objects.length;
  for (const [i, o] of matched.entries()) {
    if (o.reviewed || !unmeasuredTree(o)) continue;
    complete++;
    const result = predictions.get(objects[i]);
    if (result?.prediction) estimated++;
    if (!o.vicmap) {
      unmatched++;
      if (result?.prediction) estimatedUnmatched++;
    }
    const key = scene + "/" + o.id;
    const row = { scene, id: o.id, prior: o.model.height_m, ...result, match: o.vicmap };
    if (lot.has(key)) example.push({ ...row, ring: o.ring, holes: o.holes });
    // Record independent outline centres for local aerial inference. No
    // reference coordinates, heights or learned predictions enter those inputs.
    const sample = { scene, id: o.id, prior: o.model.height_m, centre: result?.centre,
      inputs: result?.inputs, scale: result?.scale, others: result?.others };
    outlines.push(sample);
    if (!o.vicmap) continue;
    // Keep other views for a stability diagnostic only. They do not receive
    // a referenceId and cannot enter the historical score a second time.
    if (!views.has(o.vicmap.ufi)) views.set(o.vicmap.ufi, []);
    views.get(o.vicmap.ufi).push([scene, o.id]);
    if (eligible.has(o.vicmap.ufi)) paired++;
    const { left, right, bottom, top } = extent(o);
    const margin = Math.min(left-scan.frame.west, scan.frame.east-right, bottom-scan.frame.south, scan.frame.north-top);
    const previous = best.get(o.vicmap.ufi);
    // One vote per physical point. Never select the view by the outcome.
    if (!previous || frame.resolution < previous.resolution ||
        (frame.resolution === previous.resolution && margin > previous.margin)) {
      best.set(o.vicmap.ufi, { row, sample, resolution: frame.resolution, margin });
    }
  }
  if (bindings.length % 50 === 0) console.log(bindings.length, "frames,", complete, "complete crowns");
}
const observations = [];
for (const [ufi, {row, sample, resolution, margin}] of best) {
  sample.referenceId = ufi;
  const target = eligible.get(ufi);
  if (!target) continue;
  assert.equal(row.match.height, target.height);
  assert(row.inputs, "Missing input within reserved cells");
  const delta = registration(position.get(ufi), pin.lon, pin.lat);
  observations.push({ ...row, cell: target.cell, split: target.split,
    demo: Math.hypot(delta.dx, delta.dy) <= 250, resolution, margin });
}
source.close();
db.close();
assert.equal(model.sourceSha256, digest(readFileSync(values.source)), "Vicmap changed during the check");
assert(lot.size > 0 && example.length === lot.size, "The original 2D example changed");
const summary = { registeredFrames: bindings.length, trees, complete, estimated, unmatched, estimatedUnmatched,
  paired, unique: observations.length, example: example.length };
const repeats = [...views.values()].filter(group => group.length > 1);
const result = { summary, bindings, example, observations, outlines, repeats,
  modelSha256: report.modelSha256, corpusSha256: report.corpusSha256, checkerSha256: digest(code) };
writeFileSync(values.out, JSON.stringify(result) + "\n", { flag: "wx" });
console.log(summary);
