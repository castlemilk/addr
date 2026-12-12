// An offline WFS fixture exercises the real import and SQLite code. Never call
// the live service from the test suite.
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";

const root = mkdtempSync(path.join(tmpdir(), "vicmap-tree-"));
const cache = path.join(root, "pages");
const output = path.join(root, "survey.sqlite");
const fixture = async url => {
  if (process.env.NO_FETCH) throw new Error("Offline run tried to fetch");
  const bbox = new URL(url).searchParams.get("bbox").split(",").slice(0,4).map(Number);
  const [south,west,north,east] = bbox;
  const wide = west < 145.295 && south < -37.805 && east-west > .005;
  const id = Math.round((west-145)*1e6)*1e6 + Math.round(-south*1e4);
  const ufi = (process.env.REPEAT ? 1 : id).toString(16).padStart(32,"0");
  const feature = { geometry: { type: "Point", coordinates: [(west+east)/2,(south+north)/2] },
    properties: { ufi, feature_subtype: "tree", dense_canopy: "N", canopy_radius_m: 3,
      canopy_x_m: 3, canopy_y_m: 3, height_m: 8, height_md_id: "ANZVI0008103503",
      height_begin_date: "2017-11-28Z", height_end_date: "2018-10-27Z", source_md_id: "ANZVI0008103701",
      source_begin_date: "2019-10-23Z", source_end_date: "2019-11-05Z" } };
  // Preserve this unusable second tree to recognise an ambiguous crown later.
  const dense = { ...feature, properties: { ...feature.properties, ufi: "a"+ufi.slice(1), dense_canopy: "Y" } };
  return Response.json({ features: [feature,dense], numberReturned: 2, numberMatched: wide ? 4 : 2,
    crs: { properties: { name: "urn:ogc:def:crs:EPSG::4326" } } });
};
function run(flags, env) {
  const mock = "data:text/javascript," + encodeURIComponent("globalThis.fetch = " + fixture.toString());
  return spawnSync(process.execPath, ["--import", mock, "scripts/import-map-tree-heights.mjs",
    "--cache", cache, "--out", output, ...flags],
  { env: { ...process.env, ...env }, encoding: "utf8" });
}

try {
  const imported = run([], {});
  assert.equal(imported.status, 0, imported.stderr);
  const bytes = readFileSync(output);
  const db = new DatabaseSync(output, { readOnly: true });
  try {
    const metadata = JSON.parse(db.prepare("SELECT details FROM provenance").get().details);
    assert.equal(metadata.pages.length, 65, "a capped response must be split");
    assert.equal(metadata.licence, "https://creativecommons.org/licenses/by/4.0/");
    const counts = db.prepare("SELECT count(*) n,count(height) h,count(radius) r FROM tree").get();
    assert.deepEqual([counts.n, counts.h, counts.r], [130,65,65]);
  } finally { db.close(); }
  for (const mode of ["--offline", "--resume"]) {
    const replay = run([mode], { NO_FETCH:"1" });
    assert.equal(replay.status, 0, replay.stderr);
    assert.deepEqual(readFileSync(output), bytes);
  }
  const page = path.join(cache, readdirSync(cache)[0]);
  writeFileSync(page, "corrupt");
  assert.notEqual(run(["--offline"], { NO_FETCH:"1" }).status, 0);
  assert.deepEqual(readFileSync(output), bytes);
  const collision = run([], { REPEAT:"1" });
  assert.match(collision.stderr, /Inconsistent data/);
  assert.notEqual(collision.status, 0);
  assert.deepEqual(readFileSync(output), bytes);
  console.log("Vicmap tree import passed offline replay, capped pages, duplicate IDs and corrupt cache protection.");
} finally { rmSync(root, { recursive:true, force:true }); }
