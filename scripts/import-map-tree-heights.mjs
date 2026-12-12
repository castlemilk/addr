// One offline comparison layer for the published Mooroolbark register plus
// a buffer. No address or viewport ever travels to the provider.
import { DatabaseSync } from "node:sqlite";
import { existsSync, mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { gzipSync, gunzipSync } from "node:zlib";
import { parseArgs } from "node:util";
import { setTimeout as pause } from "node:timers/promises";
import path from "node:path";

const directory = path.resolve("data/vicmap");
const { values } = parseArgs({ options: {
  offline: { type: "boolean" }, resume: { type: "boolean" },
  out: { type: "string" }, cache: { type: "string" },
} });
const destination = path.resolve(values.out ?? path.join(directory, "tree-urban-mooroolbark.sqlite"));
const cache = path.resolve(values.cache ?? path.join(directory, "tree-urban-wfs"));
const bounds = [145.294, -37.8055, 145.3564, -37.7555];
const source = "https://discover.data.vic.gov.au/dataset/vicmap-vegetation-tree-urban-point";
const attribution = "Vicmap Vegetation – Tree Urban Point © State of Victoria, Department of Transport and Planning, CC BY 4.0";
const features = new Map(), pages = [];
const digest = data => createHash("sha256").update(data).digest("hex");

// Retain the source rows, including attribution, flight identifiers and dense
// canopy flags. Rebuilding a development set must not require a new download.
async function fetchPage(url) {
  const file = path.join(cache, digest(url)+".json.gz");
  if (values.offline || (values.resume && existsSync(file))) {
    const saved = JSON.parse(gunzipSync(readFileSync(file)));
    if (saved.url !== url || saved.sha256 !== digest(saved.text)) throw new Error("Corrupt Vicmap page " + file);
    return saved;
  }
  for (let attempt = 0; ; attempt++) {
    let response;
    try {
      response = await fetch(url, { signal: AbortSignal.timeout(60000) });
      if (!response.ok) throw new Error("Vicmap returned " + response.status);
      const text = await response.text();
      const parsed = JSON.parse(text);
      if (!Array.isArray(parsed.features)) throw new Error("Expected Vicmap features");
      const saved = { url, text, sha256: digest(text), fetched: new Date().toISOString() };
      mkdirSync(cache,{recursive:true});
      const temp = file + "." + process.pid;
      try {
        writeFileSync(temp, gzipSync(JSON.stringify(saved)));
        renameSync(temp, file);
      } finally { rmSync(temp,{force:true}); }
      return saved;
    } catch (err) {
      if (attempt >= 3 || (response && response.status < 500 && response.status !== 429)) throw err;
      await pause(Math.max(1000 * 2 ** attempt, (Number(response?.headers.get("retry-after")) || 0) * 1000));
    }
  }
}

// Subdivide capped WFS responses. Adjacent bounding boxes can both contain
// a point on a grid line. A duplicate ID with different data is unsafe.
async function read(south, west, north, east, depth = 0) {
  const params = new URLSearchParams({
    service:"WFS",version:"2.0.0",request:"GetFeature",typeNames:"open-data-platform:tree_urban",
    outputFormat:"application/json", srsName:"EPSG:4326",
    bbox:[south,west,north,east,"urn:ogc:def:crs:EPSG::4326"].join(","),
  });
  const url = "https://opendata.maps.vic.gov.au/geoserver/wfs?" + params;
  const { text, sha256, fetched } = await fetchPage(url);
  const page = JSON.parse(text);
  if (page.crs?.properties?.name !== "urn:ogc:def:crs:EPSG::4326" ||
      page.features?.length !== page.numberReturned || !Number.isInteger(page.numberMatched) ||
      page.numberReturned > page.numberMatched) {
    throw new Error("Unexpected coordinate system or missing page count");
  }
  if (page.numberReturned < page.numberMatched) {
    if (depth >= 6) throw new Error("Incomplete district coverage");
    const mid = (west+east)/2;
    await read(south,west,north,mid,depth+1);
    await read(south,mid,north,east,depth+1);
    return;
  }
  for (const { geometry, properties: p } of page.features) {
    const [lon,lat] = geometry.coordinates;
    if (geometry.type !== "Point" || !Number.isFinite(lon) || !Number.isFinite(lat) ||
        lon < west-.0001 || lon > east+.0001 || lat < south-.0001 || lat > north+.0001 ||
        !/^[a-f0-9]{32}$/.test(p.ufi)) throw new Error("Invalid tree point");
    // Keep even unusable points as evidence of a possible multi-tree crown.
    // The date and source shown in the UI are specific to this survey.
    // The December 2021 supplement has null subtypes and uses 0 for N.
    const eligible = (p.feature_subtype == null || p.feature_subtype === "tree") &&
      p.height_md_id === "ANZVI0008103503" && p.height_begin_date === "2017-11-28Z" &&
      p.height_end_date === "2018-10-27Z" && p.source_md_id === "ANZVI0008103701" &&
      p.source_begin_date === "2019-10-23Z" && p.source_end_date === "2019-11-05Z" &&
      ["N","0"].includes(p.dense_canopy) && Number.isFinite(p.height_m) && Number.isFinite(p.canopy_radius_m);
    const row = [p.ufi,lon,lat,eligible ? p.canopy_radius_m : null,eligible ? p.height_m : null,
      eligible ? p.canopy_x_m ?? null : null, eligible ? p.canopy_y_m ?? null : null];
    if (features.has(p.ufi) && JSON.stringify(features.get(p.ufi)) !== JSON.stringify(row)) {
      throw new Error("Inconsistent data for the same tree");
    }
    features.set(p.ufi,row);
  }
  pages.push({ url, count:page.numberReturned, sha256, fetched });
  console.log(pages.length, "pages,", features.size, "unique points");
}

// Public district grid. Importing and refreshing this optional file are
// separate from running the app. An incomplete import never replaces a file.
const edge = (axis, i) => Number((bounds[axis] + i/8 * (bounds[axis+2]-bounds[axis])).toFixed(6));
for (let row=0;row<8;row++) for (let col=0;col<8;col++) {
  await read(edge(1,row),edge(0,col),edge(1,row+1),edge(0,col+1));
}
const eligible = [...features.values()].filter(row=>row[4]!=null).length;
if (!eligible) throw new Error("No matching historical survey in this district");
mkdirSync(path.dirname(destination),{recursive:true});
const file = destination+"."+process.pid;
try {
  const db = new DatabaseSync(file);
  try {
    db.exec(`BEGIN;
      PRAGMA user_version=1;
      CREATE TABLE provenance (details TEXT NOT NULL);
      CREATE TABLE tree (ufi TEXT PRIMARY KEY,lon REAL NOT NULL,lat REAL NOT NULL,radius REAL,height REAL,x_m REAL,y_m REAL);
      CREATE INDEX location ON tree(lon,lat);`);
    db.prepare("INSERT INTO provenance VALUES (?)").run(JSON.stringify({
      source,attribution,licence:"https://creativecommons.org/licenses/by/4.0/",
      created:pages.map(p=>p.fetched).sort().at(-1), bounds, pages,
      sourceId:"ANZVI0008103701", sourceDates:["2019-10-23","2019-11-05"],
      heightId:"ANZVI0008103503", heightDates:["2017-11-28","2018-10-27"],
    }));
    const insert = db.prepare("INSERT INTO tree VALUES (?,?,?,?,?,?,?)");
    for (const row of features.values()) insert.run(...row);
    db.exec("COMMIT");
  } finally { db.close(); }
  renameSync(file,destination);
} finally { rmSync(file,{force:true}); }
console.log("Indexed",features.size,"tree points,",eligible,"height candidates.",attribution);
