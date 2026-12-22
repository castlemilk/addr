// Release only the public application images named by the two artwork indexes.
// A local register is needed to refresh the catalogue, never to restore it.
import { createHash, randomUUID } from "node:crypto";
import {
  copyFileSync, constants, existsSync, linkSync, lstatSync, mkdirSync,
  readFileSync, realpathSync, renameSync, unlinkSync, writeFileSync,
} from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const root = resolve(here, "../..");
const manifest = join(here, "manifest.json");
const site = join(root, ".run/addr-images/site");
const read = file => JSON.parse(readFileSync(file, "utf8"));
const digest = bytes => createHash("sha256").update(bytes).digest("hex");
const local = path => join(root, "public", path);
const community = join(root, "src/lib/community");
const {origin} = read(join(community, "artwork.json"));
const {banners, details} = read(join(community, "landscape-crops.json"));
const banner = code => code === "21755"
  ? "/addr/community/neighbourhood.webp" : "/addr/community/landscapes/" + code + ".webp";

function imagePaths() {
  const codes = ["21755", ...Object.keys(banners), ...Object.keys(details)];
  for (const [first, last] of read(join(community, "landscape-native.json"))) {
    if (!Number.isInteger(first) || !Number.isInteger(last) || first < 10000 || last > 99999 || last < first)
      throw Error("Invalid artwork range");
    for (let k=first; k<=last; k++) codes.push(String(k));
  }
  if (new Set(codes).size !== codes.length || codes.some(c => !/^[a-zA-Z0-9-]+$/.test(c)))
    throw Error("Overlapping or invalid scene names");
  return [...codes.map(banner), "/addr/property.webp", "/addr/aerial.webp", "/addr/community/portraits.webp",
    ...["wind", "heat", "flood"].map(key => "/addr/scenarios/" + key + ".svg")].sort();
}

function original(path) {
  const file = local(path);
  if (!lstatSync(file).isFile() || realpathSync(file) !== file) throw Error("Expected a regular file at " + path);
  const bytes = readFileSync(file);
  if (path.endsWith(".webp") && (bytes.toString("ascii",0,4)!=="RIFF" || bytes.toString("ascii",8,12)!=="WEBP"))
    throw Error("Invalid WebP at " + path);
  return bytes;
}

async function inventory() {
  const {DatabaseSync} = await import("node:sqlite");
  const data = process.env.ADDR_SUBURBS_DIR || join(root, "data/suburbs");
  const {active} = read(join(data, "current.json"));
  if (!/^[0-9a-f]{64}$/.test(active)) throw Error("Invalid suburb release");
  const db = new DatabaseSync(join(data, "releases", active + ".sqlite"), {readOnly:true});
  const places = new Map();
  try {
    // locality.name is a search key. The summary preserves spelling and case.
    const sql = "SELECT sal, json_extract(summary,'$.name') AS name, state FROM locality ORDER BY sal";
    for (const {sal,name,state} of db.prepare(sql).iterate()) {
      if (!name || typeof name!=="string") throw Error("Missing display name at " + sal);
      places.set(banner(sal), {sal, name, state});
    }
  } finally { db.close(); }
  const hashes = new Set();
  const rows = [];
  for (const path of imagePaths()) {
    const bytes = original(path);
    const sha256 = digest(bytes);
    if (hashes.has(sha256)) throw Error("Duplicate image " + path);
    hashes.add(sha256);
    const place = places.get(path);
    if (/\/\d{5}\.webp$/.test(path) && !place) throw Error("Unknown locality " + path);
    rows.push("  " + JSON.stringify(path) + ": " + JSON.stringify({bytes:bytes.length,sha256,...place}));
    places.delete(path);
  }
  if (places.size) throw Error("Missing artwork for " + places.size + " localities");
  writeFileSync(manifest+".tmp", "{\n"+rows.join(",\n")+"\n}\n", {flag:"wx"});
  renameSync(manifest+".tmp", manifest);
  console.log("Indexed",rows.length,"public images");
}

function catalogue() {
  const rows = read(manifest);
  const paths = imagePaths();
  if (Object.keys(rows).length !== paths.length || paths.some(p=>!Object.hasOwn(rows,p)))
    throw Error("Manifest does not match the app's artwork indexes");
  const hashes = new Set();
  for (const path of paths) {
    const {bytes,sha256,sal} = rows[path];
    if (!Number.isSafeInteger(bytes) || bytes<=0 || !/^[a-f0-9]{64}$/.test(sha256) || hashes.has(sha256))
      throw Error("Invalid or duplicate entry at " + path);
    if ((sal && banner(sal)!==path) || (!sal && /\/(?:\d{5}|neighbourhood)\.webp$/.test(path)))
      throw Error("Locality mismatch at " + path);
    hashes.add(sha256);
  }
  return Object.entries(rows);
}

function verify(path,entry,bytes) {
  if (bytes.length!==entry.bytes || digest(bytes)!==entry.sha256) throw Error("Checksum mismatch " + path);
}

function check() {
  const files = catalogue();
  let present = 0;
  for (const [path,entry] of files) {
    const batch = entry.sal && entry.sal!=="21755" && !Object.hasOwn(banners,entry.sal);
    if (batch && !existsSync(local(path))) continue;
    verify(path,entry,original(path));
    present++;
  }
  console.log("Verified",present,"local images and",files.length,"catalogue entries");
}

function stage() {
  // Never merge with an older release or publish arbitrary files in public/.
  mkdirSync(dirname(site), {recursive:true});
  mkdirSync(site);
  for (const [path, entry] of catalogue()) {
    const bytes = original(path);
    verify(path,entry,bytes);
    const out = join(site, path);
    mkdirSync(dirname(out), {recursive:true});
    writeFileSync(out,bytes,{flag:"wx"});
  }
  for (const file of ["manifest.json","index.html","gallery.css","gallery.js","_headers"])
    copyFileSync(join(here,file),join(site,file),constants.COPYFILE_EXCL);
  console.log("Staged",site);
}

async function restore(args) {
  const paths = new Set(args);
  const files = catalogue().filter(([path])=>!paths.size || paths.has(path));
  if (paths.size && files.length!==paths.size) throw Error("Use exact /addr/ paths listed in manifest.json");
  const missing = [];
  for (const [path,entry] of files) {
    if (!existsSync(local(path))) missing.push([path,entry]);
    else verify(path,entry,original(path));
  }
  let next = 0;
  const stop = new AbortController();
  async function worker() {
    while (next<missing.length && !stop.signal.aborted) {
      const [path,entry] = missing[next++];
      const signal = AbortSignal.any([stop.signal, AbortSignal.timeout(45000)]);
      const response = await fetch(origin+path, {redirect:"error",signal});
      if (!response.ok) throw Error(path+" HTTP "+response.status);
      const bytes = Buffer.from(await response.arrayBuffer());
      verify(path,entry,bytes);
      const out = local(path);
      mkdirSync(dirname(out), {recursive:true});
      if (realpathSync(dirname(out))!==dirname(out)) throw Error("Unexpected link in " + path);
      // Publish only complete files. An interrupted transfer cannot block a
      // later restore, and linkSync refuses to replace a concurrently added file.
      const temp = join(dirname(out), ".addr-restore-"+randomUUID()+".part");
      writeFileSync(temp,bytes,{flag:"wx"});
      try { linkSync(temp,out); } finally { unlinkSync(temp); }
    }
  }
  try { await Promise.all(Array.from({length:6}, worker)); }
  finally { stop.abort(); }
  console.log("Restored",missing.length,"of",files.length,"verified images");
}

const [command,...args] = process.argv.slice(2);
if (command==="inventory") await inventory();
else if (command==="check") check();
else if (command==="stage") stage();
else if (command==="restore") await restore(args);
else throw Error("Use check, inventory, stage or restore [paths...]");
