import { createHash } from "node:crypto";
import { createReadStream } from "node:fs";
import { stat } from "node:fs/promises";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import type { Address } from "../geo-engine";
import type { PropertyMapping } from "../property-register";
import type { Area, Comparison, Metric, Metrics, SurveyTree } from "./types";
import { groundMetric, elevationValues } from "../elevation-store";
import { DISTRICT } from "./street";
import { planningValues } from "../scenarios/planning";
import { siteGroup } from "../records/identity";
import { localRegisterDirectory } from "../register-files";

const districtDirectory = () => path.resolve("data/property-register/mooroolbark");
const checked = new Map<string, { version: string; sha: Promise<string> }>();

/** Cache the digest, never the connection. Atomic rebuilds replace the inode. */
export async function fingerprint(filename: string) {
  const info = await stat(filename);
  const version = [info.dev, info.ino, info.size, info.ctimeMs].join("/");
  const prior = checked.get(filename);
  if (prior?.version === version) return prior.sha;
  const sha = (async () => {
    const hash = createHash("sha256");
    for await (const part of createReadStream(filename)) hash.update(part);
    return hash.digest("hex");
  })();
  checked.set(filename, { sha, version });
  try { return await sha; }
  catch (error) {
    if (checked.get(filename)?.sha === sha) checked.delete(filename);
    throw error;
  }
}

async function readIndex<T>(read: (db: DatabaseSync, checkRoof: () => Promise<void>) => T | Promise<T>, district=false) {
  const dir = district ? districtDirectory() : localRegisterDirectory();
  const db = new DatabaseSync(path.join(dir,"explore.sqlite"), { readOnly: true });
  try {
    if (db.prepare("PRAGMA user_version").get()?.user_version !== 1) throw Error("Unsupported index");
    const meta = db.prepare("SELECT value FROM metadata WHERE key=?");
    const check = async (key: string, file: string) => {
      const expected = JSON.parse(String(meta.get(key)?.value));
      if (expected && await fingerprint(file) !== expected) throw Error("Source changed");
    };
    await Promise.all([
      check("register", path.join(dir,"current.sqlite")),
      check("streets", path.join(dir,"street-frontages.sqlite")),
      check("survey", path.resolve("data/vicmap/tree-urban-mooroolbark.sqlite")),
    ]);
    const checkRoof = async () => {
      await Promise.all([
        check("district", path.join(districtDirectory(),"current.sqlite")),
        check("decisions", path.join(process.cwd(),"docs/mooroolbark-residential/reviewed-land-use.json")),
      ]);
    };
    return await read(db,checkRoof);
  } finally { db.close(); }
}

/** All search pins on an exact district outline use one grid alignment.
 * A stale or absent optional district index cannot disable local terrain. */
export async function districtOrigin(key:string) {
  return readIndex(db=>{
    const row=db.prepare("SELECT lon,lat FROM site JOIN address USING(surface) WHERE key=? ORDER BY id LIMIT 1").get(key);
    return row ? {lon:Number(row.lon),lat:Number(row.lat)} : undefined;
  },true).catch(()=>undefined);
}

// Register-local surface numbers can collide. Count each original outline once
// per suburb and metric, including repeated units and cross-register aliases.
export async function measurementCoverage(fields:readonly Metric[],signal:AbortSignal) {
  const areas=new Map<string,Map<string,Set<string>>>();
  for (const district of [false,true]) {
    await readIndex(db=>{
      signal.throwIfAborted();
      const readings=db.prepare(`SELECT DISTINCT a.suburb,s.key AS site,m.key AS field
        FROM address a JOIN site s USING(surface), json_each(a.metrics) m
        WHERE length(s.key)>0 AND m.type IN ('integer','real') AND m.key IN (SELECT value FROM json_each(?))`);
      for (const row of readings.iterate(JSON.stringify(fields))) {
        const {suburb,site,field}=row;
        if (typeof suburb!=="string" || !suburb || typeof site!=="string" || typeof field!=="string") continue;
        const counts=areas.get(suburb) ?? new Map<string,Set<string>>();
        const sites=counts.get(field) ?? new Set<string>();
        sites.add(site);counts.set(field,sites);areas.set(suburb,counts);
      }
    },district);
  }
  return [...areas].sort(([a],[b])=>a.localeCompare(b,"en")).map(([suburb,metrics])=>({
    suburb,counts:Object.fromEntries([...metrics].map(([key,sites])=>[key,sites.size])),
  }));
}

export async function areaSnapshot(metric: Metric, suburb: string, includeSites=false): Promise<Area | null> {
  const district=suburb===DISTRICT;
  const area = await readIndex<Area | null>(async (db,checkRoof) => {
    if (metric==="aerialRoof") await checkRoof();
    let local:DatabaseSync|undefined;
    let suburbs:Area["suburbs"]=[];
    try {
      local = district ? new DatabaseSync(path.join(localRegisterDirectory(),"explore.sqlite"),{ readOnly:true }) : db;
      suburbs = local.prepare("SELECT suburb AS name,count(*) AS count FROM address GROUP BY suburb ORDER BY suburb").all() as Area["suburbs"];
    } catch (reason) {
      // A district-only installation can still compare its own records.
      if (!district) throw reason;
    } finally { if (local && local!==db) local.close(); }
    if (district) suburbs.unshift({name:DISTRICT,count:Number(db.prepare("SELECT count(*) AS n FROM address").get()?.n)});
    if (suburb !== "ALL" && !suburbs.some(s => s.name === suburb)) return null;
    const region = district ? "MOOROOLBARK" : suburb;
    const rows = db.prepare(`SELECT id,uuid,name,lat,lon,surface${includeSites ? ",status" : ""},json_extract(metrics,?) AS value
      FROM address WHERE (?='ALL' OR suburb=?) ORDER BY id`).all("$." + metric,region,region) as Area["rows"];
    if (includeSites) {
      const lookup=db.prepare("SELECT surface,key FROM site WHERE surface IN (SELECT surface FROM address WHERE suburb=?)");
      const groups=new Map<number,string>();
      for (const site of lookup.iterate(region)) {
        if (typeof site.key==="string" && site.key.length) groups.set(Number(site.surface),siteGroup(site.key));
      }
      for (const row of rows) if (row.surface!=null) row.siteGroup=groups.get(row.surface);
    }
    if (groundMetric(metric) || metric==="planningOverlap") {
      const values=metric==="planningOverlap" ? planningValues(db,region) : elevationValues(db,metric,region);
      for (const row of rows) row.value=row.surface==null ? null : values?.get(row.surface) ?? null;
    }
    return { metric, suburb, suburbs, rows };
  },district);
  if (!area || suburb==="ALL" || area.rows.some(r=>r.value!=null)) return area;
  // Preserve the requested register. Offer a separate, checked set of results
  // only if that alternative has measurements, never a silently merged total.
  const alternative = district ? "MOOROOLBARK" : "ALL";
  const count = await readIndex(async (db,checkRoof) => {
    if (metric==="aerialRoof") await checkRoof();
    if (groundMetric(metric) || metric==="planningOverlap") {
      const values=metric==="planningOverlap" ? planningValues(db,alternative) : elevationValues(db,metric,alternative);
      if (!values) return 0;
      return db.prepare("SELECT surface FROM address WHERE (?='ALL' OR suburb=?)")
        .all(alternative,alternative).filter(row=>values.has(Number(row.surface))).length;
    }
    return Number(db.prepare(`SELECT count(*) AS n FROM address
      WHERE (?='ALL' OR suburb=?) AND json_extract(metrics,?) IS NOT NULL`)
      .get(alternative,alternative,"$."+metric)?.n);
  }).catch(()=>0);
  if (count>0) area.otherArea = {suburb:alternative,count};
  return area;
}

export type ExtraData = { metrics: Metrics; lot: SurveyTree[] | null; street: SurveyTree[] | null;
  comparison: Map<string,Comparison>; study: boolean };

export function indexedSite(address: Address, mapping: PropertyMapping | null,district=false): Promise<ExtraData | null> {
  return readIndex(async (db,checkRoof) => {
    const row = db.prepare(`SELECT a.metrics,s.lot,s.street FROM address a LEFT JOIN site s ON a.surface=s.surface
      WHERE a.id=? AND a.uuid=? AND a.name=? AND a.lat=? AND a.lon=? AND a.status=?`)
      .get(address.id, address.uuid, address.full_address, address.lat, address.lon, mapping?.status ?? "");
    if (!row) return null;
    const metrics: Metrics = JSON.parse(String(row.metrics));
    // A revised land-use decision invalidates the registered roof comparison
    // only. The independently checked street and survey remain available.
    if (metrics.aerialRoof!=null) {
      try { await checkRoof(); } catch { delete metrics.aerialRoof; }
    }
    const comparison = new Map<string, Comparison>();
    const study = process.env.ADDR_EXPLORER_STUDY === "1" && Number(
      db.prepare("SELECT value FROM metadata WHERE key='comparisons'").get()?.value) > 0;
    const canopy = mapping?.canopy;
    if (study && canopy) {
      for (const r of db.prepare("SELECT item,details FROM comparison WHERE scene=?").all(canopy.scene)) {
        const binding: Comparison = JSON.parse(String(r.details));
        if (binding.image === canopy.imageSha && binding.signature === canopy.modelSignature) comparison.set(String(r.item), binding);
      }
    }
    return { metrics, comparison, study, lot: row.lot ? JSON.parse(String(row.lot)) : null,
      street: mapping?.street?.length && row.street ? JSON.parse(String(row.street)) : null };
  },district);
}
