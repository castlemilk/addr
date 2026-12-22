import { sameEvidence, type Item } from "../annotations/model";
import { recordShape } from "./shape";
import { sourceFor, valueError, type RecordAddress, type Dimension, type PropertyRecord, type Reading } from "./types";

// Imports and browser drafts can be copied or edited. A matching ID alone is insufficient.
export function matchesSource(address:RecordAddress, reading:Reading, actual:Item["source"]) {
  return sameEvidence(actual,sourceFor(address,reading));
}

const versionId = (value: unknown) => typeof value === "string" && /^[a-f0-9]{32}$/.test(value);
const encoder = new TextEncoder();
const text = (value: unknown, max: number, required = true) => typeof value === "string" &&
  (!required || value.trim().length > 0) && encoder.encode(value).length <= max;

// Standalone Fieldwork cannot ask addr to fill in a missing page. A partial or
// ambiguous file must fail before it can occupy a saved check's revision ID.
export function importSnapshot(input: unknown): PropertyRecord {
  const payload = input as PropertyRecord;
  const {address, version, dimensions, readings, page} = payload ?? {};
  if (!address || typeof address.uuid !== "string" || !/^[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}$/.test(address.uuid) ||
    !text(address.name,300) || !Number.isSafeInteger(address.id) || address.id < 0 || address.id > 0xffffffff ||
    ![address.state,address.suburb,address.postcode].every(v => typeof v === "string") ||
    !Number.isFinite(address.lon) || !Number.isFinite(address.lat) || Math.abs(address.lon)>180 || Math.abs(address.lat)>90 ||
    !versionId(version) || !Array.isArray(dimensions) || !dimensions.length || !Array.isArray(readings) || !readings.length ||
    readings.length !== page?.total || page.offset !== 0 || page.nextOffset != null) {
    throw new Error("Use a full property record JSON download from addr.");
  }
  const groups = new Map<string,Dimension>();
  for (const d of dimensions) {
    if (!d || typeof d.id !== "string" || !/^[a-z][a-z0-9-]{0,39}$/.test(d.id) || groups.has(d.id) ||
      !text(d.name,180) || !Number.isSafeInteger(d.total) || d.total < 0) {
      throw new Error("The record contains an invalid or duplicate dimension.");
    }
    groups.set(d.id,{id:d.id,name:d.name,total:0,measured:0,reviewed:0});
  }
  const keys = new Set<string>();
  const versions = new Set<string>();
  const clean = readings.map((r):Reading => {
    const group = groups.get(r?.dimension);
    if (!group || !text(r.key,200) || keys.has(r.key) || !versionId(r.version) || versions.has(r.version) ||
      !text(r.label,180) || !text(r.subject,300) || !text(r.source,1024) || !text(r.unit,60,false) ||
      !["number","text","boolean","integer"].includes(r.kind) ||
      (r.minimum != null && !Number.isFinite(r.minimum)) || (r.maximum != null && !Number.isFinite(r.maximum)) ||
      (r.minimum != null && r.maximum != null && r.minimum > r.maximum) ||
      (r.original != null && (!text(r.original,512) || valueError(r,r.original)))) {
      throw new Error("The record contains an invalid or duplicate field.");
    }
    const geometry = recordShape(r.geometry);
    if (r.geometry != null && !geometry) throw new Error("Invalid property geometry for "+r.label+".");
    keys.add(r.key);
    versions.add(r.version);
    group.total++;
    if (r.original != null) group.measured++;
    // Never import the exporting workspace's decisions or extra attributes.
    const {key,dimension,subject,label,kind,unit,source,version,original,minimum,maximum} = r;
    return {key,dimension,subject,label,kind,unit,source,version,geometry,original:original ?? undefined,
      minimum:minimum ?? undefined,maximum:maximum ?? undefined};
  });
  if (dimensions.some(d => groups.get(d.id)?.total !== d.total)) {
    throw new Error("The dimension totals do not match. Open a complete property record.");
  }
  const {id,uuid,name,suburb,state,postcode,lat,lon} = address;
  return {address:{id,uuid,name,suburb,state,postcode,lat,lon},version,dimensions:[...groups.values()],readings:clean,
    page:{limit:clean.length,total:clean.length,offset:0,nextOffset:null},
    attribution:typeof payload.attribution === "string" ? payload.attribution : "",fieldwork:"disabled",
    notes:["Imported source snapshot. Re-export from addr to check for source changes."]};
}
