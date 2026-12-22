import { sameEvidence } from "../annotations/model";
import { propertyOperation, propertyPath } from "../property-links";
import type { PropertyRecord, Reading } from "./types";

export async function recordPage(key: string, params: {includeGeometry?:boolean; reviewedOnly?: boolean; dimension?:string; version?: string; offset?: number; limit?: number},
  signal: AbortSignal) {
  const limit = propertyOperation("propertyRecord").parameters.find(p=>p.name==="limit")?.schema;
  const query = new URLSearchParams({includeGeometry:"true"});
  if (limit && "maximum" in limit) query.set("limit",String(limit.maximum));
  for (const [k,v] of Object.entries(params)) if (v != null) query.set(k,String(v));
  const response = await fetch(propertyPath("propertyRecord",key)+"?"+query,{signal,cache:"no-store"});
  if (!response.ok) {
    const reason = await response.json().catch(() => ({}));
    throw new Error(reason.message || (response.status === 404 ? "No record for this address." : "Property data is unavailable."));
  }
  const data: PropertyRecord = await response.json();
  if (!data.address?.uuid || !data.version || !Array.isArray(data.readings) || !data.page) {
    throw new Error("This service did not return a property record.");
  }
  if (data.address.uuid !== key && String(data.address.id) !== key) {
    throw new Error("The record belongs to a different address. Reload this address.");
  }
  if (!Number.isSafeInteger(data.page.total) || data.page.total < 0 || data.page.offset !== (params.offset ?? 0)) {
    throw new Error("Unexpected property record page. Reload this address.");
  }
  return data;
}

export async function loadRecord(key: string, signal: AbortSignal, reviewedOnly = false, includeGeometry = true, dimension?:string) {
  const first = await recordPage(key,{reviewedOnly,includeGeometry,dimension},signal);
  const readings = [...first.readings];
  let offset = first.page.nextOffset;
  while (offset != null) {
    if (!Number.isSafeInteger(offset) || offset !== readings.length || offset >= first.page.total) {
      throw new Error("Incomplete property record. Reload this address.");
    }
    const more = await recordPage(key,{version:first.version,offset,reviewedOnly,includeGeometry,dimension},signal);
    if (!sameEvidence(more.address,first.address) || more.version !== first.version || !more.readings.length ||
      more.page.total !== first.page.total || more.fieldwork !== first.fieldwork) {
      throw new Error("Property data changed. Reload this address.");
    }
    readings.push(...more.readings);
    offset = more.page.nextOffset;
  }
  if (readings.length !== first.page.total) throw new Error("Incomplete property record. Reload this address.");
  const keys = new Set<string>(), versions = new Set<string>();
  for (const reading of readings) {
    if (!reading?.key || !reading.version || keys.has(reading.key) || versions.has(reading.version) ||
      (dimension && reading.dimension!==dimension) || (reviewedOnly && !reading.reviewed)) {
      throw new Error("The property record has duplicate or unexpected fields. Reload this address.");
    }
    keys.add(reading.key);
    versions.add(reading.version);
  }
  return {...first,readings,page:{...first.page,limit:readings.length,nextOffset:null}};
}

export const recordQuery = (uuid?: string, field?: string) => {
  const params = new URLSearchParams({properties:"1"});
  if (uuid) params.set("addressUuid",uuid);
  if (field) params.set("reading",field);
  return "?"+params;
};

export function sourceMatches(reading: Reading, query: string) {
  if (!query.trim()) return true;
  const fields = [reading.label,reading.key,reading.dimension,reading.subject,reading.source,reading.original,reading.unit,reading.reviewed?.value]
    .join(" ").toLocaleLowerCase();
  return query.trim().toLocaleLowerCase().split(/\s+/).every(word => fields.includes(word));
}
