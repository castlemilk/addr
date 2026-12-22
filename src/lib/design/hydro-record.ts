import type { WaterAsset } from "./types";
import catalogue from "./vicmap-hydro.json";

const groups = new Map(Object.entries(catalogue.groups));

// Validate the same identifier, type and date fields when reading the
// archive and when joining pages for a download.
export function validHydroRecord(layer:string,sourceId:string,record:WaterAsset["vicmap"]) {
  const group=groups.get(layer);
  if (!group || !record || typeof sourceId!=="string" || !sourceId.startsWith(group.source+".")) return false;
  const {ufi,pfi,code,qualityId,created}=record;
  return Object.hasOwn(group.codes,code) && [ufi,pfi,qualityId].every(v=>Number.isInteger(v) && v>=0 && v<2**32) &&
    ufi>0 && pfi>0 && typeof created==="string" && Number.isFinite(Date.parse(created));
}
