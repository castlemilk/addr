import { draftKey } from "../annotations/drafts";
import { deviceCopy, scanCopies } from "./device";
import type { Measurement } from "./measurement";

// Store only what the measurer entered and the identity of the target.
// This is never a Fieldwork item. Restoring it cannot reinstate consent,
// reveal the estimate, or overwrite an ordinary check editor's recovery copy.
export type MeasurementDraft=Measurement & {
  uuid:string; address:string; label:string; version:string; site:string; revision:number; savedAt:string;
};
const prefix="measurement-";
const hash=(s:unknown)=>typeof s==="string" && /^[a-f0-9]{32}$/.test(s);
const slot=(version:string)=>draftKey(prefix+version);

const valid=(d:MeasurementDraft,version:string)=>d && hash(version) && d.version===version && hash(d.site) &&
  typeof d.uuid==="string" && /^[a-z0-9_-]{1,128}$/.test(d.uuid) && typeof d.address==="string" &&
  typeof d.label==="string" && Number.isSafeInteger(d.revision) && d.revision>=0 &&
  (d.method==="site" || d.method==="survey") && typeof d.value==="string" && d.value.length<=512 &&
  typeof d.evidence==="string" && d.evidence.length<=3000 && typeof d.observedOn==="string" &&
  typeof d.savedAt==="string" && Number.isFinite(Date.parse(d.savedAt));

function getCopy(version:string) {
  return deviceCopy(prefix+version,raw=>{
    const data:MeasurementDraft=JSON.parse(raw);
    if (!valid(data,version)) throw new Error("Invalid measurement.");
    return data;
  });
}
const unreadable=()=>new Error("Resolve the unreadable measurement in Model accuracy first.");

export function readMeasurement(version:string):MeasurementDraft|undefined {
  const {value,damaged}=getCopy(version);
  if (damaged) throw unreadable();
  return value;
}

export function scanMeasurementDrafts() {
  return scanCopies(prefix,id=>getCopy(id.slice(prefix.length)));
}

export function measurementDrafts() {
  const {drafts,damaged}=scanMeasurementDrafts();
  if (damaged.length) throw unreadable();
  return drafts;
}

export function checkMeasurementCopy(version:string,previous?:MeasurementDraft) {
  if (JSON.stringify(readMeasurement(version))!==JSON.stringify(previous)) {
    throw new Error("This measurement changed in another tab. Download your copy before reopening it.");
  }
}

export function saveMeasurementCopy(next:MeasurementDraft,previous?:MeasurementDraft) {
  if (!valid(next,next.version)) throw new Error("Check the measurement details before saving a draft.");
  checkMeasurementCopy(next.version,previous);
  localStorage.setItem(slot(next.version), JSON.stringify(next));
}

export function clearMeasurementCopy(copy:MeasurementDraft) {
  checkMeasurementCopy(copy.version,copy);
  localStorage.removeItem(slot(copy.version));
}
