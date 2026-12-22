import { existsSync } from "node:fs";
import { planningDigest, planningFile, planningManifest } from "../sites/controls";
import { DatabaseSync } from "node:sqlite";
import { EvidenceError } from "../explorer/evidence-error";
import type { Assessment } from "../sites/types";
import type { DesignQuery, Planning, Setbacks } from "./types";

function unavailable(note:string):Planning {
  return {
    available:false,version:"",credit:"",sources:[],controls:[],propertyPfis:[],parcels:[],boundaries:[],
    fieldnotePoints:0,streetEdges:[],cadastreStatus:"unavailable",note,
  };
}

// The public index is optional and works with either flood-study setting.
// Bind the result to the exact outline and source releases, never to the nearest pin.
export function readPlanning({site,release}:Assessment, file=planningFile): Planning {
  if (!existsSync(file)) return unavailable("Planning and parcel records are not installed for this district.");
  try {
    const db = new DatabaseSync(file,{readOnly:true});
    try {
      const manifest = planningManifest(db,release);
      if (!manifest) return unavailable("The planning index belongs to a different district release.");
      const {version,sources,credit} = manifest;
      const row = db.prepare("SELECT result,digest FROM site WHERE key=?").get(site.key);
      if (!row) return unavailable("No verified planning coverage for this outline.");
      if (planningDigest(version+site.key+row.result)!==row.digest) throw Error("Planning record changed");
      return {
        ...JSON.parse(String(row.result)), available:true, version, sources, credit,
        note:"Map snapshots can differ from current controls and title boundaries. Check the scheme and a licensed survey before relying on a line. Setbacks and exclusions are personal assumptions.",
      };
    } finally { db.close(); }
  } catch (error) {
    console.error("Cannot verify local planning evidence",error);
    return unavailable("The local planning index could not be verified.");
  }
}

export function requestedSetbacks(plan:Planning, q:DesignQuery):Setbacks {
  if (q.planningVersion!=null && plan.version!==q.planningVersion) {
    throw new EvidenceError(422,"The planning release changed or is unavailable. Refresh this site.");
  }
  const {setbackM=0,streetSetbackM=0} = q;
  const avoidCodes = q.avoidCodes?.split(",") ?? [];
  if (streetSetbackM && !plan.streetEdges.length) {
    throw new EvidenceError(422,"No street edge is identified for this outline. Use the all-edge distance.");
  }
  if (new Set(avoidCodes).size!==avoidCodes.length) throw new EvidenceError(400,"Choose each code once.");
  if (avoidCodes.some(code=>!plan.controls.some(c=>c.code===code))) {
    throw new EvidenceError(422,"Choose a code mapped on this site. Check planning coverage first.");
  }
  return {setbackM,streetSetbackM,avoidCodes};
}

export function summarisePlanning(plan:Planning):Planning {
  return {
    ...plan, boundaries:[],
    parcels:plan.parcels.map(p=>({...p,geometry:undefined})),
    controls:plan.controls.map(p=>({...p,geometry:undefined,parts:p.parts?.map(part=>({...part,geometry:undefined}))})),
    streetEdges:plan.streetEdges.map(p=>({...p,geometry:undefined})),
  };
}
