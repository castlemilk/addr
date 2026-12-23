import { positive,type SiteRecordJson,type Totals } from "./types";

export type Side="planning"|"study";
export const areaOf=(s:SiteRecordJson,side:Side)=>side==="planning" ? s.planningM2 : s.studyM2;
export const buildingOf=(s:SiteRecordJson,side:Side)=>side==="planning" ? s.planningBuildingM2 : s.studyBuildingM2;

/** What one map says about one block. A block without a reading is never called clear. */
export function mapSays(s:SiteRecordJson,side:Side) {
  const area=areaOf(s,side),building=buildingOf(s,side);
  if (area==null) return "This map has no reading for the block.";
  if (!positive(area)) return "This map doesn’t mark the block. That isn’t proof it can’t flood, only that this map says nothing.";
  return building==null ? "It’s marked on part of the block. Whether that reaches the house isn’t known." :
    building>0 ? "It’s marked on part of the block, and reaches the mapped building." : "It’s marked on part of the block, and misses the mapped building.";
}

/** How many blocks each map marks. The four-way split needs both maps to cover every block, or it would mislead. */
export function split(t:Totals,study:boolean):[label:string,value:number][] {
  if (study && t.compared===t.sites && t.sites>0) return [["On the planning map only",t.planningHits-t.both],["On both maps",t.both],
    ["On the study only",t.studyHits-t.both],["On neither map",t.sites-t.planningHits-t.studyHits+t.both]];
  return [["On the planning map",t.planningHits],["Not on it",t.planningChecked-t.planningHits],...(t.sites>t.planningChecked ? [["No reading",t.sites-t.planningChecked]] as [string,number][] : []),
    ...(study ? [["On the study",t.studyHits]] as [string,number][] : [])];
}

/** The study stays on the computer that holds it, so a copy opened from anywhere else doesn't draw it. */
export const onThisComputer=(host:string)=>/^(?:localhost|(?:[a-z0-9-]+\.)*localhost|127(?:\.\d{1,3}){3}|\[::1\])$/i.test(host);
