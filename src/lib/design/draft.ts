import { readBudget,type Budget } from "./economics";
import { sitePin } from "../sites/types";
import { propertyPath } from "../property-links";
import { footprint, type Frame, type XY } from "./geometry";
import type { DesignDetail, EventInput, GroundInput, Setbacks, SunInput } from "./types";

export type Draft = { points:XY[]; budget?:Budget; ground?:GroundInput; event:EventInput; sun:SunInput; outletPercent?:number; setbacks?:Setbacks; staleSetbacks?:boolean };
// Only verified address aliases share a draft. Never use the lot ID here:
// units on the same outline can correspond to different households.
function identities({uuid,assessment}:DesignDetail) {
  const match = sitePin(assessment.site,uuid);
  return match?.local ? [match.local.uuid,match.uuid] : [uuid];
}
export function draftKeys(data:DesignDetail) {
  return identities(data).map(key=>`addr.design.v1.${data.snapshot}.${key}`);
}
export const asPolygon = (frame: Frame, points: XY[]) =>
  points.length ? JSON.stringify(points.map(frame.world)) : undefined;

export function designUrl(addressKey:string) {
  return propertyPath("design",addressKey)+"?detail=true";
}

export function designQuery(snapshot:string, {event,sun,outletPercent,setbacks,ground}:Draft, polygon?:string,
  planningVersion?:string, surfacePolygon?:string, rainRecord?:string) {
  const {setbackM,streetSetbackM,avoidCodes} = setbacks??{};
  const {rainMm,...common} = event;
  return {snapshot,...common,...(rainRecord ? {rainRecord} : {rainMm}),...sun,...(polygon && {polygon}),...(polygon && outletPercent!=null && {outletPercent}),
    ...(ground && surfacePolygon && {surfacePolygon,surfaceType:ground.type,surfaceRetentionMm:ground.retentionMm}),
    ...(planningVersion && {planningVersion}),...(setbacks && {setbackM,streetSetbackM}),
    ...(avoidCodes?.length && {avoidCodes:avoidCodes.join(",")})};
}

// Settings refer to a specific planning release. A changed release must
// never reinterpret an old exclusion or discard an otherwise valid sketch.
function savedSettings(data:DesignDetail, version:unknown, settings?:Setbacks) {
  if (!settings || version!==data.planning?.version) return;
  const {setbackM,streetSetbackM,avoidCodes} = settings;
  if (![setbackM,streetSetbackM].every(n=>Number.isFinite(n) && n>=0 && n<=100) ||
      (streetSetbackM && !data.planning?.streetEdges.length) ||
      !Array.isArray(avoidCodes) || avoidCodes.length>20 || new Set(avoidCodes).size!==avoidCodes.length ||
      !avoidCodes.every(code=>data.planning?.controls.some(c=>c.code===code))) return;
  return {setbackM,streetSetbackM,avoidCodes};
}

function savedOutline(frame:Frame, ring:unknown) {
  if (typeof ring!=="string") return;
  try { return footprint(frame,ring); }
  catch { return; } // A bad outline must not discard an independent valid sketch.
}

function savedGround(frame:Frame, ring:unknown, type:unknown, retentionMm:unknown):GroundInput | undefined {
  if ((type!=="paving" && type!=="garden") ||
    typeof retentionMm!=="number" || !Number.isFinite(retentionMm) || retentionMm<0 || retentionMm>1000) return;
  const points = savedOutline(frame,ring);
  if (points) return {points,type,retentionMm};
}

export function decodeDraft(data:DesignDetail, frame:Frame, raw?:string | null): Draft {
  const {rainMm,lossMm,storageL} = data.rain;
  const {heightM,season,hour} = data.sun;
  const initial:Draft = {points:[],event:{rainMm,lossMm,storageL},sun:{heightM,season,hour}};
  if (!raw) return initial;
  try {
    const {polygon,event,sun,outletPercent,planningVersion,setbacks:settings,
      surfacePolygon,surfaceType,surfaceRetentionMm,budget} = JSON.parse(raw);
    const costs=readBudget(budget);
    if (costs) initial.budget=costs;
    const ground = savedGround(frame,surfacePolygon,surfaceType,surfaceRetentionMm);
    const setbacks = savedSettings(data,planningVersion,settings);
    const planning = setbacks ? {setbacks} : settings ? {staleSetbacks:true} : {};
    const points = savedOutline(frame,polygon);
    if (!points && !ground) return {...initial,...planning};
    if (!Number.isFinite(sun.heightM) || sun.heightM<1 || sun.heightM>12 ||
      !Number.isInteger(sun.hour) || sun.hour<9 || sun.hour>16 || !["summer","winter"].includes(sun.season) ||
      ![event.rainMm,event.lossMm,event.storageL].every(n=>Number.isFinite(n) && n>=0) ||
      event.rainMm>1000 || event.lossMm>1000 || event.storageL>1000000) return initial;
    return {
      ...initial,points:points??[],...planning,...(ground && {ground}),
      event:{rainMm:event.rainMm,lossMm:event.lossMm,storageL:event.storageL},
      sun:{heightM:sun.heightM,season:sun.season,hour:sun.hour},
      ...(points && Number.isFinite(outletPercent) && outletPercent>=0 && outletPercent<=100 && {outletPercent}),
    };
  } catch { /* A stale or malformed local draft must not prevent opening a site. */ }
  return initial;
}

/** Recheck earlier inputs against this address and outline. Never carry over
 * computed results, observations, or settings from a changed planning release.
 * Copying is an explicit action and leaves the original storage key alone. */
export function earlierDrafts(data:DesignDetail, frame:Frame) {
  const releases=new Set<string>();
  const ids=identities(data);
  const results:{release:string;draft:Draft}[]=[];
  try {
    for (let i=0;i<localStorage.length;i++) {
      const match=/^addr\.design\.v1\.([0-9a-f]{24})\.([^.]+)$/.exec(localStorage.key(i)??"");
      if (match && match[1]!==data.snapshot && ids.includes(match[2])) releases.add(match[1]);
    }
    for (const release of releases) {
      const draft=readDraft({...data,snapshot:release},frame);
      if (draft.points.length || draft.ground || draft.setbacks) results.push({release,draft});
    }
  } catch { /* Storage is optional, including in private browsing. */ }
  return results;
}

export function storeDraft(data:DesignDetail, frame:Frame, draft:Draft) {
  const polygon = asPolygon(frame,draft.points);
  try {
    const keys = draftKeys(data);
    if (polygon || draft.ground || draft.setbacks || draft.budget) localStorage.setItem(keys[0],JSON.stringify({
      surfacePolygon:draft.ground && asPolygon(frame,draft.ground.points),surfaceType:draft.ground?.type,
      surfaceRetentionMm:draft.ground?.retentionMm,
      polygon,event:draft.event,sun:draft.sun,outletPercent:draft.outletPercent,budget:readBudget(draft.budget),
      setbacks:draft.setbacks,planningVersion:data.planning?.version,
    }));
    else localStorage.removeItem(keys[0]);
    if (!polygon) for (const key of keys.slice(1)) localStorage.removeItem(key);
    return true;
  } catch { return false; }
}

export function readDraft(data:DesignDetail, frame:Frame) {
  try {
    // A draft saved under a district UUID before the alias was recognised
    // remains readable. New edits always go to the same primary key.
    for (const key of draftKeys(data)) {
      const raw = localStorage.getItem(key);
      if (raw) {
        const draft = decodeDraft(data,frame,raw);
        if (draft.points.length || draft.ground || draft.setbacks || draft.staleSetbacks || draft.budget) return draft;
      }
    }
  } catch { /* In private browsing a sketch can still be used in memory. */ }
  return decodeDraft(data,frame);
}
