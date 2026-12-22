import { credit } from "../explorer/display";
import { EvidenceError } from "../explorer/evidence-error";
import type { PropertyContext } from "../explorer/property";
import { readGroundSection } from "../ground/read";
import { siteAssessment } from "../sites/read";
import { dimensions, sourceReadings } from "./fields";
import { propertyIdentity } from "./links";
import { fingerprint } from "./identity";
import { approvedItems, reviewedFields } from "./reviews";
import { recordAddress, resolveApplications, suspendedWarning } from "./effective";
import { readingPage } from "./page";
import type { PropertyRecord, RecordQuery } from "./types";

import { referencesFor, optionalCoverage } from "./references";

export async function readPropertyRecord(context: PropertyContext, district: boolean,
  request: RecordQuery, signal: AbortSignal): Promise<PropertyRecord> {
  const {data,surfaceKey} = context;
  const address=recordAddress(context);
  const {uuid,suburb}=address;
  if (request.dimension && !Object.hasOwn(dimensions,request.dimension)) {
    throw new EvidenceError(422,"Choose a dimension returned by the property record.");
  }
  const [site, terrain] = await Promise.all([
    surfaceKey && suburb?.toUpperCase() === "MOOROOLBARK" ? siteAssessment(context).catch(optionalCoverage) : undefined,
    data.elevation ? readGroundSection(data.address,district,{key:uuid,includeUpstream:true}).catch(optionalCoverage) : undefined,
  ]);
  const reference = await referencesFor(context,site);
  const rows = sourceReadings(address,context,site,terrain,reference.fields);
  const identity = propertyIdentity(data.address,surfaceKey,data.status);
  const [own,targets]=await Promise.all([approvedItems(uuid,signal),identity.peer ? approvedItems(uuid,signal,"applied") : undefined]);
  const fieldwork = targets?.state==="unavailable" ? "unavailable" : await reviewedFields(address,rows,signal,own);
  const items=fieldwork==="connected" ? [
    ...own.items.filter(i=>i.metadata?.application),
    ...(targets?.items.filter(i=>i.source?.uuid!==uuid) ?? []),
  ] : [];
  const changes=await resolveApplications({context,address,fields:rows},items,identity,signal);
  for (const {row,applied,review} of changes) {
    row.applied=applied;
    row.reviewed=review;
  }
  const version = fingerprint([fieldwork,identity,rows.map(row => [row.version,row.reviewed,row.applied])]);
  if (request.version != null && request.version !== version) {
    throw new EvidenceError(422,"The property record changed. Reload the first page to use the latest evidence.");
  }
  const groups = Object.entries(dimensions).map(([id,name]) => {
    const fields = rows.filter(row => row.dimension === id);
    return {id,name,total:fields.length,measured:fields.filter(f => f.original != null).length,
      reviewed:fields.filter(f => f.reviewed).length};
  });
  const {page,readings} = readingPage(rows,request);
  const notes = ["Each source reading stays separate from the dated Fieldwork observation. Missing values are unknown.",
    "Only an explicitly applied, current correction changes an effective value. Official source data stays unchanged.",
    ...reference.notes,...data.warnings];
  if (changes.length!==items.length) notes.unshift(suspendedWarning);
  if (fieldwork === "unavailable") notes.unshift("Fieldwork could not be reached. Review coverage is unknown.");
  if (fieldwork === "disabled") notes.unshift("This addr service has no Fieldwork reader configured.");
  const attribution = [...new Set([credit,...reference.credits,site?.release.credit,site?.heatIndex?.credit,data.stormwater?.attribution,
    data.surveyMarks?.credit,terrain?.attribution].filter(Boolean))].join(" ");
  return {address,identity,version,fieldwork,dimensions:groups,page,readings,
    notes,attribution};
}
