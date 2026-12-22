import type { PlainMessage } from "@bufbuild/protobuf";
import type { QueryPropertyQualityResponse } from "../../gen/property/v1/record_pb";
import { propertyOperation } from "../property-links";
import { METRICS, type AreaRow } from "../explorer/types";
import type { FieldCheck } from "./types";

export type Report = PlainMessage<QueryPropertyQualityResponse>;
export type QualityRow = Report["rows"][number];
export type QualityPin = AreaRow & {row:QualityRow};

export const signalLabels = {
  all:"Addresses", conflict:"Conflicting", stale:"Source changed", review:"Check identity",
  outlier:"Unusual", missing:"No reading", verified:"Verified", linked:"Linked",
};
export const palette = {conflict:"#b42e4b",stale:"#7543ae",review:"#b5760b",outlier:"#c64b17",missing:"#82959f",
  verified:"#007659",linked:"#1b6ca1",all:"#367a79"};
export type Signal = keyof typeof signalLabels;
export const linkReasons:Record<string,string>={
  name_and_property:"Both registers agree on the address, unit and lot. Both pins lie inside the same outline.",
  address_point_outside:"The address pin falls outside the named lot. Confirm the property and unit before recording a site measurement.",
  position_conflict:"The name matches, but the positions disagree. Each register keeps its own checks.",
  proposed_name_and_pin:"Only a proposed district address matched.",
  name_and_pin:"The name and pin are close. The official lot could not be confirmed.",
  ambiguous_name:"Several active records have this name. Check the unit and lot.",
  no_exact_active_name:"No exact active district address matches this record.",
  different_site:"The registered site outlines differ.",
  pin_review:"Both pins must be inside the lot before linking.",
  ambiguous_link:"More than one local address points to this district record.",
  source_mismatch:"The current address or lot does not match the link.",
  index_mismatch:"The other source was absent or changed in this comparison.",
  register_unavailable:"The second register could not be checked.",
  one_register:"One register available.",
};

export async function readQuality(suburb:string,metric:string,signal:AbortSignal,onPage:(loaded:number,total:number)=>void):Promise<Report>{
  const operation=propertyOperation("propertyQuality");
  const spec=operation.parameters.find(p=>p.name==="limit")?.schema;
  const limit=spec && "maximum" in spec ? Number(spec.maximum) : 50;
  const params=new URLSearchParams({suburb,metric,limit:String(limit)});
  const rows:QualityRow[]=[];
  const seen=new Set<string>();
  const identities=new Set<string>();
  let report:Report|undefined;
  for (;;) {
    const response=await fetch(operation.path+"?"+params,{signal:AbortSignal.any([signal,AbortSignal.timeout(45000)]),cache:"no-store"});
    if (!response.ok) throw new Error(response.status===422 ? "The source changed. Refresh to compare one version." :
      response.status===404 ? "No register is installed for this suburb." : "The address register is unavailable.");
    const page:Report=await response.json();
    report ??= page;
    if (!page.version || page.version!==report.version || !page.page || page.page.offset!==rows.length ||
      page.suburb!==suburb || page.metric!==metric || !Object.hasOwn(METRICS,metric) || page.page.total!==report.addresses ||
      !Array.isArray(page.rows) || page.rows.some(r=>!r.groupId || !r.uuid || !Number.isFinite(r.lon) || !Number.isFinite(r.lat))) {
      throw new Error("Incomplete quality report. Refresh and retry.");
    }
    for (const row of page.rows) {
      if (seen.has(row.groupId)) throw new Error("Duplicate property in quality report.");
      if ((row.state==="linked")!==Boolean(row.peerUuid) || Math.abs(row.lat)>90 || Math.abs(row.lon)>180) {
        throw new Error("Invalid address in quality report. Refresh and retry.");
      }
      for (const uuid of [row.uuid,row.peerUuid]) {
        if (!uuid) continue;
        if (identities.has(uuid)) throw new Error("Duplicate address in quality report.");
        identities.add(uuid);
      }
      seen.add(row.groupId);
      rows.push(row);
    }
    onPage(rows.length,report.addresses);
    if (page.page.nextOffset==null && rows.length===report.addresses) return {...report,rows};
    if (!page.rows.length || page.page.nextOffset!==rows.length || rows.length>=report.addresses) {
      throw new Error("The last page of addresses was incomplete.");
    }
    params.set("offset",String(rows.length));params.set("version",report.version);
  }
}

export function signalsFor(row:QualityRow,checks:Map<string,FieldCheck[]>,results?:Record<string,string>) {
  const items=[...checks.get(row.uuid) ?? [],...row.peerUuid && checks.get(row.peerUuid) || []];
  const stale=items.filter(c=>results?.[c.id]==="Source changed");
  const approved=items.filter(c=>results?.[c.id]==="Current" && c.status==="approved" && !c.tags.includes("flag"));
  const signals:Signal[]=[];
  if (row.differences.length) signals.push("conflict");
  if (stale.length) signals.push("stale");
  if (row.state==="review") signals.push("review");
  if (row.outlier) signals.push("outlier");
  if (row.value==null && row.peerValue==null) signals.push("missing");
  if (approved.length) signals.push("verified");
  if (row.state==="linked") signals.push("linked");
  return {signals,stale,approved};
}
