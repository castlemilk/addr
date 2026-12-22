import { isDeepStrictEqual } from "node:util";
import { recordShape } from "./shape";
import { checkId, factAdapter, factProject, methods, sourceFor, valueError,
  type FieldCheck, type Reading, type RecordAddress, type Review } from "./types";

export function publicReview(address: RecordAddress, field: Reading, item: FieldCheck): Review | undefined {
  if (item.projectId !== factProject || item.adapter !== factAdapter || item.id !== checkId(field)
    || item.status !== "approved" || !Number.isSafeInteger(item.revision) || item.revision < 2
    || !isDeepStrictEqual(item.source, sourceFor(address,field))) return;
  const meta = item.metadata;
  // Keep holdouts private even if an imported or inconsistent response
  // also carries sharing or application flags.
  if (meta?.independent !== undefined ||
    (item.tags != null && (!Array.isArray(item.tags) || item.tags.includes("holdout")))) return;
  if (meta?.share !== true || (meta.action !== "correct" && meta.action !== "confirm")
    || typeof meta.value !== "string" || valueError(field,meta.value)
    || (meta.action === "confirm" && field.original !== meta.value)
    || typeof meta.method !== "string" || !Object.hasOwn(methods,meta.method)
    || typeof meta.observedOn !== "string" || !/^\d{4}-\d\d-\d\d$/.test(meta.observedOn)) return;
  return {value: meta.value, method: meta.method, observedOn: meta.observedOn, revision: item.revision,
    confirmed: meta.action === "confirm", geometry: recordShape(item.annotations?.[0]?.geometry)};
}

// Opt-in local reader. The request cannot set a host, token, project or arbitrary filter.
// Buffer the whole list before attaching anything. An incomplete page is an outage.
type ApprovalList = { state:"connected" | "unavailable" | "disabled"; items:FieldCheck[] };
export async function approvedItems(uuid:string, signal?:AbortSignal, filter:"address"|"applied"="address"):Promise<ApprovalList> {
  const failed:ApprovalList={state:"unavailable",items:[]};
  const port = process.env.ADDR_FIELDWORK_PORT;
  if (!port) return {state:"disabled",items:[]};
  if (!/^[1-9]\d{0,4}$/.test(port) || Number(port) > 65535) return failed;
  const timeout = AbortSignal.timeout(3500);
  const controller = signal ? AbortSignal.any([signal,timeout]) : timeout;
  const items:FieldCheck[]=[];
  const seen = new Set<string>();
  let cursor = "";
  try {
    do {
      if (seen.has(cursor) || seen.size >= 100) return failed;
      seen.add(cursor);
      const params = new URLSearchParams({projectId: factProject, status:"approved", adapter:factAdapter,
        tag:filter+":"+uuid, limit:"100",cursor});
      const response = await fetch(`http://127.0.0.1:${port}/api/v1/items?${params}`,
        {redirect:"error",signal:controller,cache:"no-store",credentials:"omit"});
      if (!response.ok) return failed;
      const page: {items:FieldCheck[];nextCursor?:string} = await response.json();
      if (!Array.isArray(page.items) || (page.nextCursor != null && typeof page.nextCursor !== "string")) return failed;
      if (page.items.length>100 || page.items.some(item=>typeof item?.id!=="string")) return failed;
      items.push(...page.items);
      cursor = page.nextCursor || "";
    } while (cursor);
  } catch (error) {
    if (signal?.aborted) throw error;
    return failed;
  }
  return {state:"connected",items};
}

export async function reviewedFields(address: RecordAddress, fields: Reading[], signal?: AbortSignal, list?:ApprovalList) {
  const {items,state} = list ?? await approvedItems(address.uuid,signal);
  const byId = new Map(fields.map(field => [checkId(field),field]));
  for (const item of items) {
    const field = byId.get(item.id);
    if (!field) continue;
    const review = publicReview(address,field,item);
    if (review) field.reviewed = review;
  }
  return state;
}
