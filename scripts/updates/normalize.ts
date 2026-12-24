import { createHash } from "node:crypto";
import { australian, categories, eventDay, measures, stages, type Category, type Observation, type Update } from "../../src/lib/updates/model";
export { australian, eventDay };
import { resolvePlace } from "../../src/lib/community/places";
import { publicMode } from "../../src/lib/public/mode";
import { councilsFor, resolveTarget, type Target } from "../../src/lib/updates/scope";

export type Source={
  id:string; name:string; url:string; targets:Target[]; config:string; category:Category; credit?:string; manual:boolean;
};
export type Row={id:string; update:Update; targets:Target[]};
export type Input=Omit<Update,"scopes"|"category"> & {id?:string; category?:Category; places?:string[]};
export const digest=(s:string)=>createHash("sha256").update(s).digest("hex");

export function check(value:unknown,message:string):asserts value {
  if (!value) throw new Error(message);
}
export function object(value:unknown):asserts value is Record<string,unknown> {
  check(value && typeof value==="object" && !Array.isArray(value),"Expected an object");
}
export function text(value:unknown,max:number) {
  check(typeof value==="string" && value.trim() && value.length<=max &&
    !/[\p{Cc}\u202a-\u202e\u2066-\u2069]/u.test(value),"Invalid or oversized field");
  return value.trim().replace(/\s+/g," ");
}
export function link(raw:unknown) {
  const url=new URL(text(raw,2048));
  check(url.protocol==="https:" && !url.username && !url.password && !url.port &&
    !/^(?:localhost|.*\.local(?:host)?|\[.*\]|[\d.]+)$/i.test(url.hostname),"Use a public HTTPS URL");
  for (const key of Array.from(url.searchParams.keys())) {
    check(!/^(?:token|api_?key|access_token|signature|password|auth)$/i.test(key),"Private link");
    if (/^(?:utm_.*|fbclid|gclid|mc_[ce]id)$/i.test(key)) url.searchParams.delete(key);
  }
  check(url.href.length<=2048,"URL too long");
  return url.href;
}
export function day(value:unknown) {
  check(typeof value==="string" && /^\d{4}-\d{2}-\d{2}$/.test(value) && Number.isFinite(Date.parse(value)) &&
    new Date(value).toISOString().slice(0,10)===value,"Invalid calendar date");
  return value;
}

function targets(places:unknown) {
  check(Array.isArray(places) && places.length>0 && places.length<=32,"Supply 1–32 locations");
  const entries=new Map<string,Target>();
  for (const place of places) {
    const key=text(place,160);
    // The public release has no streets, so a notice for one is shown for its suburb.
    const target=resolveTarget(publicMode() ? key.replace(/^(\d{5}):.*$/,"$1") : key);
    entries.set(target.scope.key,target);
  }
  return [...entries.values()].sort((a,b)=>a.scope.key.localeCompare(b.scope.key));
}

export function prepareSource(value:unknown,config=""):Source {
  object(value);
  const id=text(value.id,64);
  check(/^[a-z0-9][a-z0-9-]*$/.test(id),"Invalid source key");
  const category=text(value.category,30) as Category;
  check(Object.hasOwn(categories,category),"Unknown source category");
  const source={id,name:text(value.name,120),url:link(value.url),category,targets:targets(value.places),
    credit:value.credit===undefined ? undefined : text(value.credit,240)};
  return {...source,manual:!config,config:digest(JSON.stringify([source,config]))};
}

function contained(target:Target,source:Source) {
  return source.targets.some(({scope})=>{
    if (target.ancestors.includes(scope.key)) return true;
    if (scope.level!=="council" || target.scope.level==="council") return false;
    const {trail}=resolvePlace(target.scope.key);
    return councilsFor(trail).some(p=>p.scope.key===scope.key);
  });
}

function observation(raw:unknown):Observation {
  object(raw);
  const {period,value,previous,preliminary,geography}=raw;
  const measure=measures.find(m=>m===raw.measure);
  check(measure,"Invalid measure");
  function point(period:unknown,value:unknown) {
    check(typeof period==="string" && /^\d{4}(?:-(?:0[1-9]|1[0-2]|Q[1-4]))?$/.test(period) &&
      typeof value==="number" && Number.isSafeInteger(value) && value>=0,"Invalid observation");
    return {period,value};
  }
  const current=point(period,value);
  const result:Observation={measure,...current};
  if (previous!==undefined) {
    object(previous);
    result.previous=point(previous.period,previous.value);
    check(result.previous.period<current.period && result.previous.period.length===current.period.length,"Invalid comparison period");
  }
  if (preliminary===true) result.preliminary=true;
  if (geography!==undefined) result.geography=text(geography,32);
  return result;
}

const fields=new Set(["id","observation","url","title","summary","category","places","stage","publishedOn","registeredOn","issuedOn","effectiveOn","updatedOn",
  "closesOn","reference","publisher","match","reviewedOn"]);
export function normalize(source:Source,raw:unknown):Row {
  object(raw);
  check(Object.keys(raw).every(key=>fields.has(key)),"Unknown item field");
  const url=link(raw.url);
  const id=digest(source.id+"\0"+(raw.id===undefined ? url : text(raw.id,2048))).slice(0,32);
  const areas=raw.places===undefined ? source.targets : targets(raw.places);
  check(areas.every(area=>contained(area,source)),"Item outside declared source area");
  const category=raw.category===undefined ? source.category : text(raw.category,30) as Category;
  check(Object.hasOwn(categories,category),"Unknown item category");
  const update:Update={title:text(raw.title,512),category,url,scopes:areas.map(a=>a.scope)};
  if (raw.observation!==undefined) {
    check(category==="data" && areas.length===1,"An observation needs one data area");
    update.observation=observation(raw.observation);
  }
  if (raw.stage!==undefined) {
    const stage=text(raw.stage,30) as keyof typeof stages;
    check(Object.hasOwn(stages,stage),"Unknown publication stage");
    update.stage=stage;
  }
  if (raw.match!==undefined) {
    check(raw.match==="headline" || raw.match==="permit" ||
      (raw.match==="project" && areas.length===1 && areas[0].scope.level==="suburb"),"Unknown location evidence");
    update.match=raw.match;
  }
  if (raw.summary!==undefined) update.summary=text(raw.summary,600);
  if (raw.publisher!==undefined) update.publisher=text(raw.publisher,160);
  if (raw.reference!==undefined) update.reference=text(raw.reference,120);
  for (const key of ["publishedOn","registeredOn","issuedOn","updatedOn","effectiveOn","closesOn"] as const) {
    if (raw[key]!==undefined) update[key]=day(raw[key]);
  }
  check(!update.updatedOn || !update.publishedOn || update.updatedOn>=update.publishedOn,"Update precedes publication");
  if (raw.reviewedOn!==undefined) {
    const reviewed=day(raw.reviewedOn);
    check(source.manual && reviewed<=australian.format(Date.now()) && reviewed>=(eventDay(update)??""),
      "A review needs a manual source and a date between publication and today");
    update.reviewedOn=reviewed;
  }
  check(update.stage!=="proposal" || !update.effectiveOn,"Proposal cannot have a confirmed start");
  return {id,update,targets:areas};
}

export function batch(source:Source,items:unknown) {
  check(Array.isArray(items) && items.length<=5000,"Expected up to 5,000 items");
  const rows=new Map<string,Row>();
  for (const item of items) {
    const row=normalize(source,item);
    const previous=rows.get(row.id);
    if (previous) {
      const a=previous.update,b=row.update;
      if (JSON.stringify(a)===JSON.stringify(b)) continue;
      // Some feeds overlap when a publisher corrects a story. Prefer the
      // newest explicit revision, never the incidental order of the feed.
      const before=eventDay(a),after=eventDay(b);
      check(before && after && before!==after,"Conflicting records for the same item");
      if (before>after) continue;
    }
    rows.set(row.id,row);
  }
  return [...rows.values()];
}
