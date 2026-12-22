import { current, placeLabel, type Place } from "../community/model";
import { resolvePlace } from "../community/places";
import { snapshot } from "../suburbs/database";
import { states } from "../suburbs/types";
import type { Scope } from "./model";

export type Target={scope:Scope; ancestors:string[]};

function council(code:string) {
  if (!/^\d{5}$/.test(code)) return;
  const row=snapshot().db.prepare("SELECT info FROM council WHERE code=?").get(code);
  if (!row) return;
  const info=JSON.parse(String(row.info));
  if (info.kind!=="council" || !states.includes(info.stateCode)) return;
  const scope:Scope={key:"LGA:"+code,label:info.displayName,level:"council"};
  return {scope,ancestors:["AU",info.stateCode,scope.key]};
}

// A council is an overlay, never a made-up parent of a property. Only
// published geography and verified address peers may define a target.
export function resolveTarget(key:string):Target {
  if (key.startsWith("LGA:")) {
    const result=council(key.slice(4));
    if (!result) throw new Error("Unknown council "+key);
    return result;
  }
  const {trail}=resolvePlace(key);
  return {scope:{...current(trail),label:placeLabel(trail)},ancestors:trail.map(p=>p.key)};
}

export function councilsFor(trail:Place[]) {
  const suburb=trail.find(p=>p.level==="suburb");
  if (!suburb) return [];
  const row=snapshot().db.prepare("SELECT json_extract(evidence,'$.council') AS data FROM profile WHERE sal=?").get(suburb.key);
  if (!row?.data) return [];
  const main=JSON.parse(String(row.data));
  const parts:{lga:string;share:number}[]=main.overlaps?.length ? main.overlaps : [main];
  return parts.flatMap(part=>{
    const target=council(part.lga);
    if (!target || target.ancestors[1]!==trail[1].key) return [];
    return [{scope:target.scope,partial:parts.length>1 || part.share<1}];
  });
}

export function coverage(trails:Place[][]) {
  const here=new Set<string>(), broader=new Set<string>();
  const partial=new Map<string,Scope>(),councils=new Map<string,Scope>();
  for (const trail of trails) {
    here.add(current(trail).key);
    for (const p of trail) broader.add(p.key);
    for (const match of councilsFor(trail)) {
      broader.add(match.scope.key);
      councils.set(match.scope.key,match.scope);
      if (match.partial) partial.set(match.scope.key,match.scope);
    }
  }
  return {here:[...here],broader:[...broader],partial:[...partial.values()],councils:[...councils.values()]};
}
