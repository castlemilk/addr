import { connectionSettings, getConnectionGeneration } from "../annotations/api";
import { draftKey } from "../annotations/drafts";

export function recordWorkspace() {
  let storage:string|undefined;
  try {storage=draftKey("");} catch { /* A blocked device store cannot establish workspace identity. */ }
  return {generation:getConnectionGeneration(),service:connectionSettings().url,storage};
}

export type Workspace=ReturnType<typeof recordWorkspace>;

export function sameWorkspace(scope:Workspace) {
  if (!scope.storage || scope.generation!==getConnectionGeneration() || scope.service!==connectionSettings().url) return false;
  try {return scope.storage===draftKey("");} catch {return false;}
}

// Keep a malformed device entry available for local recovery. A storage
// failure is different: we don't know what exists, so propagate the error.
export type DamagedCopy={id:string; key:string; raw:string};
export function deviceCopy<T>(id:string,parse:(raw:string)=>T):{raw:string|null;value?:T;damaged?:DamagedCopy} {
  const key=draftKey(id);
  const raw=localStorage.getItem(key);
  if (raw===null) return {raw};
  try {return {raw,value:parse(raw)};}
  catch {return {raw,damaged:{id,key,raw}};}
}
export function removeDamagedCopy({id,key,raw}:DamagedCopy) {
  if ((id!=="field-list" && !/^(?:fact|measurement)-[a-f0-9]{32}$/.test(id)) ||
    draftKey(id)!==key || localStorage.getItem(key)!==raw) throw new Error("The workspace or copy changed. Reload before removing it.");
  localStorage.removeItem(key);
}

export function* deviceIds(prefix:"fact-"|"measurement-") {
  const root=draftKey("");
  for (let i=0;i<localStorage.length;i++) {
    const key=localStorage.key(i);
    // A legacy workspace prefix also prefixes scoped keys. The remainder
    // must be a single ID, without any workspace or service separators.
    if (!key?.startsWith(root+prefix) || !/^[0-9a-f]{32}$/.test(key.slice(root.length+prefix.length))) continue;
    yield key.slice(root.length);
  }
}

export function scanCopies<T extends {savedAt:string}>(prefix:"fact-"|"measurement-",get:(id:string)=>{value?:T;damaged?:DamagedCopy}) {
  const drafts:T[]=[],damaged:DamagedCopy[]=[];
  for (const id of deviceIds(prefix)) {
    const copy=get(id);
    if (copy.value) drafts.push(copy.value);
    if (copy.damaged) damaged.push(copy.damaged);
  }
  return {drafts:drafts.sort((a,b)=>b.savedAt.localeCompare(a.savedAt)),damaged};
}
