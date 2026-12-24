"use client";

import { useSyncExternalStore } from "react";
import { useEvidence } from "../sites/client";
import type { Home,HomeDetail,HomeList } from "./types";

export const homePath=(id:string)=>"/homes/"+id;
export const photoPath=(file:string)=>"/api/homes/photos/"+file;
export function useHomes() { return useEvidence<HomeList>("/api/homes"); }
export function useHome(id:string) { return useEvidence<HomeDetail>("/api/homes/"+encodeURIComponent(id)); }

// Menus, the footer and the feature list all ask the same thing, so one page asks once.
let count=0,asked=false;
const waiting=new Set<()=>void>();
function watch(changed:()=>void) {
  waiting.add(changed);
  if (!asked) {
    asked=true;
    fetch("/api/homes?count=1").then(r=>r.ok ? r.json() : null).then(body=>{
      if (Number.isInteger(body?.count) && body.count>0) { count=body.count;waiting.forEach(f=>f()); }
    }).catch(()=>{ asked=false; });
  }
  return ()=>{ waiting.delete(changed); };
}
/** How many homes are for sale. Zero until known, so a link never shows and then leads nowhere. */
export const useHomeCount=()=>useSyncExternalStore(watch,()=>count,()=>0);

export const near=(a:Home["at"],b:Home["at"])=>a && b ? Math.hypot((a.lat-b.lat)*110_900,(a.lon-b.lon)*110_900*Math.cos(a.lat*Math.PI/180)) : Infinity;
