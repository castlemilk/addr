"use client";

import { useCallback, useEffect, useMemo, useState, useSyncExternalStore } from "react";
import { australian } from "@/lib/updates/model";
import { cycle, defaultSettings, groups, type Settings, type Week } from "@/lib/brief/week";
import { isPlace, useShortlist } from "../suburbs/Saved";

const key="addr:private:weekly:1", event="addr-weekly";
type Schedule=Settings & {readOn:string};

function subscribe(listener:()=>void) {
  window.addEventListener("storage",listener);
  window.addEventListener(event,listener);
  return ()=>{window.removeEventListener("storage",listener);window.removeEventListener(event,listener);};
}
function stored() {
  try {return localStorage.getItem(key);} catch {return null;}
}
function watchDay(listener:()=>void) {
  const check=()=>{if (!document.hidden) listener();};
  document.addEventListener("visibilitychange",check);
  const timer=window.setInterval(check,60_000);
  return ()=>{document.removeEventListener("visibilitychange",check);window.clearInterval(timer);};
}
function parse(raw:string|null):Schedule|null {
  if (!raw) return null;
  try {
    const s=JSON.parse(raw);
    return Number.isInteger(s.weekday) && s.weekday>=0 && s.weekday<7 && typeof s.council==="boolean" &&
      Array.isArray(s.groups) && s.groups.length && new Set(s.groups).size===s.groups.length &&
      s.groups.every((g:unknown)=>typeof g==="string" && Object.hasOwn(groups,g)) &&
      /^\d{4}-\d\d-\d\d$/.test(s.readOn) && Number.isFinite(Date.parse(s.readOn)) ? s : null;
  } catch {return null;}
}

const inactive=()=>()=>{};
export function useSchedule(digest=false) {
  const raw=useSyncExternalStore(subscribe,stored,()=>null);
  const schedule=useMemo(()=>parse(raw),[raw]);
  const [error,setError]=useState("");
  // Static HTML has no meaningful "today". Read it on the device and
  // roll over even if the digest stays open past Sydney midnight.
  const today=useSyncExternalStore(schedule || digest ? watchDay : inactive,()=>australian.format(Date.now()),()=>"");

  function save(settings:Settings|null,read=false) {
    try {
      if (settings) localStorage.setItem(key,JSON.stringify({...settings,readOn:read || !schedule ? today : schedule.readOn}));
      else localStorage.removeItem(key);
      window.dispatchEvent(new Event(event));
      setError("");
      return true;
    } catch {
      setError("This browser couldn’t change weekly alerts. Check local storage.");
      return false;
    }
  }
  return {schedule,today,settings:schedule??defaultSettings,save,error,
    due:!!schedule && !!today && cycle(today,schedule.weekday)>schedule.readOn};
}

type Result={key:string;weeks:Week[];failed:number;gone:string[]};

// No endpoint receives a list or a review history. Read each public place
// separately, with a small bound on concurrent requests for long shortlists.
export function useWeek(enabled:boolean,today:string) {
  const {items,ready,toggle:drop,error}=useShortlist();
  const places=useMemo(()=>items.filter(isPlace),[items]);
  const [attempt,retry]=useState(0);
  const [result,setResult]=useState<Result>();
  const reload=useCallback(()=>retry(n=>n+1),[]);
  const query=enabled && ready && today && places.length ? JSON.stringify([today,attempt,places.map(p=>p.id)]) : "";
  useEffect(()=>{
    if (!query) return;
    const controller=new AbortController();
    const ids:string[]=JSON.parse(query)[2];
    const weeks:Week[]=[],gone:string[]=[];
    let next=0,failed=0;
    async function read() {
      while (next<ids.length && !controller.signal.aborted) {
        const index=next++;
        const params=new URLSearchParams({place:ids[index],view:"week"});
        try {
          const response=await fetch("/api/brief?"+params,{signal:AbortSignal.any([controller.signal,AbortSignal.timeout(15000)]),
            cache:"no-store",credentials:"omit",referrerPolicy:"no-referrer"});
          // A saved home can leave the register. Trying again won’t bring it back, so it isn’t a failed check.
          if (response.status===404) {gone.push(ids[index]);continue;}
          if (!response.ok) throw Error();
          const week:Week=await response.json();
          if (week.today!==today || (!week.notices && !week.threads)) throw Error();
          if (!week.notices || !week.threads) failed++;
          weeks[index]=week;
        } catch {failed++;}
      }
    }
    Promise.all(Array.from({length:Math.min(ids.length,3)},read)).then(()=>{
      if (!controller.signal.aborted) setResult({key:query,weeks:weeks.filter(Boolean),failed,gone});
    });
    return ()=>controller.abort();
  },[query,today]);
  const data=result?.key===query ? result : undefined;
  return {places,weeks:data?.weeks??[],pending:!ready || (!!query && !data),failed:data?.failed??0,gone:places.filter(p=>data?.gone.includes(p.id)),drop,error,reload};
}
