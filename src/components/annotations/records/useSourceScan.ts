"use client";

import { useEffect, useRef, useState } from "react";
import { loadRecord } from "../../../lib/records/client";
import { addressCoverage, indexChecks, type AddressCoverage } from "../../../lib/records/coverage";
import type { FieldCheck } from "../../../lib/records/types";

type Result = "Current" | "Source changed" | "Unavailable" | "Earlier revision";
type Progress = {checked:number;total:number;stopped:boolean;results:Record<string,Result>;coverage:AddressCoverage[]};

// One read per address, never one per fact. A failed lookup is different from a
// confirmed source change. Check results stay local and never mutate human status.
export function useSourceScan(checks:FieldCheck[]) {
  const [progress,setProgress] = useState<Progress>();
  const running = useRef<AbortController | undefined>(undefined);
  useEffect(()=>()=>running.current?.abort(),[]);
  async function scan() {
    if (running.current) { running.current.abort();return; }
    const byAddress = new Map<string,FieldCheck[]>();
    for (const check of checks) {
      const uuid = check.source.uuid;
      const prior = byAddress.get(uuid);
      if (prior) prior.push(check); else byAddress.set(uuid,[check]);
    }
    const controller = new AbortController();
    running.current = controller;
    const {signal} = controller;
    const results: Record<string,Result> = {};
    const coverage:AddressCoverage[] = [];
    const total = byAddress.size;
    let checked = 0;
    setProgress({total,checked,stopped:false,results:{},coverage:[]});
    for (const [uuid,items] of byAddress) {
      try {
        const record = await loadRecord(uuid,signal,false,false);
        const {current} = indexChecks(record,items);
        const active = new Set([...current.values()].map(c=>c.source.key));
        coverage.push(addressCoverage(record,current));
        for (const item of items) {
          results[item.id] = current.has(item.id) ? "Current" : active.has(item.source.key) ? "Earlier revision" : "Source changed";
        }
      } catch {
        if (signal.aborted) break;
        for (const item of items) results[item.id] = "Unavailable";
      }
      checked++;
      setProgress({total,checked,stopped:false,results:{...results},coverage:[...coverage]});
    }
    running.current = undefined;
    if (signal.aborted) setProgress({total,checked,stopped:true,results:{...results},coverage});
  }
  const labels = Object.values(progress?.results ?? {});
  return {scan,progress,running:!!progress && !progress.stopped && progress.checked < progress.total,
    changed:labels.filter(s=>s==="Source changed").length, failed:labels.filter(s=>s==="Unavailable").length};
}
