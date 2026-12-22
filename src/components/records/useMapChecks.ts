"use client";

import { useCallback, useEffect, useState } from "react";
import { changeQuery } from "../../lib/explorer/display";
import { loadRecord } from "../../lib/records/client";
import type { PropertyRecord, RecordAddress } from "../../lib/records/types";

type Loaded = {request:string;data?:PropertyRecord;error?:string};

export function useMapChecks(pin?:Pick<RecordAddress,"uuid"|"id"|"lat"|"lon">) {
  const {uuid,id,lat,lon}=pin ?? {};
  const [options,store] = useState({active:false,key:""});
  const [tick,reload] = useState(0);
  const [result,setResult] = useState<Loaded>();
  const refresh = () => reload(n => n+1);
  const restoreChecks = useCallback((params:URLSearchParams,restore:boolean) => {
    store({active:params.get("checks")==="1",key:restore ? params.get("checkField") || "" : ""});
    reload(n=>n+1);
  },[]);
  const set = (active:boolean,key="") => {
    store({active,key});
    changeQuery({checks:active ? "1" : null,checkField:active && key ? key : null},true);
  };
  const request = uuid ? [uuid,id,lat,lon,options.active,tick].join("/") : "";
  useEffect(() => {
    if (!request || !uuid) return;
    const controller = new AbortController();
    const signal=AbortSignal.any([controller.signal,AbortSignal.timeout(30000)]);
    loadRecord(uuid,signal,true,true,options.active ? undefined : "roofs").then(data => {
      if (controller.signal.aborted) return;
      const a=data.address;
      if (a.uuid!==uuid || a.id!==id || a.lat!==lat || a.lon!==lon) {
        setResult({request,error:"The address changed. Reopen the property before using its checks."});
        return;
      }
      setResult({request,data});
    },error => {
      if (!controller.signal.aborted) setResult({request,error:error instanceof Error ? error.message : "Checks unavailable."});
    });
    const focus = () => reload(n=>n+1);
    window.addEventListener("focus",focus);
    return () => {controller.abort();window.removeEventListener("focus",focus);};
  },[request,uuid,id,lat,lon,options.active]);
  const loaded = result?.request === request ? result : undefined;
  const height=loaded?.data?.readings.find(row=>row.key==="roof.height" && row.applied?.effect==="roof");
  const data = options.active ? loaded?.data : undefined;
  const selected = options.key ? data?.readings.find(r => r.key === options.key) : data?.readings[0];
  return {uuid,height,active:options.active,key:options.key,data,selected,error:loaded?.error,pending:!!request && !loaded,set,restoreChecks,refresh};
}
export type MapChecks = ReturnType<typeof useMapChecks>;
