"use client";

import { useMemo } from "react";
import { useQuery } from "../suburbs/Common";
import { hook } from "@/lib/council/hooks";
import { measures,type Lens } from "@/lib/council/lenses";
import { readCouncils } from "@/lib/council/links";
import { MOSTLY,readFilters,writeFilter,type Filter,type Place } from "@/lib/council/model";

/** One lens over a council. What someone chose in it stays in the page's address, so that it can be shared and saved. */
export function useLens(all:Place[],lens:Lens) {
  const {params,change}=useQuery();
  const first=useMemo(()=>hook(lens,all).by,[lens,all]),by=lens.measures.find(m=>m.id===params.get("by")) ?? measures.get(first)!;
  const where=params.get("where") ?? "",own=params.get("own")==="1",pick=params.get("pick") ?? undefined;
  const filters=useMemo(()=>readFilters(where.split(",")),[where]);
  const places=useMemo(()=>own ? all.filter(p=>p.share>=MOSTLY) : all,[all,own]);
  return {by,lens,filters,own,pick,places,
    /** Councils chosen on the other tab, carried along so that going back finds them. */
    others:readCouncils(params.get("with")),
    setBy:(id:string)=>change({by:id===first ? null : id}),
    setFilters:(next:Filter[])=>change({where:next.map(writeFilter).join(",")}),
    setOwn:(on:boolean)=>change({own:on ? "1" : null}),setPick:(sal?:string)=>change({pick:sal})};
}
export type View=ReturnType<typeof useLens>;
