"use client";

import { useMemo } from "react";
import { useQuery } from "../suburbs/Common";
import { lensOf,measures,ZONE } from "@/lib/council/lenses";
import { MOSTLY,opening,readFilters,writeFilter,type Filter,type Place } from "@/lib/council/model";

/** What each lens is first crossed with. */
const partner:Record<string,string>={land:"bushfire",people:ZONE,homes:ZONE,work:"rented",business:ZONE,overlays:ZONE,services:"age",prices:ZONE};

/** The view a council has chosen, kept in the page's address so that it can be shared and saved. */
export function useLens(all:Place[]) {
  const {params,change}=useQuery();
  const first=useMemo(()=>opening(all),[all]),by=measures.get(params.get("by") ?? "") ?? first,lens=lensOf(by.id);
  const asked=measures.get(params.get("and") ?? ""),and=asked && asked!==by ? asked : opening(all,[partner[lens.id],"bushfire","rented","age"],by.id);
  const where=params.get("where") ?? "",own=params.get("own")==="1",pick=params.get("pick") ?? undefined;
  const filters=useMemo(()=>readFilters(where.split(",")),[where]);
  const places=useMemo(()=>own ? all.filter(p=>p.share>=MOSTLY) : all,[all,own]);
  return {by,lens,and,filters,own,pick,places,
    setBy:(id:string)=>change({by:id===first.id ? null : id,and:null}),setAnd:(id:string)=>change({and:id}),
    setFilters:(next:Filter[])=>change({where:next.map(writeFilter).join(",")}),
    setOwn:(on:boolean)=>change({own:on ? "1" : null}),setPick:(sal?:string)=>change({pick:sal})};
}
export type View=ReturnType<typeof useLens>;
