import "../../suburbs/suburbs.css";
import type { Metadata } from "next";
import Comparison from "@/components/council/Comparison";
import Missing from "@/components/council/Missing";
import Start from "@/components/council/Start";
import { EXAMPLE,keyOf,readCouncils } from "@/lib/council/links";
import { councils,glance,nextDoor } from "@/lib/council/read";

export const dynamic="force-dynamic";
export const metadata:Metadata={title:"Compare my council | addr",description:"The same lens over up to four Australian councils."};

export default async function ComparePage({searchParams}:{searchParams:Promise<Record<string,string|string[]|undefined>>}) {
  const {with:chosen}=await searchParams;
  let list,picked,near,example;
  try {
    list=councils();picked=glance(readCouncils(typeof chosen==="string" ? chosen : ""));
    if (picked.length) near=nextDoor(keyOf(picked[0])); else example=glance(EXAMPLE);
  } catch { return <Missing/>; /* The national register is optional. */ }
  return near ? <Comparison councils={picked} near={near} choices={list.map(c=>({key:keyOf(c),name:c.name,state:c.state}))}/> : <Start active="compare" list={list} example={example ?? []}/>;
}
