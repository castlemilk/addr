import "../../suburbs/suburbs.css";
import type { Metadata } from "next";
import Comparison from "@/components/council/Comparison";
import Missing from "@/components/council/Missing";
import { readCouncils } from "@/lib/council/links";
import { councils,glance } from "@/lib/council/read";

export const dynamic="force-dynamic";
export const metadata:Metadata={title:"Compare councils | addr",description:"The same lens over up to four Australian councils."};

export default async function ComparePage({searchParams}:{searchParams:Promise<Record<string,string|string[]|undefined>>}) {
  const {with:chosen}=await searchParams;
  let data;
  try {
    data={councils:glance(readCouncils(typeof chosen==="string" ? chosen : "")),choices:councils().map(c=>({key:c.state.toLowerCase()+"/"+c.slug,name:c.name,state:c.state}))};
  } catch { /* The national register is optional. */ }
  return data ? <Comparison {...data}/> : <Missing/>;
}
