import "../../../suburbs/suburbs.css";
import { redirect } from "next/navigation";
import Missing from "@/components/council/Missing";
import Overview from "@/components/council/Overview";
import { lensOf } from "@/lib/council/lenses";
import { COUNCILS } from "@/lib/council/links";
import { opening } from "@/lib/council/model";
import { find } from "./find";

export const dynamic="force-dynamic";
type Context={params:Promise<{state:string;slug:string}>;searchParams:Promise<Record<string,string|string[]|undefined>>};

export async function generateMetadata({params}:Pick<Context,"params">) {
  const {state,slug}=await params,detail=find(state,slug);
  return {title:detail ? detail.council.name+" "+detail.council.state+" · Council overview | addr" : "Council overview | addr"};
}

export default async function CouncilPage({params,searchParams}:Context) {
  const {state,slug}=await params,query=await searchParams,detail=find(state,slug);
  if (!detail) return <Missing/>;
  // A link that already names a lens, a filter or a suburb belongs on a lens page.
  if (["by","where","own","pick"].some(name=>query[name])) {
    const by=typeof query.by==="string" ? query.by : opening(detail.places).id,rest=new URLSearchParams(Object.entries(query).flatMap(([name,value])=>typeof value==="string" ? [[name,value]] : []));
    redirect(COUNCILS+"/"+state+"/"+slug+"/"+lensOf(by).id+"?"+rest);
  }
  return <Overview detail={detail}/>;
}
