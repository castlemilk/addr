import "../../../../suburbs/suburbs.css";
import { notFound } from "next/navigation";
import Lenses from "@/components/council/Lenses";
import Missing from "@/components/council/Missing";
import { lenses } from "@/lib/council/lenses";
import { find } from "../find";

export const dynamic="force-dynamic";
type Context={params:Promise<{state:string;slug:string;lens:string}>};

export async function generateMetadata({params}:Context) {
  const {state,slug,lens}=await params,name=lenses.find(l=>l.id===lens)?.name,detail=name ? find(state,slug) : undefined;
  return {title:detail ? name+" in "+detail.council.name+" "+detail.council.state+" | addr" : "Council lens | addr"};
}

export default async function LensPage({params}:Context) {
  const {state,slug,lens}=await params;
  if (!lenses.some(l=>l.id===lens)) notFound();
  const detail=find(state,slug);
  return detail ? <Lenses detail={detail} lens={lens}/> : <Missing/>;
}
