import "../../../suburbs/suburbs.css";
import { notFound } from "next/navigation";
import { cache } from "react";
import Lenses from "@/components/council/Lenses";
import Missing from "@/components/council/Missing";
import { council } from "@/lib/council/read";
import { EvidenceError } from "@/lib/explorer/evidence-error";

export const dynamic="force-dynamic";
type Context={params:Promise<{state:string;slug:string}>};
const find=cache((state:string,slug:string)=>{
  try {return council(state,slug);}
  catch (error) {if (error instanceof EvidenceError && error.status===404) notFound();}
});

export async function generateMetadata({params}:Context) {
  const {state,slug}=await params,detail=find(state,slug);
  return {title:detail ? detail.council.name+" "+detail.council.state+" · Council view | addr" : "Council view | addr"};
}

export default async function CouncilPage({params}:Context) {
  const {state,slug}=await params,detail=find(state,slug);
  return detail ? <Lenses detail={detail}/> : <Missing/>;
}
