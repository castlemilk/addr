import type { Metadata } from "next";
import { notFound } from "next/navigation";
import News from "@/components/news/News";
import { current } from "@/lib/community/model";
import { resolvePlace } from "@/lib/community/places";
import { EvidenceError } from "@/lib/explorer/evidence-error";
import "../suburbs/suburbs.css";

export const dynamic="force-dynamic";
export const metadata:Metadata={title:"News | addr",description:"Notices, rules and housing figures from Australian governments and councils, by suburb."};

function find(key:string) {
  try { return resolvePlace(key); }
  catch (error) {
    if (!(error instanceof EvidenceError)) throw error;
    if (error.status===404) notFound();
  }
}

export default async function NewsPage({searchParams}:{searchParams:Promise<Record<string,string|string[]|undefined>>}) {
  const {place}=await searchParams;
  const location=find(typeof place==="string" && place ? place : "AU") ?? find("AU")!;
  return <News place={current(location.trail)} scene={location.landscape} trail={location.trail}/>;
}
