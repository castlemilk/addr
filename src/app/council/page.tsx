import "../suburbs/suburbs.css";
import type { Metadata } from "next";
import Missing from "@/components/council/Missing";
import Start from "@/components/council/Start";
import { EXAMPLE } from "@/lib/council/links";
import { councils,glance } from "@/lib/council/read";

export const dynamic="force-dynamic";
export const metadata:Metadata={title:"Analyse my council | addr",description:"Any Australian council, with its suburbs grouped by land, people, homes, hazards and services."};

export default function AnalysePage() {
  let data;
  try { data={list:councils(),example:glance(EXAMPLE)}; } catch { /* The national register is optional. */ }
  return data ? <Start active="analyse" {...data}/> : <Missing/>;
}
