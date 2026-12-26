import "../suburbs/suburbs.css";
import type { Metadata } from "next";
import Councils from "@/components/council/Councils";
import Missing from "@/components/council/Missing";
import { councils,reach } from "@/lib/council/read";

export const dynamic="force-dynamic";
export const metadata:Metadata={title:"Councils | addr",description:"Every Australian council, with its suburbs grouped by land, people, homes, hazards and services."};

export default function CouncilsPage() {
  let data;
  try { data={list:councils(),reach:reach()}; } catch { /* The national register is optional. */ }
  return data ? <Councils {...data}/> : <Missing/>;
}
