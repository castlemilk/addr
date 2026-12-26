"use client";

import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { Columns3,Layers } from "lucide-react";
import { analysePath,comparePath } from "@/lib/council/paths";
import ui from "./tabs.module.css";

export type Half="analyse"|"compare";
/** The two things people come here to do, on every council page. Moving across keeps the council, those beside it and the lens. */
export default function Tabs({active,keys,by}:{active:Half;keys:string[];by?:string}) {
  const params=useSearchParams();
  return <nav className={ui.tabs} aria-label="Analyse or compare">
    <Link href={analysePath(keys,by,params)} prefetch={false} aria-current={active==="analyse" ? "page" : undefined}><Layers size={21} aria-hidden/>Analyse my council</Link>
    <Link href={comparePath(keys,by,params)} prefetch={false} aria-current={active==="compare" ? "page" : undefined}><Columns3 size={21} aria-hidden/>Compare my council</Link>
  </nav>;
}
