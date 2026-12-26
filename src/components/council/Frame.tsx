"use client";

import type { ReactNode } from "react";
import Link from "next/link";
import { ArrowLeft } from "lucide-react";
import { SiteFooter } from "@/components/public/shell";
import { daylightFonts } from "@/lib/daylight-fonts";
import { COUNCILS,SIDE } from "@/lib/council/links";
import { AddrMark } from "../shell/AddrMark";
import head from "../shell/SiteHeader.module.css";
import ui from "./frame.module.css";

export type Tab=[name:string,href:string];

/** The side of addr for people who look after an area. It has its own menu, with one way back to the public side. */
export default function Frame({tabs=[],active="Councils",children}:{tabs?:Tab[];active?:string;children:ReactNode}) {
  return <><div className={"su "+daylightFonts}>
    <header className={"su-head "+head.head}>
      <Link className={head.brand} href="/" aria-label="addr home"><AddrMark size={30}/>addr</Link>
      <Link className={ui.side} href={COUNCILS} prefetch={false}>{SIDE}</Link>
      <nav className={head.nav} aria-label="Main">{([["Councils",COUNCILS],...tabs] as Tab[]).map(([name,href])=>
        <Link key={name} href={href} prefetch={false} aria-current={active===name ? "page" : undefined}>{name}</Link>)}</nav>
      <Link className={head.saved+" "+ui.back} href="/suburbs" prefetch={false}><ArrowLeft size={18} aria-hidden/><span>Public site</span></Link>
    </header>
    {children}
  </div><SiteFooter/></>;
}
