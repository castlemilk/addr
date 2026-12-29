"use client";

import type { ReactNode } from "react";
import Link from "next/link";
import { SiteFooter } from "@/components/public/shell";
import { daylightFonts } from "@/lib/daylight-fonts";
import { COUNCILS,SIDE } from "@/lib/council/links";
import SiteHeader from "../shell/SiteHeader";
import ui from "./frame.module.css";

/** The side of addr for people who look after an area. It has the menu of every page, with its own name beside the mark. */
export default function Frame({children,search}:{children:ReactNode;search?:boolean}) {
  return <><div className={"su "+daylightFonts}>
    <SiteHeader active="Councils" search={search} side={<Link className={ui.side} href={COUNCILS} prefetch={false}>{SIDE}</Link>}/>
    {children}
  </div><SiteFooter/></>;
}
