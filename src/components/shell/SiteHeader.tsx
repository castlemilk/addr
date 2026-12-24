"use client";

import { useEffect, useRef, type ReactNode } from "react";
import Link from "next/link";
import { Bookmark } from "lucide-react";
import { publicSite } from "@/lib/public/mode";
import { menu } from "../public/links";
import { useHomeCount } from "@/components/public/shell";
import { AddrMark } from "./AddrMark";
import styles from "./SiteHeader.module.css";

export type Page="Map"|"Property"|"Suburbs"|"Find sites"|"Homes"|"Community"|"News"|"Local brief"|"Weekly digest"|"Saved"|"";

/** One menu for every public page, the front page included. Homes joins it once there is one to show. */
export default function SiteHeader({active="",tools,property="/?open=report#search",brief="/brief"}:{
  active?:Page;tools?:ReactNode;property?:string;brief?:string;
}) {
  const homes=useHomeCount(),nav=useRef<HTMLElement>(null);
  const links:[string,string][]=publicSite ? menu.map(([name,href])=>[name,name==="Local brief" ? brief : href]) : [["Map","/map"],["Property",property],["Suburbs","/suburbs"],["Find sites","/explore?view=sites"],
    ...(homes || active==="Homes" ? [["Homes","/homes"] as [Page,string]] : []),["Community","/community"],["Local brief",brief]];
  useEffect(()=>{
    // On a phone the menu slides sideways. Start it with the current page in sight, without moving the page.
    const bar=nav.current,here=bar?.querySelector<HTMLElement>("[aria-current]");
    if (bar && here) bar.scrollLeft=here.offsetLeft-bar.offsetLeft-(bar.clientWidth-here.offsetWidth)/2;
  },[active,homes]);
  return <header className={"su-head "+styles.head}>
    <Link className={styles.brand} href="/" aria-label="addr home"><AddrMark size={30}/>addr</Link>
    <nav ref={nav} className={styles.nav} aria-label="Main">{links.map(([name,href])=>
      <Link key={name} href={href} prefetch={false} aria-current={active===name ? "page" : undefined}>{name}</Link>)}</nav>
    {tools && <div className={styles.tools}>{tools}</div>}
    {!publicSite && <Link className={styles.saved} href="/reports" prefetch={false} aria-label="Saved places and searches"
      aria-current={active==="Saved" ? "page" : undefined}><Bookmark size={18} aria-hidden/><span>Saved</span></Link>}
  </header>;
}
