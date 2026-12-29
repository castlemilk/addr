"use client";

import type { ReactNode } from "react";
import Link from "next/link";
import { BookOpen,Bookmark,CalendarDays,House,Landmark,Map,MapPinned,MessagesSquare,Newspaper,type LucideIcon } from "lucide-react";
import { briefUrl } from "@/lib/brief/model";
import { weeklyUrl } from "@/lib/brief/week";
import { placeUrl } from "@/lib/community/model";
import { COUNCILS } from "@/lib/council/links";
import { publicSite } from "@/lib/public/mode";
import { menu } from "../public/links";
import { Lookup,useHomeCount } from "@/components/public/shell";
import { AddrMark } from "./AddrMark";
import styles from "./SiteHeader.module.css";

export type Page="Map"|"Property"|"Suburbs"|"Find sites"|"Homes"|"Councils"|"Community"|"News"|"Local brief"|"Weekly digest"|"Saved"|"";
type Item=[name:string,href:string];

const icons:Record<string,LucideIcon>={Map,Homes:House,Suburbs:MapPinned,Councils:Landmark,Community:MessagesSquare,News:Newspaper,"Local brief":BookOpen,"Weekly digest":CalendarDays};
/** Pages that belong to an entry of the menu. The entry stays marked, and they stand in a row under it. */
const under:Partial<Record<Page,string>>={"Find sites":"Map","Local brief":"Community","Weekly digest":"Community"};
const rows=(place?:string):Record<string,[page:Page,text:string,href:string][]>=>({
  Map:[["Map","Property map","/map"],["Find sites","Find a block that fits","/explore?view=sites"]],
  Community:[["Community","Discussions",place ? placeUrl(place) : "/community"],["Local brief","Local brief",place ? briefUrl(place) : "/brief"],["Weekly digest","Weekly digest",weeklyUrl]],
});

/** The top of every public page: the search, one menu, and the way to what someone saved. On a phone the menu is a bar along the
 * bottom, so every entry is in sight. A page that is itself a search leaves this one out, so nobody has to choose between two, and one whose search acts on its own map puts it here.
 * Homes joins the menu once there is one to show. */
export default function SiteHeader({active="",tools,place,search=true,side}:{
  active?:Page;tools?:ReactNode;place?:string;search?:ReactNode;side?:ReactNode;
}) {
  const homes=useHomeCount();
  const links:Item[]=publicSite ? menu.map(([name,href])=>[name,name==="Local brief" && place ? briefUrl(place) : href]) : [["Map","/map"],
    ...(homes || active==="Homes" ? [["Homes","/homes"] as Item] : []),["Suburbs","/suburbs"],["Councils",COUNCILS],["Community","/community"]];
  const here=publicSite ? active : under[active] ?? active,row=publicSite ? undefined : rows(place)[here];
  return <header className={"su-head "+styles.head}>
    <Link className={styles.brand} href="/" aria-label="addr home"><AddrMark size={30}/>addr</Link>
    {side}
    {search && <div className={styles.search}>{search===true ? <Lookup header propertyMode="report"/> : search}</div>}
    <nav className={styles.nav} aria-label="Main">{links.map(([name,href])=>{
      const Icon=icons[name];
      return <Link key={name} href={href} prefetch={false} aria-current={here===name ? (row ? "true" : "page") : undefined}><Icon size={22} aria-hidden/>{name}</Link>;
    })}</nav>
    {tools && <div className={styles.tools}>{tools}</div>}
    {!publicSite && <Link className={styles.saved} href="/reports" prefetch={false} aria-label="Saved places and searches"
      aria-current={active==="Saved" ? "page" : undefined}><Bookmark size={18} aria-hidden/><span>Saved</span></Link>}
    {row && <nav className={styles.row} aria-label={"In "+here}>{row.map(([page,text,href])=>
      <Link key={page} href={href} prefetch={false} aria-current={active===page ? "page" : undefined}>{text}</Link>)}</nav>}
  </header>;
}
