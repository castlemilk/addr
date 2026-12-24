import type { ReactNode } from "react";
import Image from "next/image";
import Link from "next/link";
import { publicSite } from "@/lib/public/mode";
import { isPublic } from "@/lib/public/routes";
import styles from "./PageNote.module.css";

/** What a page shows in place of its content: a missing address, a register that isn't installed, a fault.
 * It says what happened, then gives somewhere to go. */
export default function PageNote({art,title,children,links,action,heading="h1"}:{
  art:"letterbox"|"map-and-compass"|"magpie"|"bench";title:string;children:ReactNode;
  links?:[string,string][];action?:ReactNode;heading?:"h1"|"h2";
}) {
  const Heading=heading;
  const shown=publicSite ? links?.filter(([,href])=>isPublic("GET",href.split(/[?#]/)[0])) : links;
  return <section className={styles.note}>
    <Image src={"/addr/spots/"+art+".webp"} alt="" width={360} height={360} unoptimized/>
    <div><Heading>{title}</Heading><div className={styles.text}>{children}</div>
      {(action || shown) && <p className={styles.go}>{action}{shown?.map(([name,href])=>
        <Link key={href} href={href} prefetch={false}>{name}</Link>)}</p>}</div>
  </section>;
}
