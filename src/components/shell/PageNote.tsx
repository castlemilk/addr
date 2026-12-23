import type { ReactNode } from "react";
import Image from "next/image";
import Link from "next/link";
import styles from "./PageNote.module.css";

/** What a page shows in place of its content: a missing address, a register that isn't installed, a fault.
 * It says what happened, then gives somewhere to go. */
export default function PageNote({art,title,children,links,action,heading="h1"}:{
  art:"letterbox"|"map-and-compass"|"magpie"|"bench";title:string;children:ReactNode;
  links?:[string,string][];action?:ReactNode;heading?:"h1"|"h2";
}) {
  const Heading=heading;
  return <section className={styles.note}>
    <Image src={"/addr/spots/"+art+".webp"} alt="" width={360} height={360} unoptimized/>
    <div><Heading>{title}</Heading><div className={styles.text}>{children}</div>
      {(action || links) && <p className={styles.go}>{action}{links?.map(([name,href])=>
        <Link key={href} href={href} prefetch={false}>{name}</Link>)}</p>}</div>
  </section>;
}
