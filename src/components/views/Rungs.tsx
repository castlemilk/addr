"use client";

import { useEffect,useRef } from "react";
import Link from "next/link";
import styles from "./views.module.css";

export type Rung=[href:string,name:string,detail:string];

/** The same place from further out to closer in. Each step is a page. */
export default function Rungs({steps,at}:{steps:Rung[];at:number}) {
  const box=useRef<HTMLElement>(null);
  useEffect(()=>{
    const nav=box.current,here=nav?.querySelector<HTMLElement>("[aria-current]");
    if (nav && here) nav.scrollLeft=Math.max(0,here.offsetLeft-nav.offsetLeft-24);
  },[at]);
  return <nav ref={box} className={styles.rungs} aria-label="Closer or further out"><ol>{steps.map(([href,name,detail],i)=>
    <li key={href}><Link href={href} prefetch={false} aria-current={i===at ? "page" : undefined}><strong>{name}</strong><small>{detail}</small></Link></li>)}</ol></nav>;
}
