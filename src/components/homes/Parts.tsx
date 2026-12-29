"use client";

import { useEffect,type ReactNode } from "react";
import Image from "next/image";
import Link from "next/link";
import { Bath,BedDouble,Car } from "lucide-react";
import { homePath,photoPath,useHomes } from "@/lib/homes/client";
import { sunHours,type Home,type Opening,type Photo,type Source } from "@/lib/homes/types";
import { clock } from "@/lib/sun";
import { date } from "@/lib/suburbs/format";
import styles from "./homes.module.css";

const dayNames=new Intl.DateTimeFormat("en-AU",{weekday:"short",day:"numeric",month:"short",timeZone:"UTC"});
export const hourOf=(time:string)=>Number(time.slice(0,2))+Number(time.slice(3))/60;
export const openText=(o:Opening)=>dayNames.format(new Date(o.date+"T00:00:00Z")).replace(",","")+", "+clock(hourOf(o.from))+" to "+clock(hourOf(o.to));

export function Shot({photo,sizes}:{photo?:Photo;sizes:string}) {
  return photo ? <Image src={photoPath(photo.file)} alt={photo.alt} fill sizes={sizes} unoptimized/> : <span className={styles.blank}>No photo supplied</span>;
}

export function Rooms({home}:{home:Home}) {
  const rooms=[[BedDouble,home.beds,"bedroom"],[Bath,home.baths,"bathroom"],[Car,home.cars,"car space"]] as const;
  return <ul className={styles.rooms}>{rooms.map(([Icon,n,name])=>n!=null && <li key={name}><Icon size={19} aria-hidden/>{n}<span className="sr-only"> {name+(n===1 ? "" : "s")}</span></li>)}</ul>;
}

/** Sun by the hour. Press or slide to move the hour for the whole page. */
export function HourBars({label,values,hour,choose,tall}:{label:string;values:number[];hour:number;choose:(hour:number)=>void;tall?:boolean}) {
  return <div className={styles.hours} data-tall={tall} role="group" aria-label={label}>{values.map((value,i)=>{
    const h=sunHours[i];
    return <button key={h} type="button" aria-pressed={h===hour} aria-label={clock(h)+", "+value+"% in sun"} onClick={()=>choose(h)}
      onPointerEnter={event=>{ if (event.buttons===1) choose(h); }}><span>{tall && <b aria-hidden>{value}</b>}<i style={{height:Math.max(2,value*.82)+"%"}}/></span>
      <small aria-hidden>{h%12||12}{h===sunHours[0] ? " am" : h===12 ? " pm" : ""}</small></button>;
  })}</div>;
}

export function Card({home}:{home:Home}) {
  return <article className={styles.card}><Link href={homePath(home.id)} prefetch={false}>
    <figure><Shot photo={home.photos[0]} sizes="(max-width:760px) 92vw, 420px"/></figure>
    <div><strong>{home.price}</strong><Rooms home={home}/></div>
    <h3>{home.street}, {home.suburb}</h3>
    <p>{home.kind}. {home.status==="under-offer" ? "Under offer." : home.opens[0] ? "Open "+openText(home.opens[0])+"." : ""}</p></Link></article>;
}

export function Credit({source}:{source:Source}) {
  return <p className="su-meta">Listings from {source.link ? <a href={source.link} target="_blank" rel="noopener noreferrer">{source.name}</a> : source.name}, as of {date(source.asOf)}. {source.licence}.
    Prices, rooms, photos and wording are the seller’s. Sun, slope and land are addr’s own readings.</p>;
}

/** Homes for sale beside something else. Shows nothing at all when there are none, so no page has an empty shelf. */
export function ForSale({title,id,choose,limit=6,found,children}:{title:string;id?:string;choose:(homes:Home[])=>Home[];limit?:number;found?:(homes:number)=>void;children?:ReactNode}) {
  const {data}=useHomes(),homes=data?.homes ? choose(data.homes) : [],count=data?.source ? homes.length : 0;
  // A page with a menu lists this part only once it has something in it.
  useEffect(()=>found?.(count),[found,count]);
  if (!homes.length || !data?.source) return null;
  return <section className="su-section su-screen" id={id} aria-label={title}><div className="su-section-title"><h2>{title}</h2><Link className="su-text" href="/homes" prefetch={false}>All homes for sale</Link></div>
    {children}<div className={styles.cards}>{homes.slice(0,limit).map(home=><Card key={home.id} home={home}/>)}</div><Credit source={data.source}/></section>;
}
