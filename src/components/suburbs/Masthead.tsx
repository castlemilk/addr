"use client";

import { Fragment,useId,useState,type ReactNode } from "react";
import Image from "next/image";
import Link from "next/link";
import { ChevronRight } from "lucide-react";
import { landscapeSrc,originalLandscape,printNotes } from "@/lib/community/landscapes";
import { framing } from "../community/PlaceThumbnail";
import ui from "./masthead.module.css";

/** A place's print across the whole page, with its name and main actions on sun yellow in the corner. */
export default function Masthead({scene,sal,id,title,text,trail=[],path,className="",short,children}:{
  scene:string;sal?:string;id?:string;title:string;text:ReactNode;trail?:[name:string,href:string][];path?:ReactNode;className?:string;/** A lower picture on a phone, so what follows is in sight. */short?:boolean;children?:ReactNode;
}) {
  const [broken,setBroken]=useState<string>(),[whole,show]=useState(false),print=useId();
  const failed=broken===scene,plate=failed ? originalLandscape : scene,note=printNotes[plate];
  return <><header className={"su-masthead "+ui.masthead+" "+className} aria-labelledby={id} data-long={title.length>14} data-short={short}>
    <span className={ui.view} data-scene={plate} aria-hidden>
      <Image key={plate} alt="" src={landscapeSrc(plate)} fill style={sal && sal!==scene && !failed ? framing(scene,Number(sal)) : undefined}
        unoptimized loading="eager" fetchPriority="high"
        onError={failed ? undefined : ()=>setBroken(scene)}/>
    </span>
    <div className={ui.say}>
      {path && <div className={ui.trail}>{path}</div>}
      {trail.length>0 && <nav aria-label="Where you are" className={ui.trail}>{trail.map(([name,href],i)=><Fragment key={href}>
        {i>0 && <ChevronRight size={14} aria-hidden/>}<Link prefetch={false} href={href}>{name}</Link></Fragment>)}</nav>}
      <h1 id={id}>{title}</h1>
      <p>{text}</p>
      {children}
    </div>
    <p className={ui.credit}><span>AI illustration of the wider area</span>
      <button type="button" aria-expanded={whole} aria-controls={print} onClick={()=>show(!whole)}>{whole ? "Hide " : "See "}<span className={ui.long}>the whole picture</span><span className={ui.short}>it all</span></button></p>
  </header>
  <figure id={print} className={"su-print "+ui.whole} hidden={!whole}>
    {whole && <Image alt={"Regional landscape illustration for "+title} src={landscapeSrc(plate)} unoptimized width={1536} height={512}/>}
    <figcaption>AI illustration inspired by the wider area. {note ?
      <>{note.text} <a href={note.url} target="_blank" rel="noopener noreferrer">{note.publisher}&nbsp;↗</a></> :
      "The buildings, terrain and distances may differ from the actual place."}</figcaption>
  </figure></>;
}
