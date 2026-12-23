import { Fragment,type ReactNode } from "react";
import Link from "next/link";
import { ChevronRight } from "lucide-react";
import { printNotes } from "@/lib/community/landscapes";
import Landscape from "../community/Landscape";
import ui from "./masthead.module.css";

/** A place's print, with its name and main actions on the sky beside it. */
export default function Masthead({scene,sal,label,id,title,text,trail=[],path,className="",children}:{
  scene:string;sal?:string;label?:string;id?:string;title:string;text:ReactNode;trail?:[name:string,href:string][];path?:ReactNode;className?:string;children?:ReactNode;
}) {
  const note=printNotes[scene];
  return <header className={ui.masthead+" "+className} aria-labelledby={id} data-long={title.length>14}>
    <Landscape key={scene} scene={scene} sal={sal} label={label}/>
    {path && <div className={ui.trail}>{path}</div>}
    {trail.length>0 && <nav aria-label="Where you are" className={ui.trail}>{trail.map(([name,href],i)=><Fragment key={href}>
      {i>0 && <ChevronRight size={14} aria-hidden/>}<Link prefetch={false} href={href}>{name}</Link></Fragment>)}</nav>}
    <h1 id={id}>{title}</h1>
    <p>{text}</p>
    {children}
    <small className={ui.credit}>AI illustration inspired by the wider area. {note ?
      <>{note.text} <a href={note.url} target="_blank" rel="noopener noreferrer">{note.publisher}&nbsp;↗</a></> :
      "The buildings, terrain and distances may differ from the actual place."}</small>
  </header>;
}
