import type { ReactNode } from "react";
import type { LucideIcon } from "lucide-react";
import ui from "./answers.module.css";

/** What one part of a page comes to, in a line. `from` says where it was read, and an estimate is marked as one. */
export type Answer={id:string;icon:LucideIcon;name:string;text?:string|false|null;pending?:boolean;from:string;estimate?:boolean};

/** One line per part of the page, each leading to its part. A part with nothing to say still has its place. */
export default function Answers({title,note,rows}:{title:string;note:ReactNode;rows:Answer[]}) {
  return <div className={"su-screen "+ui.short}>
    <h2>{title}</h2>
    <p>{note}</p>
    <ul className={ui.answers} aria-label="The short answers">{rows.map(({id,icon:Icon,name,text,pending,from,estimate})=>
      <li key={id+name} data-missing={!text}><a href={"#"+id}><Icon size={22} aria-hidden/><strong>{name}</strong>
        <span>{text || (pending ? "Checking…" : "Not available")}</span>{text && <small data-estimate={estimate}>{from}</small>}</a></li>)}</ul></div>;
}
