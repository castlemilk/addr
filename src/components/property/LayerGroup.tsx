import type { ReactNode } from "react";
import { ChevronDown, type LucideIcon } from "lucide-react";

/** One subject in the map's layer list. It starts open, and folding it leaves its layers on the map. */
export default function LayerGroup({name,icon:Icon,on,children}:{name:string;icon:LucideIcon;on:number;children:ReactNode}) {
  return <details className="layer-group" open>
    <summary><Icon size={18} aria-hidden/>{name}<span>{on ? on+" on" : "None on"}</span><ChevronDown size={16} aria-hidden/></summary>
    <div>{children}</div>
  </details>;
}
