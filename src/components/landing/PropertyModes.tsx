import { useRef, type CSSProperties } from "react";
import { FileText, Images, Map } from "lucide-react";
import type { PropertyMode } from "../property/AddressSearch";
import ui from "./platform.module.css";

const options = [
  { mode: "map", text: "Map", icon: Map },
  { mode: "report", text: "Property report", icon: FileText },
  { mode: "history", text: "Photo history", icon: Images },
] as const;

// Gamma's ElasticSegment with labelled icons, roving focus and a shorter
// travel time to keep the adjacent search field responsive on mobile.
export default function PropertyModes({mode,choose}:{mode:PropertyMode;choose:(mode:PropertyMode)=>void}) {
  const buttons=useRef<(HTMLButtonElement|null)[]>([]);
  const index=options.findIndex(option=>option.mode===mode);
  return <div className={ui.destinations} role="radiogroup" aria-label="Open search results in"
    style={{"--selected":index} as CSSProperties}>
    <span aria-hidden="true"/>
    {options.map(({mode:value,text,icon:Icon},i)=>
      <button key={value} type="button" role="radio" aria-checked={mode===value}
        tabIndex={mode===value ? 0 : -1} ref={el=>{buttons.current[i]=el;}}
        onClick={()=>choose(value)}
        onKeyDown={event=>{
          if (!["ArrowLeft","ArrowRight","ArrowDown","ArrowUp","Home","End"].includes(event.key)) return;
          event.preventDefault();
          const delta=event.key==="ArrowLeft" || event.key==="ArrowUp" ? -1 : 1;
          const next=event.key==="Home" ? 0 : event.key==="End" ? options.length-1 : (i+delta+options.length)%options.length;
          choose(options[next].mode);
          buttons.current[next]?.focus();
        }}>
        <Icon size={17} aria-hidden/>{text}
      </button>
    )}
  </div>;
}
