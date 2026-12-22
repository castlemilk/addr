import { ChevronDown } from "lucide-react";
import { format } from "@/lib/explorer/display";
import { lineLabel, recordKey, utilityColour } from "@/lib/design/layers";
import type { Section } from "@/lib/design/section";
import type { RecordLine } from "@/lib/design/types";
import styles from "./design.module.css";

type Props = {section:Section;offset:number;open:boolean;toggle:()=>void;
  change:(percent:number)=>void;pick:(r:RecordLine)=>void};

export default function GroundSection({section,offset,open,toggle,change,pick}:Props) {
  const x = (distance:number)=>section ? Math.min(100,distance/section.length*100) : 0;
  const y = (height:number)=>section ? 78-(height-section.min)*64/Math.max(.1,section.max-section.min) : 0;
  return <section className={styles.section}>
    <button aria-expanded={open} onClick={toggle}>Ground profile and crossings<ChevronDown size={16}/></button>
    {open && <div>
      <label>Move section A–B
        <input aria-label="Section position" type="range" min="2" max="98" value={offset} onChange={e=>change(Number(e.target.value))}/>
      </label>
      {section ? <>
        <div className={styles.lineChart} role="img"
          aria-label={format(section.length,"m")+" section. Ground from "+format(section.min,"m",2)+" to "+format(section.max,"m",2)+" AHD."}>
          <span>{section.max.toFixed(2)}</span><span>{section.min.toFixed(2)}</span>
          <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden>
            {[14,46,78].map(v=><path key={v} d={`M0 ${v} H100`} stroke="#cadbd4" strokeDasharray="3 3" vectorEffect="non-scaling-stroke"/>)}
            {section.pieces.map((points,i)=>{
              const d = "M"+points.map(([u,z])=>x(u)+","+y(z)).join("L");
              return <g key={i}>
                <path d={d+` V94 H${x(points[0][0])} Z`} fill="#d7e9df"/>
                <path d={d} fill="none" stroke="#176454" strokeWidth="2" vectorEffect="non-scaling-stroke"/>
              </g>;
            })}
            {section.hits.map(({record,position},i)=><line key={i} x1={x(position)} x2={x(position)} y1="4" y2="94"
              stroke={utilityColour(record)} strokeDasharray="5 2" strokeWidth="2" vectorEffect="non-scaling-stroke"/>)}
          </svg>
          <div><span>A · 0 m</span><span>Ground · m AHD</span><span>B · {format(section.length,"m",1)}</span></div>
        </div>
        <p>{section.hits.length ? "Distance from A along the ground plan. Depths are unknown." : "No visible mapped lines cross this section."}</p>
        <div className={styles.crossings}>
          {section.hits.map(({record,position})=><button key={recordKey(record)+position} onClick={()=>pick(record)}>
            <i style={{background:utilityColour(record)}}/>{lineLabel(record)} · {format(position,"m",2)}
          </button>)}
        </div>
      </> : <p>No complete section here. Move the line to another part of the lot.</p>}
    </div>}
  </section>;
}
