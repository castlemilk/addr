import { Check, MapPin, Navigation2 } from "lucide-react";
import map from "@/gen/gauge-map.json";
import { distance, mm, status } from "@/lib/design/gauge-display";
import { selectedGauge, type Rainfall } from "@/lib/design/rainfall";
import styles from "./storm.module.css";

const {bounds:[west,south,east,north],paths,width,height,spanM}=map;
function project(p:{lon:number;lat:number}) {
  const x=(p.lon-west)/(east-west);
  const y=(north-p.lat)/(north-south);
  return {x:width*x,y:height*y,position:{left:x*100+"%",top:y*100+"%"},inside:x>=0 && x<=1 && y>=0 && y<=1};
}

type Props={data:Rainfall; change:(id:string)=>void};

export function GaugeLocator({data,change}:Props) {
  const site=project(data);
  const active=project(selectedGauge(data));
  const points=data.gauges.map(project);
  return <aside className={styles.stations} aria-label="Compare stations">
    <h2>Nearby gauges <span>24 h rain</span></h2>
    <div className={styles.locator}>
      <svg viewBox={`0 0 ${width} ${height}`} aria-hidden>
        <g fill="none" strokeLinecap="round" strokeLinejoin="round">
          <path d={paths.contours} stroke="#d0e2d6" strokeWidth="2"/>
          <path d={paths.roads} stroke="#fff" strokeWidth="6"/>
          <path d={paths.arteries} stroke="#ccdcd5" strokeWidth="14"/>
          <path d={paths.arteries} stroke="#fff" strokeWidth="9"/>
          <path d={paths.streams} stroke="#aacfd5" strokeWidth="3"/>
          <path d={paths.creeks} stroke="#79b6c2" strokeWidth="5"/>
          <path d={paths.areas} fill="#76b7c8" fillRule="evenodd" stroke="#76b7c8" strokeWidth="1"/>
          {site.inside && active.inside && <line x1={site.x} x2={active.x} y1={site.y} y2={active.y}
            strokeWidth="5" stroke="#07474a" strokeDasharray="7 11"/>}
        </g>
      </svg>
      <div className={styles.north} aria-hidden><Navigation2 size={14} fill="currentColor"/>N</div>
      <div className={styles.scale}><span style={{width:(2000/spanM*100)+"%"}}/>2 km</div>
      {data.gauges.map((g,i)=>points[i].inside &&
        <button key={g.id} aria-label={"Locate "+g.name} title={g.name+" · "+distance(g.distanceM)}
          aria-pressed={data.gauge===g.id} onClick={()=>change(g.id)}
          style={points[i].position}><span>{i+1}</span></button>)}
      {site.inside && <span className={styles.address} style={site.position} aria-hidden/>}
    </div>
    <p className={styles.mapCaption}><MapPin size={13} aria-hidden/>{site.inside ? "Registered address" : "Address outside this map"}
      <span>Vicmap · CC BY 4.0</span></p>
    <div className={styles.choices}>
      {data.gauges.map((g,i)=>{
        const day=g.day!;
        return <button key={g.id} aria-pressed={data.gauge===g.id} data-gauge={g.id} onClick={()=>change(g.id)}>
          <span>{i+1}</span>
          <span><b>{g.name.split(" · ")[0]}</b><small>{g.name.split(" · ")[1]} · {distance(g.distanceM)}</small></span>
          <span><b>{mm(day.totalMm)}</b><small data-held={day.status!=="checked"}>
            {day.status==="checked" && <Check size={13} aria-hidden/>}{status(day)}</small></span>
        </button>;
      })}
    </div>
    <p>Distances are straight lines from the address. The nearest gauge may be in a different catchment.</p>
  </aside>;
}
