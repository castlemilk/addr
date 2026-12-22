import { downhill } from "@/lib/elevation";
import { format } from "@/lib/explorer/display";
import { frequency, sectorIndex, speedBands, type Sector, type Station } from "@/lib/scenarios/station-wind";
import styles from "./station-wind.module.css";

const ranges=["<10","10–20","20–30","30+"];
const shades=["#7bccc5","#299b9c","#246589","#232f5b"];
const position=(bearing:number,r:number)=>{
  const a=bearing*Math.PI/180;
  return [Math.sin(a)*r,-Math.cos(a)*r];
};

function wedge(bearing:number,inner:number,outer:number,half=17) {
  const from=bearing-half,to=bearing+half;
  return `M${position(from,inner)}L${position(from,outer)}A${outer},${outer} 0 0 1 ${position(to,outer)}L${position(to,inner)}A${inner},${inner} 0 0 0 ${position(from,inner)}Z`;
}

export function windLabel(s:Sector,total:number) {
  return downhill(s.bearing)+" · "+format(s.count)+" of "+format(total)+" observations ("+format(frequency(s.count,total),"%")+")";
}

export default function WindRose({station,bearing,choose}:{
  station:Station;bearing:number;choose?:(from:number)=>void;
}) {
  const {count,calm,sectors}=station;
  const selected=choose && sectors[sectorIndex(bearing)];
  const max=Math.max(...sectors.map(s=>s.count));
  const scale=Math.max(5,5*Math.ceil(max*20/count));
  const radius=(observations:number)=>31+85*(frequency(observations,count)??0)/scale;
  return <figure className={styles.rose}>
    <svg viewBox="-147 -147 294 294" role={choose ? "group" : "img"}
      aria-label={station.name+" wind rose, from true north clockwise. Outer ring "+scale+"% of reports including calm."}>
      {[.25,.5,.75,1].map(f=><circle r={31+85*f} key={f} fill="none" stroke="#bed5d4" strokeDasharray={f===1 ? undefined : "2 3"}/>)}
      {sectors.map((s,i)=>{
        const active=!!choose && sectorIndex(bearing)===i;
        const [x,y]=position(s.bearing,133);
        const parts=speedBands.map((key,j)=>{
          const before=speedBands.slice(0,j).reduce((n,k)=>n+s[k],0);
          if (!s[key]) return null;
          return <path key={key} d={wedge(s.bearing,radius(before),radius(before+s[key]))} fill={shades[j]}/>;
        });
        const description=windLabel(s,count)+". "+speedBands.map((k,b)=>ranges[b]+" km/h · "+s[k]).join(", ");
        return <g key={s.bearing} role={choose ? "button" : undefined} data-rose={s.bearing}
          tabIndex={choose ? 0 : undefined} aria-pressed={choose ? active : undefined}
          aria-label={choose ? "Test "+description : undefined} onClick={choose && (()=>choose(s.bearing))}
          onKeyDown={choose && (e=>{
            if (e.key==="Enter" || e.key===" ") {e.preventDefault();choose(s.bearing);}
          })}>
          <title>{description}</title>
          <path className={styles.sector} d={wedge(s.bearing,31,118,20.5)}/>
          <path stroke="#c5d9d9" strokeDasharray="2 3" d={"M"+position(s.bearing,31)+"L"+position(s.bearing,116)}/>
          {parts}
          {active && <rect x={x-14} y={y-11} width="28" height="22" rx="7" fill="#113f43"/>}
          <text x={x} y={y} textAnchor="middle" dominantBaseline="central" fontSize="13" fontWeight="610"
            fill={active ? "#fff" : "#183d43"}>{downhill(s.bearing)}</text>
        </g>;
      })}
      <circle r="30" fill="#f0f6f5"/>
      <g textAnchor="middle" fill="#214e50">
        <text y="-1" fontWeight="650" fontSize="13">{format(frequency(calm,count),"%")}</text>
        <text y="13" fontSize="11">Calm</text>
      </g>
    </svg>
    <figcaption>Outer ring {scale}% · speeds in km/h</figcaption>
    <div className={styles.key}>{ranges.map((range,i)=><span key={range}>
      <span><i style={{background:shades[i]}}/>{range}</span>
      {selected && <b>{format(selected[speedBands[i]])}</b>}
    </span>)}</div>
    {selected && <p role="status">{downhill(selected.bearing)} sector · {format(selected.count)} {selected.count===1 ? "observation" : "observations"}</p>}
  </figure>;
}
