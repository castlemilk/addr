import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { ArrowRight, Box, MapPin } from "lucide-react";
import type { NearbyExample } from "@/lib/nearby-examples";
import styles from "./nearby.module.css";
import platform from "./platform.module.css";

const tabs={parcels:"Parcels",pins:"Address pins",drains:"Stormwater"};

export function PlanLayers({example}:{example:NearbyExample}) {
  const {paths,pin,radius,scale}=example;
  return <g strokeLinejoin="round" fillRule="evenodd">
    <path d={paths.lots} stroke="#8f8bc9" strokeWidth=".85" fill="#272357"/>
    <path d={paths.roads} stroke="#7f7da8" strokeWidth="1" fill="#3d3a72"/>
    <path d={paths.lines} stroke="#b9b6e2" fill="none" strokeDasharray="4 4"/>
    <path d={paths.active} fill="#8fd0ff" fillOpacity=".45" stroke="#bfe4ff" strokeWidth="1.7"/>
    <circle cx={pin[0]} cy={pin[1]} r={radius*scale} fill="#bfe4ff" fillOpacity=".045" stroke="#dcdcec"
      strokeDasharray="5 5" strokeWidth="1.4"/>
    <path d={paths.site} fill="#8ee0b5" fillOpacity=".32" stroke="#8ee0b5" strokeWidth="2.8"/>
  </g>;
}

function LocalPlan({example}:{example:NearbyExample}) {
  const {kind,paths,pin,nearest,other,pits,labels,width,height,radius}=example;
  return <figure className={styles.figure}>
    <div className={styles.map}>
      <svg viewBox={[-width/2,-height/2,width,height].join(" ")} role="img"
        aria-label={example.street+", north up. Circle shows "+radius+" metres around the local pin."}>
        <PlanLayers example={example}/>
        <g className={styles.road}>
          {labels.map(({name,x,y,angle})=><text key={name} transform={"translate("+x+" "+y+") rotate("+angle+")"}>{name}</text>)}
        </g>
        {paths.pipes && <path d={paths.pipes} stroke="#7baaff" strokeWidth="3.5" fill="none"/>}
        {pits.map(([x,y],i)=><circle key={i} data-example-marker="pit" cx={x} cy={y} r="5" stroke="#131130" strokeWidth="1.7" fill="#ffcc59"/>)}
        {nearest && other && <>
          <line x1={pin[0]} y1={pin[1]} x2={nearest[0]} y2={nearest[1]} stroke="#ffffff" strokeWidth="2.5" strokeDasharray="4 3"/>
          <circle cx={nearest[0]} cy={nearest[1]} r="3.5" fill="#1e1b48" stroke="#8ee0b5" strokeWidth="2"/>
          <circle data-example-marker="vicmap" cx={other[0]} cy={other[1]} r="7" fill="#3278dc" stroke="white" strokeWidth="2.5"/>
          <text x={other[0]+16} y={other[1]+4} className={styles.tag}>Vicmap pin</text>
        </>}
        <circle cx={pin[0]} cy={pin[1]} r="15" fill="#f97361" fillOpacity=".32"/>
        <circle data-example-marker="pin" cx={pin[0]} cy={pin[1]} r="7" fill="#ef5946" stroke="white" strokeWidth="2.5"/>
      </svg>
      <div className={styles.key}><i/>{radius} m from pin</div>
      <div className={styles.north} aria-hidden>N<span/></div>
      <div className={styles.legend}>
        {kind==="drains" ? <><i className={styles.pit}/>Pit<i className={styles.pipe}/>Drainpipe</> :
          <><i className={styles.site}/>Registered site</>}
      </div>
    </div>
    <figcaption>Vicmap © State of Victoria{kind==="drains" && " and stormwater © City of Melbourne"}.{" "}
      <a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noopener noreferrer">CC BY 4.0</a>
    </figcaption>
  </figure>;
}

export default function NearbyShowcase({examples}:{examples:NearbyExample[]}) {
  const params=useSearchParams();
  const kind=params.get("example");
  const selected=examples.find(e=>e.kind===kind);
  const example=selected ?? examples[0];
  const unavailable=!selected && Object.entries(tabs).find(([key])=>key===kind)?.[1];
  if(!example && !unavailable)return null;
  function select(next:NearbyExample["kind"]) {
    const url=new URL(window.location.href);
    url.searchParams.set("example",next);
    url.hash="nearby";
    window.history.replaceState(null,"",url);
  }
  const notice=unavailable && <p className={platform.bounds+" "+styles.notice} role="status">
    The {unavailable} example is unavailable with the data installed here.{" "}
    {example ? <>Showing {tabs[example.kind]}.</> : <Link href="/#search" prefetch={false}>Find an address <ArrowRight size={16} aria-hidden/></Link>}
  </p>;
  if(!example)return <section id="nearby" className={styles.section}>{notice}</section>;
  return <section id="nearby" className={styles.section} aria-labelledby="nearby-title" data-example-kind={example.kind}>
    {notice}
    <div className={platform.bounds+" "+styles.grid}>
      {examples.length>1 && <form className={styles.tabs} method="get" action="/everything#nearby" aria-label="Nearby examples">
        {params.get("q") && <input type="hidden" name="q" value={params.get("q") ?? ""}/>}
        {examples.map(e=><button key={e.kind} type="submit" name="example" value={e.kind} aria-pressed={example.kind===e.kind}
          data-nearby-choice={e.kind} onClick={event=>{event.preventDefault();select(e.kind);}}>{tabs[e.kind]}</button>)}
      </form>}
      <div className={styles.story} aria-live="polite" aria-atomic>
        <h2 id="nearby-title">{example.title}</h2>
        <div className={styles.place}><MapPin size={17} aria-hidden/>{example.street}, {example.place}</div>
        <p>{example.description}</p>
      </div>
      <LocalPlan example={example}/>
      <div className={styles.details}>
        <dl>{example.facts.map(([term,value])=><div key={term}><dt>{term}</dt><dd>{value}</dd></div>)}</dl>
        <div className={styles.links}>
          <a href={example.plan} data-nearby-link="plan">Explore records <ArrowRight size={17} aria-hidden/></a>
          <a href={example.map} data-nearby-link="map"><Box size={17} aria-hidden/>Open 3D map</a>
        </div>
      </div>
    </div>
  </section>;
}
