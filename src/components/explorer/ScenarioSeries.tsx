import { downhill } from "@/lib/elevation";
import { csv, download, format } from "@/lib/explorer/display";
import type { Canopy, ScenarioSeries, Settings } from "@/lib/scenarios/types";
import { Download } from "lucide-react";
import styles from "./scenarios.module.css";

const comparisons={
  heat:["Shade through the day","Open ground in shade each hour, in Melbourne time"],
  wind:["Compare wind directions","Open sightlines by the direction the wind comes from"],
  flood:["Compare water levels","Ground reached at each rise above the lot’s low point"],
};

function DirectionPlot({points,active,trial}:{points:ScenarioSeries["points"];active:number;trial:boolean}) {
  const at=(bearing:number,length:number)=>{
    const a=bearing*Math.PI/180;
    return [length*Math.sin(a),-length*Math.cos(a)];
  };
  const line=(key:"withTrees"|"withoutTrees"|"retained")=>points.map(p=>at(p.at,p[key]??0).join(",")).join(" ");
  return <svg viewBox="-132 -132 264 264" className={styles.polar} aria-label={"Open paths out to 100% on the outer ring. "+(trial ? "Green includes proposed trees, amber shows existing trees." : "Green includes trees, amber excludes them.")} role="img">
    {[25,50,75,100].map(r=><circle key={r} r={r} fill="none" stroke="#dcdcec" strokeDasharray={r===100 ? undefined : "2 2"}/>)}
    {points.map(({at:b})=>{
      const [x,y]=at(b,116);
      return <g key={b}>
        <path d={"M0 0L"+at(b,100)} stroke="#dcdcec"/>
        <text x={x} y={y} textAnchor="middle" dominantBaseline="central" fontSize="13" fill="#1c1a45"
          fontWeight={b===active ? 750 : 500}>{downhill(b)}</text>
      </g>;
    })}
    <polygon points={line(trial ? "retained" : "withoutTrees")} stroke="#b97736" fill="#ce7e33" fillOpacity=".13" strokeWidth={2}/>
    <polygon points={line("withTrees")} stroke="#00695b" fill="#00695b" fillOpacity=".24" strokeWidth={2.5}/>
    <path d={"M0 0L"+at(active,100)} stroke="#1c1a45" strokeWidth={2} strokeDasharray="3 2"/>
    <circle r="3" fill="#1c1a45"/>
  </svg>;
}

export default function Series({uuid,series,input,canopy,update,toggle,showingHours}:{
  uuid:string;series?:ScenarioSeries;canopy?:Canopy;input:Settings;update:(s:Settings)=>void;toggle:(open:boolean)=>void;showingHours:boolean;
}) {
  const mode=input.scenario;
  const trial=!!canopy?.planted.length;
  const first=trial ? "Proposed" : "With trees",second=trial ? "Existing" : "Without trees";
  const active=mode==="heat" ? input.hour : mode==="wind" ? input.bearing : input.rise;
  const [title,description]=comparisons[mode];
  const exportRows=()=>{
    if (!series) return;
    const paired=mode!=="flood";
    const settings=canopy && input.scenario!=="flood" && (trial || input.historicalHeights) ? {
      historical_heights:String(!!input.historicalHeights),planting:input.planting??"",
      survey_source:canopy.source,survey_note:canopy.note,
    } : undefined;
    const rows=series.points.map(p=>[uuid,mode,input.scenario==="heat" ? input.season : "",p.at,
      ...(paired ? [p.withTrees,p.withoutTrees] : [p.percent]),...(trial ? [p.retained] : []),...Object.values(settings??{})]);
    const field=mode==="heat" ? "melbourne_hour" : mode==="wind" ? "from_degrees" : "rise_m";
    const header=["address_uuid","modelled_scenario","season",field,...(paired ?
      [series.measure+"_with_trees",series.measure+"_without_trees"] : [series.measure]),
      ...(trial ? [series.measure+"_existing_trees"] : []),...Object.keys(settings??{})];
    download(csv([header,...rows]),"addr-"+mode+"-"+uuid+".csv","text/csv");
  };
  return <details className={styles.series} data-series={mode} onToggle={e=>toggle(e.currentTarget.open)}>
    <summary>{title}</summary>
    {series && <>
      <p>{description}. {trial && "Proposed includes existing trees. "}Select a column to update the map.</p>
      <div className={styles.graph}>
        {mode==="wind" && <DirectionPlot trial={trial} points={series.points} active={active}/>}
        <div className={styles.chart}>
          <div className={styles.chartHeader}>
            {mode!=="flood" && <><span>{first}</span><span>{second}</span></>}
            <button type="button" onClick={exportRows}><Download size={15}/>Comparison CSV</button>
          </div>
          <div role="group" aria-label={title} className={styles.columns}>
            {series.points.map(({at,percent,withTrees,withoutTrees,retained})=>{
              const base=trial ? retained : withoutTrees;
              const name=mode==="heat" ? (at%12 || 12)+(at<12 ? "am" : "pm") : mode==="wind" ? downhill(at) : at+" m";
              const set=()=>update(input.scenario==="heat" ? {...input,hour:at} :
                input.scenario==="wind" ? {...input,bearing:at} : {...input,rise:at});
              const caption=name+", "+(mode==="flood" ? format(percent,"%",2) :
                format(withTrees,"%",2)+" "+first.toLowerCase()+", "+format(base,"%",2)+" "+second.toLowerCase());
              return <button key={at} type="button" onClick={set} aria-pressed={!showingHours && at===active} disabled={percent==null}
                aria-label={caption} title={caption} data-setting={at}>
                <b>{format(mode==="flood" ? percent : withTrees,"%",0)}</b>
                <span>
                  <i style={{height:((mode==="flood" ? percent : withTrees)??0)+"%"}}/>
                  {mode!=="flood" && <i style={{height:(base??0)+"%"}}/>}
                </span>
                {mode!=="flood" && <b>{format(base,"%",0)}</b>}{name}
              </button>;
            })}
          </div>
        </div>
      </div>
    </>}
  </details>;
}
