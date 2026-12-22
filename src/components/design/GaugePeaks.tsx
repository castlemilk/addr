import { useRef, useState } from "react";
import { ChevronDown, ChevronRight, Download } from "lucide-react";
import { download, format } from "@/lib/explorer/display";
import { clock, dayName, height, mm, rate, stationHighsCsv } from "@/lib/design/gauge-display";
import type { Rainfall } from "@/lib/design/rainfall";
import styles from "./storm.module.css";

const measures=[
  ["days","Daily rain","24 hours ending at 09:00 AEST. Only checked totals are ranked."],
  ["hours","Hourly rain","Wettest clock hour per checked day. Times show the end of each hour in AEST."],
  ["levels","Creek level","Highest sample per gauge day in AEST. Heights are relative to this station."],
  ["flows","Creek flow","Highest hourly mean per fully checked day. Times show the end of each hour in AEST."],
] as const;
type Props={rain:Rainfall;through:number;select:(date:string,hour:number,flow:boolean)=>void};

export function GaugePeaks({rain,through,select}:Props) {
  const [choice,setMetric]=useState<typeof measures[number][0]>("days");
  const panel=useRef<HTMLDetailsElement>(null);
  const {peaks}=rain;
  if (!peaks) return null;
  const metric=choice==="flows" && !rain.flow ? "days" : choice;
  const rows=metric==="flows" ? rain.flow?.highs??[] : peaks[metric];
  const checked=peaks.coverage.reduce((n,y)=>n+y.checked,0);
  const total=peaks.coverage.reduce((n,y)=>n+y.days,0);
  function pick(date:string,hour:number) {
    if (panel.current) {
      panel.current.open=false;
      panel.current.querySelector("summary")?.focus({preventScroll:true});
      panel.current.scrollIntoView({block:"nearest"});
    }
    select(date,hour,metric==="flows");
  }
  return <details ref={panel} className={styles.peaks}>
    <summary data-peaks=""><ChevronDown size={16} aria-hidden/>Find station highs
      <span>Checked rain on {format(checked)} of {format(total)} days</span>
    </summary>
    <div className={styles.rankings}>
      <div>
        <div role="group" aria-label="Rank station highs" className={styles.measures}>
          {measures.filter(([id])=>rain.flow || id!=="flows").map(([id,label])=><button key={id} aria-pressed={id===metric}
            onClick={()=>setMetric(id)}>{label}</button>)}
        </div>
        <p>{measures.find(([id])=>id===metric)![2]}
          {metric==="flows" && " Complete flow on "+format(rain.flow?.checkedDays)+" of "+format(total)+" days."}</p>
        <ol data-ranks={metric}>
          {rows.map(row=><li key={row.date}>
            <button onClick={()=>pick(row.date,row.hour)} aria-current={rain.date===row.date && through===row.hour}
              data-date={row.date}>
              <span>{metric==="days" ? dayName(row.date,true) : clock(row.at,true)}
                {row.status!=="checked" && <small>Rain held</small>}
              </span>
              {(metric==="days" || metric==="hours") && <i aria-hidden style={{width:row.value/rows[0].value*100+"%"}}/>}
              <b>{metric==="levels" ? height(row.value) : metric==="flows" ? rate(row.value) : mm(row.value)}</b><ChevronRight size={14} aria-hidden/>
            </button>
          </li>)}
        </ol>
        {!rows.length && <p>No {metric==="levels"?"accepted samples":metric==="flows"?"complete flow days":"checked wet days"} in this archive.</p>}
      </div>
      <div>
        <table aria-label="Days covered by year">
          <thead><tr><th scope="col">Year</th><th scope="col">Days</th><th scope="col">Rain</th><th scope="col">Level</th></tr></thead>
          <tbody>{peaks.coverage.map(y=><tr key={y.year}>
            <th scope="row">{y.year}</th><td>{y.days}</td><td>{y.checked}</td><td>{y.sampled}</td>
          </tr>)}</tbody>
        </table>
        <p>Rain counts checked days. Level counts days with at least one accepted sample. Gaps may hide higher readings.</p>
        <button className={styles.highsCSV} onClick={()=>download(stationHighsCsv(rain),
          "addr-"+rain.gauge+"-highs.csv","text/csv;charset=utf-8")}>
          <Download size={14} aria-hidden/>Station highs CSV
        </button>
      </div>
    </div>
  </details>;
}
