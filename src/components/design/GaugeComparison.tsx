import { ChevronDown } from "lucide-react";
import { clock, gaugeRange, litres, mm } from "@/lib/design/gauge-display";
import type { RainInput } from "@/lib/design/rainfall";
import styles from "./storm.module.css";

type Props={
  rows:RainInput["comparisons"]; current:string; total:number; switchTo:(id:string)=>void;
};

export function GaugeComparison({rows,current,total,switchTo}:Props) {
  if (rows.length<2) return <p>There is no second checked gauge for this day.</p>;
  const at=rows[0].balance!;
  const proposed=at.proposedRunoffL!=null;
  return <details className={styles.compare}>
    <summary data-compare-gauges="">
      <ChevronDown size={15} aria-hidden/>Compare {rows.length} gauges
      <span>{gaugeRange(rows)} by {at.end.slice(11,16)}</span>
    </summary>
    <p>Each row applies one gauge’s rain through {clock(at.end,true)} AEST to the same lot.
      {" "}{rows.length} of {total} gauges passed the rain checks. Actual rain here may differ.</p>
    <ul aria-label="Site results by gauge">
      {rows.map(({gauge,name,balance})=>{
        const b=balance!;
        return <li key={gauge} data-active={gauge===current}>
          <button aria-pressed={gauge===current} onClick={()=>switchTo(gauge)}>{name}</button>
          <dl>
            <div><dt>Rain</dt><dd>{mm(b.throughMm)}</dd></div>
            <div><dt>On lot</dt><dd>{litres(b.grossL)}</dd></div>
            {b.existingRunoffL!=null && <div><dt>Existing runoff</dt><dd>{litres(b.existingRunoffL)}</dd></div>}
            {proposed && <div><dt>Proposed runoff</dt><dd>{litres(b.proposedRunoffL)}</dd></div>}
            {b.overflowL!=null && <div><dt>Roof overflow</dt><dd>{litres(b.overflowL)}</dd></div>}
          </dl>
        </li>;
      })}
    </ul>
  </details>;
}
