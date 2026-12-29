import { assumptions,economics,keys,type Budget } from "@/lib/design/economics";
import { money,percent,unit } from "@/lib/suburbs/format";
import type { Envelope,Proposal } from "@/lib/design/types";
import styles from "./design.module.css";

export default function Feasibility({proposal,envelope,budget,setBudget,stored,stale}:{
  proposal?:Proposal;envelope:Envelope;budget?:Budget;setBudget:(value?:Budget)=>void;stored:boolean;stale:boolean;
}) {
  const inputs=budget??{levels:1,units:1};
  const result=economics(proposal?.areaM2,inputs);
  return <section className={styles.feasibility} aria-label="Project feasibility">
    <div>
      <h2>Project feasibility</h2>
      <p>{proposal ? unit(proposal.areaM2," m²")+" footprint" : "Draw a footprint in Proposal to calculate a scenario."}
        {proposal ? " · " : " "}{stale ? "Recheck planning controls" : unit(envelope.remainingM2," m²")+" inside selected setbacks and exclusions"}</p>
      {(envelope.proposalOutsideM2??0)>0 && <p role="alert">{unit(envelope.proposalOutsideM2," m²")} of the footprint lies outside your envelope. Figures use the full footprint.</p>}
      <p>Storeys repeat the footprint at each level. Enter total land costs and add fees, financing, tax and other costs to your own assumptions. Contingency applies to construction only.</p>
      <p>Screening only. Site capacity, floor area and approvals need separate verification. These inputs stay in this browser and are excluded from shared links and exported site reports.</p>
      <div className={styles.row}>
        <button type="button" disabled={!budget} onClick={()=>setBudget(undefined)}>Clear assumptions</button>
        {budget && <small>{stored?"Saved in this browser":"In memory only"}</small>}
      </div>
    </div>
    <div>
      <div className={styles.costs}>
        {keys.map(k=><label key={k}>{assumptions[k]}
          <input type="number" inputMode="decimal" min={k==="levels" || k==="units"?1:0} step={k==="levels" || k==="units"?1:"any"}
            value={inputs[k]??""} onChange={e=>{
              const next={...inputs};
              if (e.target.value==="") delete next[k];else next[k]=e.target.valueAsNumber;
              setBudget(next);
            }}/>
        </label>)}
      </div>
      <div aria-live="polite">{result ? <dl className={styles.metrics}>
        {[
          ["Modelled floor area",unit(result.floorM2," m²")],["Construction",money(result.construction)],
          ["Contingency",money(result.allowance)],["Total project cost",money(result.cost)],
          ["Break-even per dwelling",money(result.perUnit)],["Gross proceeds",money(result.revenue)],
          ["Surplus or shortfall",money(result.balance)],["Margin on proceeds",percent(result.margin)],
        ].map(([label,value])=><div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}
      </dl> : <p>Use a footprint and complete every field. Enter zero for costs you have excluded. Storeys and dwellings must be positive whole numbers.</p>}</div>
    </div>
  </section>;
}
