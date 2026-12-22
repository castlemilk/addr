import type { ReactNode } from "react";
import { ArrowUpRight, ArrowRightLeft, ChevronRight, Move, Trash2, Undo2 } from "lucide-react";
import { shadeHours } from "@/lib/design/shadow";
import { format, nice } from "@/lib/explorer/display";
import { layers, recordKey, utilityColour } from "@/lib/design/layers";
import type { Balance, EventInput, GroundInput, Proposal, Rain, RecordLine, Sun, SunInput, Utilities } from "@/lib/design/types";
import styles from "./design.module.css";

const m2 = (v:number | undefined | null) => format(v,"m²",1);
const litres = (v:number | undefined | null) => format(v,"L",0);
const signed = (v:number) => (v>.4999?"+":"")+litres(Math.abs(v)<.5?0:v);

export function Measure({label,value,max,unit,onChange,step=1,range=max,min=0}:{
  label:string;value:number;max:number;unit:string;onChange:(value:number)=>void;step?:number;range?:number;min?:number;
}) {
  return <div className={styles.measure}>
    <label><span>{label}</span><span>
      <input type="number" min={min} max={max} step="any" aria-label={label} value={value}
        onChange={e=>onChange(Math.min(max,Math.max(min,Number(e.target.value)||0)))}/>{unit}
    </span></label>
    <input type="range" min={min} max={range} step={step} value={Math.min(value,range)}
      aria-label={label+" slider"} onChange={e=>onChange(Number(e.target.value))}/>
  </div>;
}

function Bar({balance,gross,title}:{balance:Balance;gross:number;title:string}) {
  const width = (litres:number) => (gross ? litres/gross*100 : 0)+"%";
  return <div className={styles.bar}>
    <div><span>{title}</span><strong>{litres(balance.runoffL)}</strong></div>
    <div aria-hidden="true">
      <i style={{width:width(balance.runoffL)}}/><i style={{width:width(balance.groundLossL)}}/><i style={{width:width(balance.capturedL)}}/>
    </div>
  </div>;
}

const storageExamples = {paving:20,garden:40} as const;
export function groundExample(points:GroundInput["points"]):GroundInput {
  return {points,type:"paving",retentionMm:storageExamples.paving};
}

type GroundProps = {
  ground?:GroundInput; result?:Rain["surface"]; issue?:string; retry:()=>void;
  onChange:(ground?:GroundInput)=>void; onDraw:()=>void; onExample:()=>void; onEdit:()=>void;
  undo?:()=>void; drawing:boolean; baseline:boolean;
};

export function GroundEditor({ground,result,issue,retry,onChange,onDraw,onExample,onEdit,undo,drawing,baseline}:GroundProps) {
  const choose = (type:GroundInput["type"])=>{
    if (ground && ground.type!==type) onChange({...ground,type,retentionMm:storageExamples[type]});
  };
  if (drawing) return <div className={styles.ground}>
    <h3>Draw the surface</h3>
    <p>Mark the corners inside the lot. Tap the first corner or Finish to close the outline. Roof areas will be excluded.</p>
  </div>;
  return <section className={styles.ground} aria-label="Surface storage">
    <h3>Surface storage</h3>
    {ground ? <>
      <div role="group" className={styles.modes} aria-label="Surface type">
        <button aria-pressed={ground.type==="paving"} onClick={()=>choose("paving")}>Permeable paving</button>
        <button aria-pressed={ground.type==="garden"} onClick={()=>choose("garden")}>Rain garden</button>
      </div>
      <Measure label="Surface retention" value={ground.retentionMm} unit="mm" max={1000} range={100}
        onChange={retentionMm=>onChange({...ground,retentionMm})}/>
      {issue ? <p role="alert">{issue} <button onClick={retry}>Retry</button></p> :
        !result ? <p role="status">Checking the open area…</p> :
        result.appliedM2==null ? <p>Building coverage is unknown. The open area and storage cannot be calculated.</p> :
        result.appliedM2===0 ? <p className={styles.caution}>The entire surface is under a roof. Move the outline to open ground.</p> :
        <div aria-live="polite">
          <b>{litres(result.retainedL)} held · {litres(result.excessL)} excess</b>
          <p>{m2(result.appliedM2)} open{(result.excludedM2??0)>.001 && " · "+m2(result.excludedM2)+" under roofs"}
            {" · "}{litres(result.capacityL)} capacity</p>
          {result.changeL!=null && <p>Surface alone changes runoff by {signed(result.changeL)}</p>}
        </div>}
      {baseline && <small>The map shows the existing site. These settings apply to the proposal.</small>}
      <small>This depth replaces open ground retention here. Only direct rain fills the surface.</small>
    </> : <small>Draw one area to compare paving or a rain garden. Existing and proposed roofs stay separate.</small>}
    <div className={styles.groundActions}>
      <button onClick={onDraw}>{ground ? "Redraw area" : "Draw area"}</button>
      {ground ? <button onClick={onEdit}><Move size={14}/>Edit area</button> :
        <button onClick={onExample}>Try 24 m²</button>}
      {undo && <button onClick={undo}><Undo2 size={14}/>Undo area</button>}
      {ground && <button onClick={()=>onChange()}><Trash2 size={14}/>Remove area</button>}
    </div>
    <small>Example depths are {storageExamples.paving} mm for paving and {storageExamples.garden} mm for a garden. Adjust to suit the site.</small>
  </section>;
}

export function RainPanel({rain,gauges,proposal,change,baseline,compare,onOutlet,children,drawing,waitingForSurface,outletCheck}:{
  rain:Rain;gauges:ReactNode;proposal?:Proposal;children:ReactNode;change:(event:EventInput)=>void;drawing:boolean;waitingForSurface:boolean;outletCheck:ReactNode;
  baseline:boolean;compare:(existing:boolean)=>void;onOutlet:(percent?:number)=>void}) {
  const {rainMm,lossMm,storageL,grossL,existing,proposed,changeL,outlet} = rain;
  const shown = baseline ? existing : waitingForSurface ? undefined : proposed??existing;
  const event = {rainMm,lossMm,storageL};
  return <div className={styles.panel}>
    <div><h2>{litres(grossL)} of rain</h2><p>One event across the lot</p></div>
    <div className={styles.inputs}>
      {gauges}
      {!rain.recorded && <Measure label="Rainfall" unit="mm" value={rainMm} max={1000} range={120} onChange={n=>change({...event,rainMm:n})}/>}
      <Measure label="Open ground retention" unit="mm" value={lossMm} max={1000} range={60} onChange={n=>change({...event,lossMm:n})}/>
      {proposal && <Measure label="Empty tank capacity" unit="L" value={storageL} max={1000000} range={5000} step={50}
        onChange={n=>change({...event,storageL:n})}/>}
    </div>
    {proposed && <div className={styles.modes} role="group" aria-label="Rain map">
      <button aria-pressed={baseline} disabled={drawing} onClick={()=>compare(true)}>Existing</button>
      <button aria-pressed={!baseline} disabled={drawing} onClick={()=>compare(false)}>With proposal</button>
    </div>}
    {children}
    {proposed && !drawing && !baseline && (proposal?.newCoverM2??0)>0 && <div className={styles.outlet}>
      <b>New roof runoff</b>
      <div className={styles.modes} role="group" aria-label="New roof runoff">
        <button aria-pressed={!outlet} onClick={()=>onOutlet()}>Distributed</button>
        <button aria-pressed={!!outlet} onClick={()=>onOutlet(outlet?.percent??0)}>One outlet</button>
      </div>
      {outlet ? <>
        <Measure label="Around roof edge" value={outlet.percent} unit="%" max={100} step={.1} onChange={onOutlet}/>
        <small><b>{litres(outlet.releasedL)} at the outlet.</b> {outlet.routed ?
          "Drag the dot in Plan or use the slider. Water starts on the ground at that edge." :
          "The discharge point is shown in plan. Flow paths are unavailable."}</small>
        {outletCheck}
      </> : <small>Uncaptured rain starts beneath each patch of new roof.</small>}
    </div>}
    {existing && <div className={styles.chart}>
      <Bar balance={existing} gross={grossL} title="Existing runoff"/>
      {proposed && <Bar balance={proposed} gross={grossL} title="Proposed runoff"/>}
      {changeL!=null && <b>{signed(changeL)} change in surface runoff</b>}
    </div>}
    {shown && <dl className={styles.metrics}>
      <div><dt><i style={{background:"#78aa85"}}/>{!baseline && rain.surface ? "Ground and surface retention" : "Ground retention"}</dt><dd>{litres(shown.groundLossL)}</dd></div>
      {proposal && <div><dt><i style={{background:"#d0933a"}}/>Tank capture</dt><dd>{litres(shown.capturedL)}</dd></div>}
      {shown.edgeL!=null && <>
        <div><dt>Leaving the site</dt><dd>{litres(shown.edgeL)}</dd></div>
        <div><dt>Remaining on surface</dt><dd>{litres(shown.remainingL)}</dd></div>
      </>}
    </dl>}
    {rain.unavailable && <p className={styles.caution}>{rain.unavailable}</p>}
    <small>{existing && (proposal ? "The tank receives rain from new cover only. Set free capacity to 0 L for a full tank. " : "Draw a footprint to test a tank. ")}
      The model excludes pipe capacity and water entering from outside the site.</small>
  </div>;
}

type ProposalProps = {proposal?:Proposal;utilities:Utilities;rain:Rain;pick:(record:RecordLine)=>void;
  onDraw:()=>void;onTry:()=>void;onMove:()=>void;onUndo?:()=>void;onClear:()=>void;onRain:()=>void;
  sun:Sun;shadeIssue?:string;onSun:(sun:SunInput)=>void;canShowHeight:boolean;drawing:boolean;onEdit:()=>void};

export function ProposalPanel({proposal,utilities,rain,pick,onTry,onDraw,onMove,onUndo,onClear,onRain,
  sun,shadeIssue,onSun,canShowHeight,drawing,onEdit}:ProposalProps) {
  const {heightM,season,hour,shadowM2,impact} = sun;
  const current = {heightM,season,hour};
  const undo = <button disabled={!onUndo || drawing} onClick={onUndo}><Undo2 size={14}/>Undo edit</button>;
  if (!proposal) return <div className={styles.panel}>
    <div><h2>{drawing ? "Draw the outline" : "Test a footprint"}</h2>
      <p>{drawing ? "Set at least three corners inside the lot. Select Finish to measure the proposal." :
        "Sketch a roof or try a 24 m² example. Move it to compare water, building overlap and utility crossings."}</p>
    </div>
    {!drawing && <div className={styles.row}>
      <button onClick={onTry}>Use example</button><button onClick={onDraw}>Start drawing</button>
      {onUndo && undo}
    </div>}
    <small>Examples favour mapped crossings when present. They illustrate a check and do not recommend a location.</small>
  </div>;
  return <div className={styles.panel}>
    <div><h2>{m2(proposal.areaM2)} footprint</h2><p>{proposal.newCoverM2==null ? "New covered area unknown" :
      m2(proposal.newCoverM2)+" of additional cover"}</p></div>
    <div className={styles.row}>
      <button onClick={onEdit} disabled={drawing}><Move size={14}/>Edit in plan</button>
      {proposal.contacts.length>0 && <button onClick={onMove} disabled={drawing}><ArrowRightLeft size={14}/>Try another 6 × 4 m</button>}
    </div>
    {canShowHeight && <div className={styles.inputs}>
      <Measure label="Proposed height" value={heightM} unit="m" step={.5} min={1} max={12} onChange={heightM=>onSun({...current,heightM})}/>
      {shadowM2!=null && <>
        <div className={styles.row}>
          <div className={styles.modes} role="group" aria-label="Shadow season">
            {["summer","winter"].map(s=><button key={s} aria-pressed={s===season}
              onClick={()=>onSun({...current,season:s})}>{nice(s)}</button>)}
          </div>
          <select aria-label="Shadow hour" value={hour} onChange={e=>onSun({...current,hour:Number(e.target.value)})}>
            {shadeHours.map(h=><option key={h} value={h}>{h>12?h-12:h} {h>=12?"pm":"am"}</option>)}
          </select>
        </div>
        {impact ? <div aria-live="polite">
          <dl className={styles.metrics} aria-label="Shadow on open ground">
            <div><dt><i style={{background:layers.newShade.colour}}/>{layers.newShade.label}</dt><dd>{m2(impact.addedM2)}</dd></div>
            <div><dt><i style={{background:layers.overlap.colour}}/>{layers.overlap.label}</dt><dd>{m2(impact.overlapM2)}</dd></div>
          </dl>
          <small>The proposal casts {m2(shadowM2)} of shadow on open ground.
            {impact.treeM2>0 && " Trees alone already shade "+m2(impact.treeM2)+" of it."}</small>
        </div> : <small><b>{m2(shadowM2)} of open ground in shadow.</b> Existing shade unknown. {shadeIssue}</small>}
      </>}
    </div>}
    <dl className={styles.metrics}>
      <div><dt>Existing building overlap</dt><dd>{m2(proposal.buildingM2)}</dd></div>
      <div><dt>Flood control overlap</dt><dd>{m2(proposal.planningM2)}</dd></div>
      <div><dt>Flood study overlap</dt><dd>{m2(proposal.studyM2)}</dd></div>
    </dl>
    <div className={styles.hits}>
      <b>{!utilities.available ? "Utility coverage unavailable" : proposal.contacts.length ?
        proposal.contacts.length+" mapped "+(proposal.contacts.length===1?"contact":"contacts") : "No mapped contacts"}</b>
      {proposal.contacts.map(hit=>{
        const record = utilities.records.find(r=>recordKey(r)===recordKey(hit));
        return record && <button key={recordKey(record)} onClick={()=>pick(record)}>
          <i style={{background:utilityColour(record)}}/><span>{record.label}</span>
          <b>{hit.relation==="boundary"?"Edge":hit.insideM==null?"Point":format(hit.insideM,"m",2)}</b><ChevronRight size={14}/>
        </button>;
      })}
    </div>
    <button className={styles.rainLink} onClick={onRain}>
      {rain.changeL==null ? "Rain event" : signed(rain.changeL)+" runoff at "+format(rain.rainMm,"mm")+(rain.surface ? " with surface" : "")}<ArrowUpRight size={16}/>
    </button>
    <div className={styles.row}>{undo}<button onClick={onClear} disabled={drawing}><Trash2 size={14}/>Clear</button></div>
    <small>Missing values are unknown. Check the title and current plans before relying on a location.</small>
  </div>;
}
