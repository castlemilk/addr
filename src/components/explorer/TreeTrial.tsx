import { useMemo, useState } from "react";
import { ArrowLeft, Download, MapPinPlus, Move, TreeDeciduous, X } from "lucide-react";
import { changeQuery, download, format } from "@/lib/explorer/display";
import { EvidenceError } from "@/lib/explorer/evidence-error";
import { withCanopy, type Prepared, type StudyModel } from "@/lib/scenarios/packet";
import { cellPin, exampleSize, maxTrees, summerExample } from "@/lib/scenarios/planting";
import { plantingGeoJson } from "@/lib/sites/export";
import type { ScenarioReport, Settings, TreeInput } from "@/lib/scenarios/types";
import styles from "./tree-trial.module.css";

function focusMap() {
  requestAnimationFrame(()=>document.getElementById("scenario-map")?.scrollIntoView({block:"center"}));
}

export function clearTrial() {
  changeQuery({planting:null,historicalHeights:null,treeView:null,daylight:null},true);
}

export function useTreeTrial(base:Prepared|undefined,input:Settings,showingHours:boolean,layer:string|null) {
  const view=layer==="retained" || layer==="change" ? layer : "planted";
  const setView=(next:"retained"|"planted"|"change")=>changeQuery({treeView:next==="planted" ? null : next},true);
  const enabled=input.scenario!=="flood";
  const planting=enabled ? input.planting : undefined;
  const historicalHeights=enabled && input.historicalHeights;
  const {model,problem}=useMemo<{model?:StudyModel;problem?:string}>(()=>{
    if (!base || !enabled) return {model:base};
    try { return {model:withCanopy(base,{planting,historicalHeights})}; }
    catch (error) {
      if (!(error instanceof EvidenceError)) throw error;
      return {problem:error.message};
    }
  },[base,enabled,historicalHeights,planting]);
  const [editing,edit]=useState(false);
  const open=editing && enabled && input.trees && !showingHours;
  const [action,place]=useState<"new"|"move">();
  const [selected,select]=useState(0);
  const [failure,fail]=useState("");
  const [tested,setTested]=useState(0);
  const canopy=model?.canopy;
  const field=model?.field;
  const trees=canopy?.planted??[];
  const index=Math.max(0,Math.min(selected,trees.length-1));
  const active=trees[index];
  const editingView=view==="change" ? "change" : null;
  const stop=()=>{place(undefined);fail("");};
  const close=()=>{stop();edit(false);};
  const show=(i=index)=>{
    stop();
    select(i);
    edit(true);
    if (enabled) changeQuery({daylight:null,trees:"true",treeView:editingView},true);
  };
  const save=(rows:TreeInput[],next:number,example=0)=>{
    if (!base) return;
    const plan=rows.length ? JSON.stringify(rows.map(({lon,lat,heightM,diameterM,baseM})=>
      ({lon,lat,heightM,diameterM,baseM}))) : undefined;
    try { withCanopy(base,{historicalHeights,planting:plan}); }
    catch (error) {
      if (!(error instanceof EvidenceError)) throw error;
      fail(error.message);
      return;
    }
    select(next);
    setTested(example);
    stop();
    changeQuery({planting:plan??null,daylight:null,trees:"true",treeView:plan ? editingView : null},true);
  };
  const update=(values:Partial<TreeInput>)=>save(trees.map((t,i)=>i===index ? {...t,...values} : t),index);
  const pick=(cell:number|undefined)=>{
    if (!action || !field) return;
    if (cell==null) { fail("Choose open ground on this lot."); return; }
    const pin=cellPin(field.frame,cell);
    if (action==="move") update(pin);
    else save([...trees,{...pin,...exampleSize}],trees.length);
  };
  const addExample=()=>{
    if (!field) return;
    const example=summerExample(field);
    if (!example) { fail("No open example location. Choose a point on the lot."); return; }
    save([{...cellPin(field.frame,example.cell),...exampleSize}],0,example.checked);
  };
  const nudge=(dx:number,dy:number)=>{
    if (!active || !field) return;
    const {cols,rows}=field.frame;
    const x=active.cell%cols+dx,y=Math.floor(active.cell/cols)+dy;
    if (x<0 || y<0 || x>=cols || y>=rows) { fail("Choose open ground on this lot."); return; }
    update(cellPin(field.frame,y*cols+x));
  };
  const begin=(task:"new"|"move")=>{fail("");place(task);focusMap();};
  const useHistory=()=>{
    stop();
    setTested(0);
    changeQuery({historicalHeights:historicalHeights ? null : "true"},true);
  };
  return {model,problem,canopy,open,view,setView,action:open ? action : undefined,selected:index,active,show,close,stop,begin,pick,
    update,nudge,useHistory,historicalHeights,addExample,tested,failure,
    remove:()=>save(trees.filter((_,i)=>i!==index),Math.max(0,index-1))};
}

export type Trial=ReturnType<typeof useTreeTrial>;

export default function TreeTrial({trial,report}:{trial:Trial;report:ScenarioReport}) {
  const {input}=report;
  const {canopy,active,selected,action,open}=trial;
  if (!canopy || input.scenario==="flood") return null;
  const trees=canopy.planted;
  if (!open) return <button type="button" className={styles.start} onClick={()=>trial.show()}>
    <TreeDeciduous size={18}/>{trees.length ? "Edit planting · "+trees.length : "Test new trees"}
    {trial.historicalHeights && <small>Historical heights</small>}
  </button>;
  const slider=(name:"heightM"|"diameterM"|"baseM",label:string,lo:number,hi:number)=>active &&
    <label className={styles.dimension}>{label}<input type="range" aria-label={label} min={lo} max={hi} step=".1"
      aria-valuetext={format(active[name],"m")} value={active[name]}
      onChange={e=>trial.update({[name]:e.currentTarget.valueAsNumber})}/>
      <b>{format(active[name],"m")}</b></label>;
  const matches=canopy.matches.length;
  return <div className={styles.editor} data-planting="">
    <div className={styles.tools}>
      <button type="button" onClick={trial.close}><ArrowLeft size={15}/>{input.scenario==="heat" ? "Time & season" : "Wind direction"}</button>
      {trees.length<maxTrees && !action && <button type="button" className="ex-btn ex-primary" onClick={()=>trial.begin("new")}>
        <MapPinPlus size={15}/>Add tree</button>}
      {action && <button type="button" className="ex-btn" onClick={trial.stop}>Cancel</button>}
    </div>
    {action && <p role="status">Tap open ground inside the lot. Trunks snap to {trial.model?.field?.frame.step} m grid cells.</p>}
    {trial.failure && !action && <p role="alert">{trial.failure}</p>}
    {!active && !action && <div className={styles.example}>
      <b>Keep existing trees and try a new crown</b>
      <p>Choose a point or try an 8 m tree with a 6 m crown. The example compares up to 50 locations for extra shade at 3 pm on 15 January.</p>
      <button className="ex-btn" type="button" onClick={trial.addExample}>Try summer example</button>
    </div>}
    {active && <>
      <div className={styles.pins} role="group" aria-label="Proposed trees">
        {trees.map((t,i)=><button key={t.cell} aria-label={"Tree "+(i+1)} aria-pressed={i===selected}
          onClick={()=>trial.show(i)}>{i+1}</button>)}
      </div>
      <div className={styles.tools}>
        <b>Tree {selected+1}</b>
        <button type="button" onClick={()=>trial.begin("move")} onKeyDown={e=>{
          const x=e.key==="ArrowLeft" ? -1 : e.key==="ArrowRight" ? 1 : 0;
          const y=e.key==="ArrowUp" ? -1 : e.key==="ArrowDown" ? 1 : 0;
          if (x || y) {e.preventDefault();trial.nudge(x,y);}
        }} title="Tap the map or use the arrow keys here"><Move size={15}/>Move</button>
        <button type="button" onClick={trial.remove}><X size={15}/>Remove</button>
      </div>
      {slider("heightM","Height",Math.max(1.5,active.baseM+.1),45)}
      {slider("diameterM","Crown width",2,30)}
      {slider("baseM","Crown base",0,active.heightM-.1)}
      <small>{trial.tested ? "Summer example from "+trial.tested+" locations. " : ""}
        {active.lat.toFixed(6)}, {active.lon.toFixed(6)} · Assumed dimensions</small>
    </>}
    {matches ? <label className={styles.history}>
      <input type="checkbox" checked={!!trial.historicalHeights} onChange={trial.useHistory}/>
      Use 2017–18 heights for {matches} matched {matches===1 ? "crown" : "crowns"}
    </label> : <small>No matched historical heights in this model.</small>}
    {report.canopy?.impact && <button type="button" onClick={()=>download(JSON.stringify(plantingGeoJson(report)),
      "addr-planting-"+input.scenario+"-"+report.uuid+".geojson","application/geo+json")}>
      <Download size={15}/>Planting GeoJSON</button>}
    <small>Exploratory only. This test does not check services, root space or planting restrictions.</small>
  </div>;
}
