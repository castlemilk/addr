import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { X } from "lucide-react";
import AnnotationCanvas from "../annotations/AnnotationCanvas";
import type { Geometry, Item, Tool } from "@/lib/annotations/model";
import { checkPlan, nearestReference, readObservation, writeObservation, type observationReference } from "@/lib/design/observations";
import { drawScene } from "@/lib/design/render";
import { isCommunity, recordKey, utilityColour } from "@/lib/design/layers";
import type { XY } from "@/lib/design/geometry";
import type { CheckProps } from "./ObservationAction";
import "../annotations/annotations.css";
import styles from "./observation.module.css";

type Props = CheckProps & {reference:ReturnType<typeof observationReference>;close:()=>void};
const label = {id:"mark",projectId:"local",revision:1,name:"Observation",color:"#b33820"};
const noop = ()=>{};
const metres = (n:number)=>n>0 && n<.05 ? "<0.1 m" : n.toFixed(1)+" m";

// Reuse the same plan and camera as Site design. Only the selected source
// is visible. Its image lives in memory and is never persisted or uploaded.
function preview({scene,target,points,shadow,reference}:Props, saved?:XY) {
  const plan = checkPlan(scene,reference.paths,saved);
  const {camera} = plan;
  const record = "record" in target ? target.record : undefined;
  const canvas = document.createElement("canvas");
  drawScene(canvas,{
    scene,camera,records:record ? [record] : [],selected:record && recordKey(record),
    panel:record ? "services" : "rain",hidden:["study","planning","trees","roof","contours"],
    nearby:true,roofs:[],crowns:[],footprint:record ? [] : points,invalid:false,
    outlet:"outlet" in target ? target.outlet : undefined,
    height:shadow.sun.heightM,contacts:[],shadow,
  });
  const ctx = canvas.getContext("2d");
  if (ctx) {
    ctx.globalCompositeOperation = "destination-over";
    ctx.fillStyle = "#f1f6f3";
    ctx.fillRect(0,0,canvas.width,canvas.height);
  }
  return {...plan,source:{...camera.size,url:canvas.toDataURL()}};
}

export default function SiteObservation(props:Props) {
  const {target,reference,scene,street,close} = props;
  const dialog = useRef<HTMLDialogElement>(null);
  const [initial] = useState(()=>readObservation(reference.key));
  const previous = initial.value;
  const [plan] = useState(()=>preview(props,previous?.point));
  const [placed,setPlaced] = useState(previous?.point);
  // Preserve the untouched axis at its original precision. Decimal entry is
  // useful when the observer already has a WGS84 position from the field.
  const [typed,setTyped] = useState<Partial<Record<0|1,string>>>({});
  const coordinate = (axis:0|1) => typed[axis] ?? placed?.[axis].toFixed(7) ?? "";
  const value = (axis:0|1)=>typed[axis]===undefined ? placed?.[axis]??NaN : typed[axis].trim() ? Number(typed[axis]) : NaN;
  const entering = typed[0]!==undefined || typed[1]!==undefined;
  const candidate:XY = [value(0),value(1)];
  const onPlan = candidate.every(Number.isFinite) && plan.imagePoint(candidate).every(n=>n>=0 && n<=1);
  const point = entering ? onPlan ? candidate : undefined : placed;
  const [note,setNote] = useState(previous?.note??"");
  const [tool,setTool] = useState<Tool>(previous ? "select" : "point");
  const [selected,select] = useState<string|null>(previous ? label.id : null);
  const [pending,setPending] = useState(false);
  const [error,setError] = useState("");
  const dirty = entering || placed!==previous?.point || note!==(previous?.note??"");
  const stale = previous && previous.basis!==reference.basis;
  const nearest = point && nearestReference(scene.frame.local(point),reference.paths);
  const distance = nearest?.distanceM;
  const anchor = nearest?.position ?? (reference.paths.length===1 && reference.paths[0].length===1 ? reference.paths[0][0] : undefined);
  const service = "record" in target;
  const record = service && target.record;
  const community = record && isCommunity(record);
  const color = record ? utilityColour(record) : "#073e60";
  const referenceLabel = record ? record.paths.some(p=>p.type==="LineString") ? "mapped line" : "mapped point" : "proposed outlet";
  const item:Item = {
    id:"site",projectId:label.projectId,revision:1,status:"unreviewed",title:street,
    adapter:"image",source:plan.source,tags:[],notes:"",metadata:{},
    annotations:point ? [{id:label.id,labelId:label.id,geometry:{type:"Point",coordinates:plan.imagePoint(point)}}] : [],
  };
  const canSave = point && distance!=null && !pending && !initial.error && (dirty || stale);
  useEffect(()=>{
    const el = dialog.current!;
    el.showModal();
    return ()=>el.close();
  },[]);
  function mark(geometry:Geometry) {
    if (geometry.type!=="Point" || !geometry.coordinates.every(n=>Number.isFinite(n) && n>=0 && n<=1)) return false;
    setPlaced(plan.worldPoint(geometry.coordinates));
    setTyped({});
    select(label.id);
  }
  function save(remove=false) {
    if (initial.raw===undefined || initial.error) return;
    if (remove && !window.confirm("Remove this observation from this browser?")) return;
    const observation = !remove && point && distance!=null ?
      {point,note:note.trim(),distanceM:distance,savedAt:new Date().toISOString(),basis:reference.basis} : undefined;
    if (!remove && (!observation || !canSave)) return;
    const issue = writeObservation(reference.key,initial.raw,observation);
    if (issue) setError(issue);
    else close();
  }
  function cancel() {
    if (!dirty || window.confirm("Discard the unsaved changes to this observation?")) close();
  }
  return createPortal(<dialog className={styles.dialog} ref={dialog} aria-labelledby="observation-title"
    onCancel={e=>{e.preventDefault();cancel();}}
    onKeyDown={e=>{if ((e.ctrlKey || e.metaKey) && e.key==="s") {e.preventDefault();save();}}}>
    <header>
      <div><p>Fieldwork · Site observation</p><h2 id="observation-title">{street}</h2></div>
      <button onClick={cancel} aria-label="Close observation"><X size={20}/></button>
    </header>
    <div className={styles.content}>
      <section className={"fw-app "+styles.editor} aria-label="Local site plan">
        <AnnotationCanvas item={item} labels={[label]} selectedId={selected} activeLabelId={label.id}
          imageGuide={anchor && {target:plan.imagePoint(scene.frame.world(anchor)),from:point && plan.imagePoint(point),color}}
          showPointEditor={false} showAnnotationLabels={false}
          tool={tool} disabled={false} onToolChange={setTool} onSelect={select} allowedTools={["select","pan","point"]}
          onAdd={mark} onUpdate={(_,geometry)=>mark(geometry)} onPendingChange={setPending}
          onCrop={noop} onMapView={noop}/>
      </section>
      <div className={styles.notes}>
        <div>
          <h3><i style={{background:color}}/>{record ? record.label : "Proposed roof outlet"}</h3>
          {record ? <p>{record.provider} · {record.sourceId}</p> :
            <p>The blue dot is the position in your sketch.</p>}
          {service && !community && <p>{target.source.credit}</p>}
          {community && <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noreferrer">© OpenStreetMap contributors</a>}
        </div>
        <div className={styles.result} aria-live="polite">
          {point && distance!=null ? <>
            <strong>{metres(distance)}</strong> from the {referenceLabel}
          </> : <b>Tap the plan or enter the observed position.</b>}
          <p>North is up. Distances are approximate and horizontal. A match cannot establish depth or a connection.</p>
        </div>
        {stale && <p role="status" className={styles.warning}>The {referenceLabel} changed. The previous distance was {metres(previous.distanceM)}. Compare the point before saving again.</p>}
        <fieldset>
          <legend>Observed position · WGS84</legend>
          <div className={styles.coordinates}>
            {([1,0] as const).map(axis=><label key={axis}>{axis===1 ? "Latitude" : "Longitude"}
              <input type="text" value={coordinate(axis)} autoComplete="off" spellCheck={false}
                placeholder={axis===1 ? "−37.…" : "145.…"} aria-invalid={entering && !onPlan}
                onChange={e=>{
                  const change = e.target.value.replace("−","-");
                  setTyped(old=>({...old,[axis]:change}));
                  select(label.id);
                }}/>
            </label>)}
          </div>
          {entering && !onPlan && <p role="alert" className={styles.warning}>Use latitude and longitude in decimal degrees inside the displayed plan.</p>}
        </fieldset>
        <label>Field note
          <textarea value={note} rows={3} maxLength={1200} placeholder="What did you see at this point?"
            onChange={e=>setNote(e.currentTarget.value)}/>
        </label>
        <p>One observation per reference on this browser. Saving updates only this local note and point. Site evidence, calculations and reviews stay unchanged.</p>
        {(error || initial.error) && <p className={styles.warning} role="alert">{error || initial.error}</p>}
        <div className={styles.actions}>
          <button className={styles.primary} disabled={!canSave} onClick={()=>save()}>Save observation</button>
          {dirty && <button onClick={()=>{
            setPlaced(previous?.point);setTyped({});setNote(previous?.note??"");setError("");
            select(previous ? label.id : null);setTool(previous ? "select" : "point");
          }}>Reset changes</button>}
        </div>
        {previous && <div className={styles.saved}>
          <p>Saved {new Date(previous.savedAt).toLocaleString("en-AU",{dateStyle:"medium",timeStyle:"short"})}</p>
          <button onClick={()=>save(true)}>Remove observation</button>
        </div>}
      </div>
    </div>
  </dialog>,document.body);
}
