"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { ArrowUpRight, Building2, Cable, CalendarPlus, Check, ChevronRight, CloudRain, Droplets, Fence, Flag, Gauge, History,
  House, LandPlot, Leaf, ListChecks, Map, Mountain, PanelTop, RefreshCw, Route, Search, Shapes, Sun, Trees,
  Waves, Wind, X } from "lucide-react";
import { hasGap, indexChecks } from "../../../lib/records/coverage";
import { apiError } from "../../../lib/annotations/api";
import { downloadJson } from "../../../lib/annotations/drafts";
import { addressParts, mapLink } from "../../../lib/explorer/display";
import { propertyDrafts, saveCheck, shownStatus, statusLabel, tagValue } from "../../../lib/records/checks";
import { recordQuery, sourceMatches } from "../../../lib/records/client";
import { checkId, formatReading, type FieldCheck, type PropertyRecord, type Reading } from "../../../lib/records/types";
import CompareSources from "./CompareSources";
import CheckEditor from "./CheckEditor";
import CheckHistory from "./CheckHistory";
import { useAccess } from "../Teams";
import VisitPlanner from "./VisitPlanner";

const icons:Record<string,typeof House> = {land:LandPlot,buildings:Building2,roofs:House,objects:Shapes,trees:Trees,
  ground:Leaf,street:Route,elevation:Mountain,survey:Gauge,planning:Fence,flood:Waves,runoff:Droplets,utilities:Cable,
  heat:Sun,wind:Wind,rain:CloudRain,imagery:History};
const filters = [["all","All fields"],["gaps","No value yet"],["missing","Missing source"],["unchecked","Unchecked"],["unreviewed","Planned"],["closed","Closed"],["in_review","In review"],["sent_back","Sent back"],
  ["flag","Flagged"],["approved","Approved"],["rejected","Rejected"],["stale","Source changed"]];
type Props = {
  record:PropertyRecord; initialChecks:FieldCheck[]; selectedKey?:string; selectedId?:string;
  live:boolean; blocked:boolean; reload:()=>void; onDirty:(value:boolean)=>void; onBusy:(value:boolean)=>void;
};

export default function AddressBook({record,initialChecks,selectedKey,selectedId,live,blocked,reload,onDirty,onBusy}:Props) {
  const access=useAccess();
  const {address,dimensions,readings} = record;
  const [checks,setChecks] = useState(initialChecks);
  const {current,outdated,conflicts} = useMemo(()=>indexChecks(record,checks),[record,checks]);
  const linked = initialChecks.find(c => c.id === selectedId);
  const initial = readings.find(f => f.key === (linked?.source.key || selectedKey));
  const [olderDraft] = useState(()=>selectedId && (!initial || checkId(initial)!==selectedId) ?
    propertyDrafts().find(d=>d.item.id===selectedId && d.item.source.uuid===address.uuid) : undefined);
  const [start] = useState(()=>{
    const params = new URLSearchParams(live && !blocked ? window.location.search : "");
    const gaps = params.get("gaps");
    if (gaps && (gaps==="all" || dimensions.some(d=>d.id===gaps))) {
      const first = readings.find(r=>(gaps==="all" || gaps===r.dimension) && hasGap(r,current));
      return {filter:"gaps",dimension:gaps,reading:initial || first};
    }
    if (params.has("planned")) {
      const first = readings.find(r=>{
        const item = current.get(checkId(r));
        return item?.status==="unreviewed" && !item.tags.includes("closed");
      });
      return {filter:"unreviewed",dimension:"all",reading:initial || first};
    }
    return {filter:"all",dimension:initial?.dimension || "all",reading:initial};
  });
  const [selected,setSelected] = useState(()=>start.reading?.key || (readings.find(r => r.key === "roof.height") ?? readings[0])?.key);
  const [dimension,setDimension] = useState(start.dimension);
  const [query,setQuery] = useState("");
  const [filter,setFilter] = useState(start.filter);
  const showLink=live && !!record.identity && record.identity.state!=="single";
  const [comparing,setComparing]=useState(()=>showLink && new URLSearchParams(window.location.search).get("compare")==="1");
  const [visiting,setVisiting] = useState(false);
  const [planRevision,setPlanRevision] = useState(0);
  const [dirty,setDirty] = useState(false);
  const [busy,setBusy] = useState(false);
  const [drawer,setDrawer] = useState(!!initial);
  const [archive,setArchive] = useState<FieldCheck | undefined>(linked && !initial ? linked : undefined);
  const [versionNotice,setVersionNotice] = useState("");
  const table = useRef<HTMLDivElement>(null);
  const returnFocus = useRef<HTMLButtonElement>(null);
  const names = useMemo(() => new globalThis.Map(dimensions.map(d => [d.id,d.name])),[dimensions]);
  const changed = new Set(outdated.map(c => c.source.key));
  const counts = (rows:Reading[]) => rows.reduce((n,r) => n + Number(current.get(checkId(r))?.status === "approved"),0);
  const title = addressParts(address.name);
  const visible = readings.filter(r => {
    if (dimension !== "all" && r.dimension !== dimension) return false;
    const check = current.get(checkId(r));
    if (filter==="gaps") return hasGap(r,current) && sourceMatches(r,query);
    if (filter === "missing" ? r.original != null : filter === "unchecked" ? !!check : filter === "stale" ? !changed.has(r.key) :
      filter === "closed" ? !check?.tags.includes("closed") :
      filter === "unreviewed" ? check?.status !== "unreviewed" || check.tags.includes("closed") :
      filter === "flag" ? check?.metadata.action !== "flag" : filter !== "all" && shownStatus(check) !== filter) return false;
    return sourceMatches(r,query);
  });
  const field = readings.find(r => r.key === selected);
  const saved = field && current.get(checkId(field));
  const previous = outdated.filter(c => c.source.key === selected);
  const approved = counts(readings);
  const inReview = readings.filter(r => shownStatus(current.get(checkId(r))) === "in_review").length;
  useEffect(() => { onDirty(dirty); return () => onDirty(false); },[dirty,onDirty]);
  useEffect(() => { onBusy(busy); return () => onBusy(false); },[busy,onBusy]);
  useEffect(() => {
    if (!live || !selected) return;
    if (linked && !initial && !drawer) return;
    const path = recordQuery(address.uuid,drawer ? selected : undefined) + (comparing ? "&compare=1" : "") +
      (filter==="unreviewed" && dimension==="all" ? "&planned=1" : filter==="gaps" ? "&gaps="+encodeURIComponent(dimension) : "");
    window.history.replaceState(window.history.state,"",path);
  },[live,selected,address.uuid,drawer,linked,initial,filter,dimension,comparing]);

  useEffect(() => {
    if (!initial) return;
    table.current?.querySelector('[aria-current="true"]')?.scrollIntoView({block:"nearest"});
  },[initial]);
  useEffect(() => {
    if (!drawer) return;
    const close = (event: KeyboardEvent) => {
      if (event.key === "Escape" && !busy && !document.querySelector("dialog[open]")) {
        setDrawer(false);returnFocus.current?.focus();
      }
    };
    window.addEventListener("keydown",close);
    return () => window.removeEventListener("keydown",close);
  },[busy,drawer]);
  const canLeave = () => !busy && (!dirty || window.confirm("Switch fields? Edits without a saved local copy will be lost."));
  function choose(key:string, reveal=true) {
    if (key !== selected && !canLeave()) return false;
    if (key !== selected) {setVersionNotice("");setDirty(false);}
    setSelected(key);setDrawer(reveal);
    return true;
  }
  function changeGroup(id:string) {
    const next = readings.find(r => r.dimension === id || id === "all");
    if (next && !choose(next.key,false)) return;
    setDimension(id);setQuery("");setFilter("all");
    table.current?.scrollTo(0,0);
  }
  function update(saved:FieldCheck) {
    setChecks(before => [saved,...before.filter(c => c.id !== saved.id)]);
    setVersionNotice("");
  }
  const close = () => {setDrawer(false);returnFocus.current?.focus();};
  const groups = [{id:"all",name:"All dimensions",total:readings.length},...dimensions];
  const currentIndex = visible.findIndex(r => r.key === selected);
  const nextField = currentIndex>=0 || filter==="unreviewed" || filter==="gaps" ? visible[currentIndex+1] : undefined;
  const plansComplete = filter==="unreviewed" && dimension==="all" && !query.trim();
  return <>
    <section className="pr-address">
      <div className="pr-name"><h1>{title.street}</h1><p>{title.place}{!live && " · Imported snapshot"}</p>
        {showLink && <button className="pq-link" disabled={busy} onClick={()=>setComparing(true)}>
          {record.identity?.peer ? "Compare sources" : "Check address match"} <ChevronRight size={12}/></button>}</div>
      <div className="pr-totals"><div><strong>{dimensions.length}</strong> {dimensions.length===1 ? "dimension" : "dimensions"}</div>
        {blocked ? <div>Source only</div> : <><div><strong>{approved} / {readings.length}</strong> approved</div>
          <div><strong>{inReview}</strong> in review</div></>}
      </div>
      <div className="pr-actions">
        <button className="fw-button fw-primary" disabled={!access.edit || blocked || busy || dirty} title={dirty ? "Save or discard the current draft first" : "Plan checks across dimensions"}
          onClick={()=>setVisiting(true)}><CalendarPlus size={15}/>Plan visit</button>
        {live && <><a href={mapLink({address})} className="fw-button"><Map size={15}/>Map</a>
          <a className="fw-button" href={`/explore?address=${address.id}&addressUuid=${encodeURIComponent(address.uuid)}`}>
            Explore<ArrowUpRight size={15}/></a>
          <button className="fw-icon-button" aria-label="Reload source and checks" title="Reload source and checks" disabled={busy}
            onClick={() => {if (canLeave()) reload();}}><RefreshCw size={16}/></button></>}
      </div>
    </section>
    {(!live || record.fieldwork !== "connected") && <p className="pr-warning">{!live ?
      "Snapshot view. Open a new record from addr before rechecking a source." :
      "The addr review reader is "+record.fieldwork+". Checks saved in Fieldwork will be visible here."}</p>}
    {versionNotice && <p className="pr-warning" role="alert">{versionNotice}</p>}
    {olderDraft && (!initial || selected === initial.key) && <div className="pr-warning" role="alert">
      The draft for {olderDraft.item.source.label} uses an earlier source. It hasn’t been applied.
      <button className="fw-text-button" onClick={()=>downloadJson(olderDraft.item,olderDraft.item.id+"-draft.json")}>Download earlier draft</button>
    </div>}
    {field && conflicts.has(checkId(field)) && <p className="pr-warning" role="alert">
      The saved check has the same ID but different source data. Verify this record before editing this field.</p>}
    <div className="pr-layout" data-drawer={drawer}>
      <nav className="pr-dimensions" aria-label="Data dimensions">
        <div className="pr-heading">Dimensions <span>{blocked ? "Fields" : "Approved"}</span></div>
        {groups.map(({id,name,total}) => {
          const Icon = id === "all" ? ListChecks : icons[id] || PanelTop;
          const n = id === "all" ? approved : counts(readings.filter(f => f.dimension === id));
          return <button key={id} disabled={busy} aria-pressed={dimension === id} onClick={() => changeGroup(id)}>
            <Icon size={16}/>{name}<small>{!blocked && n+"/"}{total}</small>
          </button>;
        })}
        <div className="pr-source-meta"><strong>Source version</strong><code>{record.version.slice(0,12)}</code>
          <details><summary>Coverage & credits</summary>{record.notes.map((note,i) => <p key={i}>{note}</p>)}<p>{record.attribution}</p></details>
        </div>
      </nav>
      <section className="pr-table-wrap" aria-label="Property readings">
        <div className="pr-table-head">
          <select aria-label="Choose dimension" className="pr-mobile-dimension" value={dimension} onChange={e=>changeGroup(e.target.value)} disabled={busy}>
            {groups.map(g => <option key={g.id} value={g.id}>{g.name} ({g.total})</option>)}
          </select>
          <div className="pr-table-title"><h2>{names.get(dimension) || "Property fields"}</h2><span>{visible.length} {visible.length===1 ? "field" : "fields"}</span></div>
          <div className="pr-tools">
            <label className="pr-input"><Search size={15}/><input type="search" value={query} placeholder="Find a field or feature"
              aria-label="Find a field or feature" onChange={e => {setQuery(e.target.value);table.current?.scrollTo(0,0);}}/></label>
            <select aria-label="Filter field status" value={filter} onChange={e=>{setFilter(e.target.value);table.current?.scrollTo(0,0);}}>
              {filters.map(([k,v]) => <option key={k} value={k} disabled={blocked && !["all","missing"].includes(k)}>{v}</option>)}</select>
          </div>
          {outdated.length>0 && <details className="pr-stale"><summary>{outdated.length} earlier {outdated.length === 1 ? "check" : "checks"} · source changed</summary>
            {outdated.map(c => <button key={c.id} className="fw-button" onClick={() => setArchive(c)}>{c.source.subject} · {c.source.label} · {c.metadata.observedOn}</button>)}</details>}
          <div className="pr-row pr-heading"><span>Field</span><span>Source</span><span>Observation</span><span>Review</span></div>
        </div>
        <div className="pr-table" ref={table}>
          {!visible.length && <div className="pr-empty">{plansComplete ? <><ListChecks size={24}/>
            <h3>No open plans at this address</h3>
            {!!inReview && <button className="fw-button" onClick={()=>{
              const next = readings.find(r=>shownStatus(current.get(checkId(r)))==="in_review");
              if (next && choose(next.key)) {setFilter("in_review");setQuery("");}
            }}>Review {inReview} {inReview===1 ? "check" : "checks"}</button>}
          </> : <><Search size={21}/><h3>No matching fields</h3></>}
            <button className="fw-button" onClick={() => { setFilter("all");setQuery(""); }}>{plansComplete ? "Show all fields" : "Clear filters"}</button></div>}
          {visible.map(r => {
            const item = current.get(checkId(r));
            const flag = item?.metadata.action === "flag";
            const observation = item?.metadata.action === "plan" ? (item.metadata.closed ? null : tagValue(item,"owner") || tagValue(item,"due")) : flag ? <span className="pr-flag"><Flag size={12}/>Flagged</span> : item ? formatReading(r,item.metadata.value) :
              changed.has(r.key) ? <span className="pr-flag">Recheck</span> : null;
            return <button key={r.key} type="button" className="pr-row" aria-current={r.key === selected} data-field={r.key} disabled={busy}
              onClick={e => {returnFocus.current=e.currentTarget;choose(r.key);}}>
              <span><strong>{r.label}</strong><small>{r.subject}{dimension === "all" && " · "+names.get(r.dimension)}</small></span>
              <span className={r.original == null ? "pr-muted" : ""} title={r.original}>{r.original != null ? formatReading(r) : "Missing"}
                {observation && <small className="pr-mobile-value">→ {observation}</small>}</span>
              <span>{observation ?? "—"}</span>
              <span className="pr-status" data-status={shownStatus(item)}>{item?.status === "approved" && <Check size={12}/>}{blocked ? "Unknown" : conflicts.has(checkId(r)) ? "Mismatch" : statusLabel(item?.status,item?.tags)}</span>
              <ChevronRight size={15}/>
            </button>;
          })}
        </div>
      </section>
      <aside className="pr-inspector" aria-label="Review reading">
        <button className="pr-close fw-icon-button" aria-label="Close check" onClick={close}><X size={19}/></button>
        {field && <CheckEditor key={field.version+":"+planRevision} {...{record,field,saved,previous,live}} blocked={blocked || conflicts.has(checkId(field))} dimension={names.get(field.dimension) ?? field.dimension}
          onBusy={setBusy} onDirty={setDirty} onSave={update} reload={() => {
            if (live) window.history.replaceState(window.history.state,"",recordQuery(address.uuid,field.key));
            reload();
          }}
          onSelect={reading => {
            if (!choose(reading.key)) return;
            setDimension(reading.dimension);setQuery("");setFilter("all");
            requestAnimationFrame(()=>table.current?.querySelector('[aria-current="true"]')?.scrollIntoView({block:"nearest"}));
          }}
          onPrevious={currentIndex > 0 ? () => choose(visible[currentIndex-1].key) : undefined}
          onNext={nextField ? () => choose(nextField.key) : undefined}
          onArchive={setArchive} onStale={setVersionNotice}/>}
      </aside>
    </div>
    {comparing && showLink && <CompareSources record={record} selected={selected} blocked={blocked}
      close={()=>setComparing(false)} pick={key=>{
        const row=readings.find(r=>r.key===key);
        if (row && choose(key)) {setComparing(false);setDimension(row.dimension);setFilter("all");setQuery("");}
      }}/>}
    {visiting && <VisitPlanner record={record} live={live} checks={checks} gaps={filter==="gaps" ? dimension : undefined} save={check=>{
      update(check);
      if (check.source.key===selected) setPlanRevision(n=>n+1);
    }} close={firstKey=>{
      setVisiting(false);
      if (!firstKey) return;
      setFilter("unreviewed");setQuery("");setDimension("all");choose(firstKey);
      table.current?.scrollTo(0,0);
    }}/>}
    {archive && <Archive item={archive} saved={check=>{update(check);setArchive(check);}} close={() => setArchive(undefined)} current={readings.find(r=>r.key===archive.source.key)}
      select={key => {setArchive(undefined);choose(key);}}/>}
  </>;
}

function Archive({item,close,current,select,saved}:{item:FieldCheck;saved:(check:FieldCheck)=>void;close:()=>void;current?:Reading;select:(key:string)=>void}) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {const d=dialog.current;d?.showModal();return () => d?.close();},[]);
  const [busy,setBusy]=useState(false);
  const [message,setMessage]=useState("");
  const {review}=useAccess();
  async function rollback() {
    if (!item.metadata.application || busy) return;
    setBusy(true);
    try {
      const receipt=await saveCheck({...item,metadata:{...item.metadata,application:undefined}},"approved");
      saved(receipt);
      setMessage("Rolled back. The approved observation is still available.");
    } catch (error) {setMessage(apiError(error));}
    finally {setBusy(false);}
  }
  return <dialog ref={dialog} className="fw-dialog pr-archive" onCancel={e=>{e.preventDefault();if (!busy) close();}}>
    <div className="pr-table-title"><h2>Earlier source</h2><button className="fw-icon-button" onClick={close} disabled={busy} aria-label="Close"><X size={16}/></button></div>
    <p>{item.title}</p><p>{item.metadata.observedOn} · {statusLabel(item.status,item.tags)} · {formatReading(item.source)} → {
      item.metadata.action === "plan" ? "Assignment" : item.metadata.action === "flag" ? "Flagged" : formatReading(item.source,item.metadata.value)}</p>
    <p>{item.metadata.brief || item.metadata.evidence}</p><p>{item.notes}</p>
    {review && item.metadata.application && <div className="pr-warning">
      <p>The correction is suspended while the source differs. Roll back to prevent it taking effect if this source returns.</p>
      <button className="fw-button" disabled={busy} onClick={()=>void rollback()}>
        {item.metadata.application.peerUuid ? "Roll back both sources" : "Roll back correction"}</button>
    </div>}
    {message && <p role="status">{message}</p>}
    <CheckHistory key={item.revision} item={item}/>
    <div className="pr-actions"><button className="fw-button" onClick={() => downloadJson(item,item.id+".json")}>Download earlier check</button>
      {current ? <button className="fw-button fw-primary" disabled={busy} onClick={() => select(current.key)}>Check current source</button> : <p>Field no longer present.</p>}</div>
  </dialog>;
}
