import { useCallback, useEffect, useRef, useState } from "react";
import { ArrowUpRight, Download, Scan } from "lucide-react";
import type { Mark, SurveyMarks } from "@/lib/survey-marks";
import { ELEVATION_SOURCE } from "@/lib/elevation";
import type { Address } from "@/lib/geo-engine";
import { explorerLink } from "@/lib/explorer/street";
import { changeQuery, download } from "@/lib/explorer/display";
import styles from "./SurveyMarks.module.css";

export function markUfi(id:string|null) {
  return id && /^[1-9]\d{0,9}$/.test(id) ? Number(id) : undefined;
}

export function selectedMark(data:SurveyMarks, ufi?:number) {
  return data.marks.find(m=>m.ufi===ufi) ?? data.marks[0];
}

type Request = { ufi?:number; fit?:boolean };
export function useMapMarks(data?:SurveyMarks) {
  const [request,setRequest]=useState<Request>();
  const restoreMarks=useCallback((params:URLSearchParams,restore:boolean)=>{
    const enabled=params.get("surveyMarks")==="1";
    const ufi=restore ? markUfi(params.get("markUfi")) : undefined;
    setRequest(enabled ? {ufi} : undefined);
  },[]);
  const choose=useCallback((next?:Request)=>{
    changeQuery({surveyMarks:next ? "1" : null,markUfi:next?.ufi ? String(next.ufi) : null},true);
    setRequest(next);
  },[]);
  return {restoreMarks,request,choose,data};
}
export type MapMarks = ReturnType<typeof useMapMarks>;

export function method(m:Mark) {
  const techniques:Record<string,string>={
    "SPIRIT LEVELLING":"Spirit levelling","GPS":"GPS","UNKNOWN":"Method unknown","DERIVED FROM AUSGEOID":"AusGeoid model",
  };
  return techniques[m.heightTechnique] ?? m.heightTechnique;
}

export function heightLabel(m:Mark) {
  const name=m.heightClass;
  return name ? name[0].toUpperCase()+name.slice(1) : "Unclassified";
}

function MarkRecord({mark:m}: {mark:Mark}) {
  return <div className={styles.record} data-mark-record={m.ufi}>
    <dl>
      <div><dt>Mark height</dt><dd>{m.heightAhdM} m AHD</dd></div>
      <div><dt>Height class</dt><dd>{heightLabel(m)}</dd></div>
      <div><dt>Estimated ground</dt><dd>{m.terrainAhdM==null ? "Unavailable" : m.terrainAhdM.toFixed(2)+" m AHD"}</dd></div>
      <div><dt>Ground to mark</dt><dd>{m.groundToMarkM==null ? "Offset unknown" : (m.groundToMarkM>0 ? "+" : "")+m.groundToMarkM+" m"}</dd></div>
      <div><dt>Height method</dt><dd>{method(m)}</dd></div>
    </dl>
    <details>
      <summary>Survey record · {m.number}</summary>
      <dl>
        <div><dt><a href="https://landusevictoria.atlassian.net/wiki/spaces/LW/pages/3395059761/Details%2Bon%2Bsurvey%2Bmarks"
          target="_blank" rel="noopener noreferrer">SMES symbol</a></dt><dd>{m.smesSymbol ?? "Unknown"}</dd></div>
        <div><dt>Height published</dt><dd>{m.heightDate ?? "Unknown"}</dd></div>
        <div><dt>Height source</dt><dd>{m.heightSource ?? "Unknown"}</dd></div>
        <div><dt>Vertical order</dt><dd>{m.heightOrder ?? "Unknown"}</dd></div>
        <div><dt>Vertical uncertainty</dt><dd>{m.verticalUncertaintyM==null ? "Unknown" : m.verticalUncertaintyM+" m"}</dd></div>
        <div><dt>Horizontal uncertainty</dt><dd>{m.horizontalUncertaintyM} m</dd></div>
        <div><dt>Position published</dt><dd>{m.positionDate}</dd></div>
        <div><dt>MGA2020 zone 55</dt><dd>{m.eastingM} E<br/>{m.northingM} N</dd></div>
        <div><dt>Mark ID</dt><dd>{m.markId}</dd></div>
        <div><dt>UFI</dt><dd>{m.ufi}</dd></div>
      </dl>
    </details>
  </div>;
}

function MarkList({data,address,requested,select,mapUrl}:{
  data:SurveyMarks; address:Address; requested?:number; select:(ufi:number)=>void; mapUrl?:string;
}) {
  const {marks}=data;
  if (!marks.length) return <p role="status">No qualifying marks within {data.radiusM} m of this pin in the installed survey.</p>;
  const mark=selectedMark(data,requested);
  const exportData=()=>download(JSON.stringify({
    pin:{uuid:address.uuid,lon:address.lon,lat:address.lat},coordinates:"GDA2020 · MGA2020 zone 55",...data,
  },null,2),`addr-${address.id}-survey-marks.json`,"application/json");
  return <>
    <p>Distances are from the pin. Mark heights can differ from ground level.</p>
    <div className={styles.list} role="group" aria-label="Nearby survey marks">
      {marks.map(m=><button type="button" key={m.ufi} onClick={()=>select(m.ufi)}
        data-mark-choice={m.ufi} aria-pressed={m===mark}>
        <span>{m.name}<small>{m.heightAhdM} m AHD · {heightLabel(m)}</small></span>
        <span>{m.distanceM.toFixed(1)} m</span>
      </button>)}
    </div>
    {!!requested && requested!==mark.ufi && <p role="status">The linked mark is unavailable. Showing the nearest instead.</p>}
    <MarkRecord key={mark.ufi} mark={mark}/>
    <div className={styles.tools}>
      {mapUrl ? <>
        <button type="button" className={styles.jump} onClick={event=>{
          const plan=event.currentTarget.closest(".ex-board")?.querySelector<HTMLElement>(".ex-plan");
          plan?.scrollIntoView({block:"center"});
          plan?.focus({preventScroll:true});
        }}>View plan</button>
        <a href={mapUrl+"&surveyMarks=1&markUfi="+mark.ufi}>Show on map <ArrowUpRight size={15}/></a>
      </> : <a href={explorerLink(address,"elevation")+"&markUfi="+mark.ufi}>Show on plan <ArrowUpRight size={15}/></a>}
      <button type="button" onClick={exportData}><Download size={14}/> Save {marks.length===1 ? "mark" : "marks"}</button>
    </div>
    <p><a href={data.source} target="_blank" rel="noopener noreferrer">Vicmap Position</a>
      {marks.some(m=>m.terrainAhdM!=null) && <> · <a href={ELEVATION_SOURCE} target="_blank" rel="noopener noreferrer">
        Vicmap Elevation</a> (1970s–80s)</>} © State of Victoria ·{" "}
      <a href={data.licence} target="_blank" rel="noopener noreferrer">CC BY 4.0</a> · Retrieved {data.fetched.slice(0,10)}</p>
  </>;
}

export function MapSurveyMarks({control,address,expanded}:{control:MapMarks;address:Address;expanded?:boolean}) {
  const {request,choose,data}=control;
  const panel=useRef<HTMLElement>(null);
  useEffect(()=>{
    if (!expanded || !request?.ufi || !matchMedia("(max-width: 760px)").matches) return;
    panel.current?.querySelector("[data-mark-record]")?.scrollIntoView({block:"nearest",behavior:"instant"});
  },[expanded,request]);
  if (!request && !data) return null;
  return <section ref={panel} className={styles.panel} aria-label="Survey control">
    <div className={styles.toggle}>
      <label><input type="checkbox" checked={!!request} onChange={()=>choose(request ? undefined : {})}/>
        Survey marks{data && <span> · {data.marks.length} within {data.radiusM} m</span>}</label>
      {request && !!data?.marks.length && <button type="button" onClick={()=>choose({fit:true})}><Scan size={14}/> Fit all</button>}
    </div>
    {request && (data ? <MarkList key={address.uuid} address={address} data={data} requested={request.ufi} select={ufi=>choose({ufi})}/>
      : <p role="status">Survey marks are unavailable for this address.</p>)}
  </section>;
}

export function ProfileSurveyMarks({data,address,mapUrl,ufi}:{data:SurveyMarks;address:Address;mapUrl:string;ufi?:number}) {
  const select=(next?:number)=>changeQuery({markUfi:next ? String(next) : null},true);
  return <details className={styles.panel} open={data.marks.length ? !!ufi : undefined} onToggle={event=>{
    if (data.marks.length && event.currentTarget.open!==!!ufi) select(event.currentTarget.open ? data.marks[0].ufi : undefined);
  }}>
    <summary>Survey marks · {data.marks.length} within {data.radiusM} m</summary>
    <MarkList key={address.uuid} data={data} address={address} requested={ufi} select={select} mapUrl={mapUrl}/>
  </details>;
}
