import { useCallback, useMemo, useState } from "react";
import Link from "next/link";
import { ArrowRight, Focus, Scan } from "lucide-react";
import { hydroColours, hydroGroups, inspectHydro, visibleWater, waterDistance, waterLabel, type HydroView } from "@/lib/design/hydro-view";
import type { Design } from "@/lib/design/types";
import { changeQuery, format } from "@/lib/explorer/display";
import { propertyPath } from "@/lib/property-links";
import { selectedAddress, useEvidence } from "@/lib/sites/client";
import { sitePin, type Assessment } from "@/lib/sites/types";

export function mapWaterOptions(params:URLSearchParams,restore:boolean) {
  return {
    hydroLayers:params.get("hydroLayers"),
    maxHydroDistanceM:params.get("maxHydroDistanceM"),
    hydroVersion:params.get("hydroVersion"),
    hydroUfi:restore && params.has("hydroLayers") ? params.get("hydroUfi") : null,
  };
}
type Options=ReturnType<typeof mapWaterOptions>;

export function useMapWater(assessment?:Assessment) {
  const [options,setOptions]=useState<Options>();
  const [fit,requestFit]=useState(0);
  const open=options?.hydroLayers!=null;
  const version=options?.hydroVersion;
  const distance=options?.maxHydroDistanceM;
  const params=new URLSearchParams({waterContext:"hydro"});
  if (assessment) params.set("snapshot",assessment.release.version);
  if (version!=null) params.set("hydroVersion",version);
  const result=useEvidence<Design>(open && assessment ? propertyPath("design",assessment.uuid)+"?"+params : undefined);
  const view=useMemo(()=>{
    const data=result.data;
    const water=data?.water;
    if (!data?.hydroVersion || !water?.available || !assessment || !options ||
      data.uuid!==assessment.uuid || data.snapshot!==assessment.release.version ||
      data.sitePfi!==assessment.site.addresses[0].id ||
      water.addressId!==sitePin(assessment.site,assessment.uuid)?.id) return;
    const max=Number(distance??water.radiusM);
    if (distance?.trim()==="" || !(max>=0 && max<=water.radiusM)) return;
    const layers=hydroGroups(water.sources.map(s=>s.layer),options.hydroLayers);
    if (!layers || (version!=null && version!==data.hydroVersion)) return;
    const current:HydroView={version:data.hydroVersion,water,layers,distance:max};
    const rows=visibleWater(current);
    const nearby=water.nearby.filter(r=>r.distanceM<=max);
    const selected=rows.find(r=>r.vicmap && String(r.vicmap.ufi)===options.hydroUfi);
    return {...current,selected,nearby,rows};
  },[result.data,assessment,distance,options,version]);

  const update=useCallback((next:Options,loadedVersion?:string)=>{
    // Pin a copied URL to the returned data without fetching that same
    // response again on the first local visibility change.
    changeQuery({...next,hydroVersion:loadedVersion??next.hydroVersion},true);
    setOptions(next);
  },[]);
  const select=useCallback((ufi?:string)=>{
    if (!options || !view)return;
    update({...options,hydroUfi:ufi || null},view.version);
  },[options,view,update]);
  function show(layers:string[]|null) {
    const keep=view?.selected && (layers?.includes("all") || layers?.includes(view.selected.layer));
    update({hydroLayers:layers ? layers.join(",")||"none" : null,
      maxHydroDistanceM:layers ? distance??null : null,hydroVersion:layers ? version??null : null,
      hydroUfi:keep ? options?.hydroUfi??null : null},
      layers ? view?.version : undefined);
  }
  const missing=!!view && options?.hydroUfi!=null && !view.selected;
  const caption=!open ? "" : result.pending ? "Reading water features…" :
    !view ? "Water layer unavailable" : missing ? "Water record unavailable" :
    !view.nearby.length ? "No water records in range" : !view.rows.length ? "Water features hidden" :
    view.rows.length+(view.rows.length===1 ? " water feature" : " water features")+" shown";
  return {
    open,view,fit,restoreWater:setOptions,select,missing,caption,
    fitWater:()=>requestFit(n=>n+1),
    toggle:()=>update({hydroLayers:open ? null : "all",maxHydroDistanceM:null,hydroVersion:null,hydroUfi:null}),
    show,
    pending:result.pending,
    error:result.error,
    recover:()=>version || result.data ? update({hydroLayers:"all",maxHydroDistanceM:null,hydroVersion:null,hydroUfi:null}) : result.retry(),
    pinned:version!=null,
  };
}

export type MapWater=ReturnType<typeof useMapWater>;

export default function HydroLayers({control,assessment}:{control:MapWater;assessment:Assessment}) {
  const {open,view,pending,error}=control;
  const rows=view?.rows??[];
  const nearby=view?.nearby??[];
  const {chosen}=selectedAddress(assessment);
  const sources=view?.water.sources.filter(s=>nearby.some(r=>r.layer===s.layer))??[];
  const area=view?.water.hydroArea;
  const selected=view?.selected;
  const nearest=rows[0];
  return <section className="property-hydro" aria-label="Vicmap water features">
    <div className="property-explore">
      <label><input type="checkbox" checked={open} onChange={control.toggle}/>Vicmap Hydro</label>
      {view ? <Link prefetch={false} href={inspectHydro(chosen,view)}>{selected ? "Inspect record" : "Inspect layers"} <ArrowRight size={14} aria-hidden/></Link> :
        !open && <span>Water features within 150 m</span>}
    </div>
    {open && (pending ? <p role="status">Reading water features…</p> : !view ?
      <div role="alert">
        <p>{error || "This water map does not match the selected address, layers or distance."}</p>
        <button onClick={control.recover}>{control.pinned || !error ? "Use installed map" : "Retry"}</button>
      </div> :
      <>
        <div className="property-hydro-tools">
          <span>{rows.length} shown · {view.distance===0 ? "At site" : "Within "+view.distance+" m"}</span>
          {sources.length>1 && <button onClick={()=>control.show(rows.length===nearby.length ? [] : ["all"])}>
            {rows.length===nearby.length ? "Hide all" : "Show all"}</button>}
          <button onClick={control.fitWater} disabled={!rows.length}><Scan size={14} aria-hidden/>Fit features</button>
        </div>
        {sources.map(s=><label key={s.layer} className="property-hydro-row">
          <input type="checkbox" checked={view.layers.includes(s.layer)} style={{accentColor:hydroColours[s.layer]}}
            onChange={()=>control.show(view.layers.includes(s.layer) ? view.layers.filter(k=>k!==s.layer) : [...view.layers,s.layer])}/>
          {s.label}<span>{nearby.filter(r=>r.layer===s.layer).length}</span>
        </label>)}
        {!nearby.length && <p role="status">No records in this range. Other features may be unmapped.</p>}
        {nearby.length>0 && !rows.length && <p role="status">All matching features are hidden.</p>}
        {area && area.features>0 && view.layers.includes("waterbodies") &&
          <strong>{format(area.areaM2,"m²",2)} of mapped water · {format(area.percent,"%",2)} of site</strong>}
        {control.missing && <p role="status">This record is unavailable in the visible layers and distance.{" "}
          <button onClick={()=>control.select()}>Clear record</button></p>}
        {rows.length>0 && <>
          <select aria-label="Inspect water feature" value={selected?.vicmap?.ufi??""}
            onChange={e=>control.select(e.target.value)}>
            <option value="">Choose a water feature</option>
            {rows.map(r=>r.vicmap && <option key={r.sourceId} value={r.vicmap.ufi}>
              {waterLabel(r)} · {waterDistance(r.distanceM)} · UFI {r.vicmap.ufi}
            </option>)}
          </select>
          {selected?.vicmap ? <div className="property-hydro-selected" data-hydro-record={selected.vicmap.ufi}>
            <div>
              <strong>{selected.distanceM>0 ? waterDistance(selected.distanceM)+" from site boundary" : "Touches or overlaps site"}</strong>
              <span>UFI {selected.vicmap.ufi} · PFI {selected.vicmap.pfi}</span>
            </div>
            <button onClick={()=>control.select()}>Clear record</button>
          </div> : !control.missing && nearest?.vicmap && <button className="property-hydro-nearest" onClick={()=>control.select(String(nearest.vicmap?.ufi))}>
            <Focus size={14} aria-hidden/>{waterLabel(nearest)} · {waterDistance(nearest.distanceM)} from site
          </button>}
        </>}
        <p>Vicmap Hydro © State of Victoria. Select a shape for its record. Map positions give no depth or connection.</p>
      </>)}
  </section>;
}
