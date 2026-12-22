import Link from "next/link";
import { ArrowUpRight, Download, Move, RotateCcw, Undo2 } from "lucide-react";
import { download, format, nice } from "@/lib/explorer/display";
import type { Boundary, Control, DesignDetail, Planning, Proposal, Setbacks } from "@/lib/design/types";
import { Measure } from "./Panels";
import { noSetbacks, type PlanningResult } from "./usePlanning";
import styles from "./design.module.css";

const area = (value:number) => value>0 && value<.01 ? "<0.01 m²" : format(value,"m²",value<1 ? 2 : 1);
const metres = (value?:number|null) => format(value,"m",2);
const sources:Record<string,string> = {
  plan_overlay:"Planning overlays", plan_zone:"Planning zones", v_s_parcel_approved:"Approved parcels",
  parcel_property:"Parcel and property links",cad_area_bdy:"Boundary lines",bushfire_prone_area:"Bushfire prone area",
  heritage_register:"Heritage register",tr_road:"Roads",road_casement_polygon:"Road reserves",
};
const controlName = (item:Control) => nice(item.name.replace(/ - SCHEDULE \d+$| \(HO\d+\)$/,"")).replace(" And "," and ");
const noteCount = (edge:Boundary) => Number(!!edge.from)+Number(!!edge.to);

function SourceLink({href,children}:{href:string; children:string}) {
  return <a href={href} target="_blank" rel="noreferrer">{children}<ArrowUpRight size={13} aria-hidden/></a>;
}

function Records({plan,line,pick}:{plan:Planning;line?:string;pick:(id?:string)=>void}) {
  const {parcels,boundaries,fieldnotePoints} = plan;
  const edge = boundaries.find(b=>b.pfi===line);
  const flags = boundaries.filter(b=>b.disparity).length;
  return <details className={styles.planDetails} onToggle={e=>{if (!e.currentTarget.open) pick();}}>
    <summary>Parcel and boundary records</summary>
    <p>{parcels.length} linked {parcels.length===1?"parcel":"parcels"} · {boundaries.length} mapped lines · {fieldnotePoints} fieldnote {fieldnotePoints===1?"point":"points"}</p>
    {plan.parcelFitPercent!=null && <p>{format(plan.parcelFitPercent,"%",2)} overlap between the site and the linked parcel area.</p>}
    {parcels.map(p=><div key={p.pfi} className={styles.parcelInfo}>
      <strong>{p.spi || "Parcel "+p.pfi}</strong> · {area(p.areaM2)}
      <small>Parcel PFI {p.pfi} · {p.uncertaintyM==null ? "Uncertainty unknown" : metres(p.uncertaintyM)+" horizontal uncertainty"}</small>
      {p.sourceRepaired && <small>Source geometry repaired before comparison. Check the original parcel record.</small>}
      <small>Property {p.propertyPfis.length===1?"PFI":"PFIs"} {p.propertyPfis.join(", ")}</small>
    </div>)}
    {plan.streetEdges.map((s,i)=><div key={i} className={styles.streetInfo}>
      <strong>{nice(s.road)}</strong> · {metres(s.lengthM)} of site edge
      <small>{s.method==="roadReserve" ? "Parcel alignment along road reserve" : "Matched street frontage"} · Road PFI {s.roadId}</small>
      {!!s.reservePfis?.length && <small>Reserve {s.reservePfis.length===1?"PFI":"PFIs"} {s.reservePfis.join(", ")}</small>}
      {!!s.boundaryPfis?.length && <small>Boundary {s.boundaryPfis.length===1?"PFI":"PFIs"} {s.boundaryPfis.join(", ")}</small>}
    </div>)}
    {boundaries.length>0 && <>
      <label>Highlight a mapped line
        <select value={line??""} onChange={e=>pick(e.target.value || undefined)}>
          <option value="">All boundary lines</option>
          {boundaries.map((b,i)=><option value={b.pfi} key={b.pfi}>
            {i+1}. {metres(b.lengthM)} · {b.roadAlignment?"Road alignment · ":""}{noteCount(b)} fieldnote ends · {b.pfi}
          </option>)}
        </select>
      </label>
      {edge && <div className={styles.record}>
        <strong>PFI {edge.pfi} · {metres(edge.lengthM)}</strong>
        <p>{edge.uncertaintyM==null?"Horizontal uncertainty unknown":metres(edge.uncertaintyM)+" horizontal uncertainty"}{edge.disparity?" · Survey discrepancy":""}</p>
        {[edge.from,edge.to].map((pt,i)=>pt && <p key={i}>{i?"End":"Start"} · GDA94 fieldnote<br/>{pt.lonGda94}, {pt.latGda94} · PFI {pt.pfi}</p>)}
      </div>}
      {flags>0 && <p className={styles.caution}>{flags} {flags===1?"line has":"lines have"} a survey discrepancy flag.</p>}
      {plan.cadastreStatus==="partial" && <p className={styles.caution}>{metres(plan.unmappedBoundaryM)} of parcel boundary has no matching line.</p>}
      <small>{fieldnotePoints ? "Brown dots show mapped vertices with survey fieldnotes. Original GDA94 coordinates are listed separately." :
        "No survey fieldnote endpoints were supplied on these lines."} A licensed surveyor can establish legal boundaries.</small>
    </>}
  </details>;
}

function exportPlan(data:DesignDetail, result:PlanningResult) {
  const {planning,envelope} = result;
  const {remaining,...measurements} = envelope;
  // Keep the site and attribution when a GIS imports only the feature table.
  const source = {uuid:data.uuid,sitePfi:data.sitePfi,snapshot:data.snapshot,planningVersion:planning.version,
    credit:planning.credit||data.assessment.release.credit};
  const feature = <T extends {geometry?:unknown}>(kind:string,{geometry,...properties}:T)=>({
    type:"Feature",geometry:geometry??null,properties:{kind,...source,...properties},
  });
  const features = [
    feature("site",{geometry:data.assessment.site.lot}),
    feature("personal_sketch_area",{geometry:remaining,...measurements}),
    ...planning.controls.flatMap(({parts,...c})=>[
      feature("control",c),
      ...parts.map(p=>feature("control_part",{...p,code:c.code,layer:c.layer})),
    ]),
    ...planning.parcels.map(p=>feature("linked_parcel",p)),
    ...planning.boundaries.map(b=>feature("boundary",b)),
    ...planning.streetEdges.map(s=>feature("street_edge",s)),
  ];
  download(JSON.stringify({
    type:"FeatureCollection",features,sources:planning.sources,credit:source.credit,
    cadastreStatus:planning.cadastreStatus,available:planning.available,
    note:planning.note+" The sketch area includes existing structures. No permit or development rights are implied.",
  },null,2),"addr-"+data.sitePfi+"-planning.geojson","application/geo+json");
}

type Props = {
  data:DesignDetail; result:PlanningResult; settings:Setbacks; focus:number; stale?:boolean; line?:string; highlight:boolean;
  move:()=>void; fitNote:string; undo?:()=>void; drawing:boolean; proposal?:Proposal; review:()=>void;
  choose:(i:number)=>void; change:(next:Setbacks)=>void; pickLine:(id?:string)=>void;
};

export function PlanningPanel({data,result,settings,focus,line,stale,highlight,choose,change,pickLine,
    move,fitNote,undo,drawing,proposal,review}:Props) {
  const {planning,ready,measured,error,retry,envelope} = result;
  const {remainingM2,setbackAreaM2,avoidedAreaM2,proposalOutsideM2,nearestEdgeM,nearestStreetM} = envelope;
  const {available,controls,streetEdges,parcels,cadastreStatus} = planning;
  const streetNames = [...new Set(streetEdges.map(s=>nice(s.road)))];
  const current = controls[focus];
  const source = planning.sources.find(s=>s.layer===current?.layer);
  const share = (m2:number)=>100*m2/data.lotM2;
  const shared = data.assessment.site.addresses.length;
  const {avoidCodes,setbackM,streetSetbackM} = settings;
  const hasSettings = !!(setbackM || streetSetbackM || avoidCodes.length);
  const uncertain = available && !["matched","partial"].includes(cadastreStatus);
  return <div className={styles.panel}>
    {stale && <p className={styles.caution} role="status">Your saved planning settings could not be verified against this release. Setbacks and exclusions have been reset.</p>}
    {available && focus<0 && <p className={styles.caution} role="status">This code is unavailable on the current site. Select a mapped control below.</p>}
    {uncertain && <p className={styles.caution} role="status">{cadastreStatus==="vertical"?"The linked parcel has a separate vertical level." :
      cadastreStatus==="mismatch"?"Linked parcels and the site outline disagree.":"Parcel links are incomplete."} Boundary lines are withheld. Check the site outline.</p>}
    {shared>1 && <p className={styles.caution}>This outline covers {shared} addresses. The comparison applies to the entire site, including shared land.</p>}
    {parcels.length>1 && !uncertain && <p className={styles.caution}>{parcels.length} linked parcels. Setbacks use the outer site and any holes. Check internal lines separately.</p>}

    <div className={styles.planResult} aria-live="polite">
      <div><span>Remaining sketch area</span>
        <button onClick={()=>change(noSetbacks)} disabled={!hasSettings}><RotateCcw size={13}/>Reset</button>
      </div>
      {measured ? <>
        <h2>{area(remainingM2)} <span>{format(share(remainingM2),"%",1)} of site</span></h2>
        <div className={styles.planBar} aria-hidden>
          <i style={{width:share(remainingM2)+"%"}}/><i style={{width:share(setbackAreaM2)+"%"}}/><i style={{width:share(avoidedAreaM2)+"%"}}/>
        </div>
        <small>{hasSettings ? area(setbackAreaM2)+" in setbacks · "+area(avoidedAreaM2)+" more excluded" : "Includes existing buildings. Choose your own distances below."}</small>
        {!remainingM2 && <p className={styles.caution}>These settings leave no area. Reduce a setback or remove an exclusion.</p>}
        {proposalOutsideM2!=null && <div className={styles.sketchCheck}>
          <strong>{proposalOutsideM2>0 ? area(proposalOutsideM2)+" of sketch outside" : hasSettings ? "Sketch fits your settings" : "Distances from your sketch"}</strong>
          <small>Nearest edge {metres(nearestEdgeM)}{nearestStreetM!=null && " · Street "+metres(nearestStreetM)}</small>
          <small>{proposal?.buildingM2!=null ? area(proposal.buildingM2)+" on buildings":"Building overlap unknown"}
            {data.utilities.available && proposal ? " · "+proposal.contacts.length+" service or easement contacts" : " · Services unknown"}</small>
          {fitNote && <p role="status">{fitNote}</p>}
          {!drawing && <div className={styles.fitActions}>
            {proposalOutsideM2>0 && remainingM2>0 && <button onClick={move}><Move size={13}/>Try moving inside</button>}
            {undo && <button onClick={undo}><Undo2 size={13}/>Undo</button>}
            <button onClick={review}>Review sketch<ArrowUpRight size={13}/></button>
          </div>}
        </div>}
      </> : <p>{error?"Area unavailable":"Calculating area…"}</p>}
    </div>
    {(error || !ready) && <p role="status">{error || "Loading setback tools…"}{error && !ready && <button onClick={retry}>Retry</button>}</p>}
    <fieldset className={styles.inputs} disabled={!ready}>
      <legend>Your setback assumptions</legend>
      <Measure label="All edges" unit="m" value={setbackM} max={100} range={Math.max(10,Math.ceil(setbackM))} step={.1}
        onChange={v=>change({...settings,setbackM:v})}/>
      {!!streetEdges.length && <Measure label="Street edges" unit="m" value={streetSetbackM} max={100}
        range={Math.max(15,Math.ceil(streetSetbackM))} step={.1} onChange={v=>change({...settings,streetSetbackM:v})}/>}
      <small>{streetEdges.length ? "Larger distance applies along "+streetNames.join(" and ")+". " :
        "No verified street edge for this site. "}
        {streetEdges[0]?.method==="roadReserve" && "The site edge follows a mapped road reserve. "}
        These settings cannot establish planning approval.</small>
    </fieldset>

    {available ? <>
      <div className={styles.controls}>
        <div className={styles.controlTitle}><h3>Mapped controls</h3><span>Exclude</span></div>
        <small>Select a row to inspect it. Tick a code to leave that area out of your sketch.</small>
        {controls.map((c,i)=>{
          const checked = avoidCodes.includes(c.code);
          return <div className={styles.controlRow} key={i}>
            <button aria-pressed={i===focus && highlight} aria-label={"Show "+c.code+" on map"} onClick={()=>choose(i)}>
              <b>{c.code}</b>
              <span>{controlName(c) || sources[c.layer]}{c.parts.length>0 && " · "+c.parts.length+" parts"}
                <small>{area(c.areaM2)} · {format(c.percent,"%",1)}{c.small && <em>Check edge</em>}</small>
                {c.proposalM2!=null && <small>Sketch overlap {area(c.proposalM2)}</small>}
              </span>
            </button>
            <label><input type="checkbox" aria-label={"Exclude "+c.code} checked={checked} disabled={!ready}
              onChange={()=>change({...settings,avoidCodes:checked ? avoidCodes.filter(code=>code!==c.code) : [...avoidCodes,c.code]})}/></label>
          </div>;
        })}
        {!controls.length && <p>No controls intersect this outline in the installed layers.</p>}
        {planning.zoneM2!=null && data.lotM2-planning.zoneM2>.01 && <p className={styles.caution}>{area(data.lotM2-planning.zoneM2)} has no mapped zone coverage.</p>}
        {current && <div className={styles.controlNote}>
          <strong>{current.code} · {current.council ? nice(current.council) : sources[current.layer]}</strong>
          <small>{sources[current.layer]} · Retrieved {source?.retrieved}</small>
          {current.parts.length ? <>
            <small>Coverage and exclusions combine all parts once.</small>
            {current.parts.map((part,i)=><div key={i} className={styles.sourcePart}>
              <b>{nice(part.council || part.name)} · {area(part.areaM2)}</b>
              {part.council && part.name!==current.name && <small>{nice(part.name)}</small>}
              <small>Source {part.sourceIds.join(", ")}{part.gazetted && " · Gazetted "+part.gazetted}</small>
              {part.ordinanceUrl && !current.ordinanceUrl && <SourceLink href={part.ordinanceUrl}>Read scheme document (PDF)</SourceLink>}
            </div>)}
          </> : <small>Source {current.sourceIds.join(", ")}{current.gazetted && " · Gazetted "+current.gazetted}</small>}
          {!!current.repairedSourceIds?.length && <p>Source geometry repaired before clipping · {current.repairedSourceIds.join(", ")}. The repair may be outside this site.</p>}
          {current.small && <p>Under 1% of the site. Check the map alignment before relying on this intersection.</p>}
          <Link prefetch={false} href={"/explore?view=sites&panel=results&planningCode="+encodeURIComponent(current.code)}>
            Find sites with {current.code}<ArrowUpRight size={14}/>
          </Link>
          {current.ordinanceUrl && <SourceLink href={current.ordinanceUrl}>Read scheme document (PDF)</SourceLink>}
          {source && <SourceLink href={source.url}>Source dataset</SourceLink>}
        </div>}
      </div>
      <Records plan={planning} line={line} pick={pickLine}/>
      <details className={styles.planDetails}>
        <summary>Source dates and licences</summary>
        {planning.sources.map(s=><div className={styles.sourceRow} key={s.layer}>
          <SourceLink href={s.url}>{sources[s.layer]??s.layer}</SourceLink><small>{s.retrieved}</small>
        </div>)}
        <small>Retrieved on the dates shown. Planning release {planning.version}. {planning.credit}</small>
        <SourceLink href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</SourceLink>
      </details>
    </> : <div role="status"><h3>Planning coverage unavailable</h3><p>{planning.note} You can still test a distance from the site outline.</p></div>}
    <div className={styles.row}>
      <button disabled={!measured} onClick={()=>exportPlan(data,result)}><Download size={14}/>Export planning</button>
      <SourceLink href="https://www.planning.vic.gov.au/planning-schemes/using-vicplan">Check VicPlan</SourceLink>
    </div>
  </div>;
}
