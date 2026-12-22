import { useRef, useState, type ReactNode } from "react";
import { ArrowUpRight, ChevronLeft, ChevronRight, LocateFixed } from "lucide-react";
import { format, nice } from "@/lib/explorer/display";
import { communityKeys, isCommunity, layers, lineLabel, lineRecords, recordKey, serviceKeys, utilityColour, type Layer } from "@/lib/design/layers";
import type { RecordLine, ServiceSource, Utilities } from "@/lib/design/types";
import { sewerLocations } from "@/lib/sites/types";
import styles from "./design.module.css";

const location = (r:RecordLine) => r.relation==="nearby" ? format(r.distanceM,"m",1)+" away" :
  r.relation==="boundary" ? "Touches edge" : r.insideM==null ? "On site" : format(r.insideM,"m",2)+" inside";

type UtilityProps = { utilities:Utilities; hidden:Layer[]; selected?:RecordLine; missingSelection:boolean;
  lineLayer:string|null; pick:(record:RecordLine,focusLine?:boolean)=>void; toggle:(layer:Layer)=>void; locate:()=>void; check:ReactNode };

function SourceList({sources,initial}:{sources:ServiceSource[];initial?:string}) {
  const [layer,setLayer] = useState(initial);
  const source = sources.find(s=>s.layer===layer) ?? sources[0];
  if (!source) return null;
  return <div className={styles.sourceList}>
    <select aria-label="Inspect layer source" value={source.layer} onChange={e=>setLayer(e.target.value)}>
      {sources.map(s=><option key={s.layer} value={s.layer}>
        {s.label} · {s.provider}{!s.available && " · Unavailable"}
      </option>)}
    </select>
    {!source.available && <p className={styles.caution}>File missing or unverified. This layer is unavailable.</p>}
    <a href={source.url} rel="noreferrer" target="_blank">{source.provider} <ArrowUpRight size={14}/></a>
    <p>{source.credit}</p>
    {!source.credit.includes(source.reuse) && <p>{source.reuse}</p>}
    <p>Retrieved {source.retrieved} · Search limit {source.radiusM} m</p>
    {source.sourceDate && <p>{source.community ? "Map snapshot" : "Last source edit"} {source.sourceDate}</p>}
    <p>{source.limitations}</p>
    <p>Source {source.sourceCrs} · Map WGS84</p>
    <details>
      <summary>Layer ID and file checksum</summary>
      <code>{source.layer}</code><code>SHA-256 {source.sha256}</code>
    </details>
  </div>;
}

function Community({utilities:{sources,observations},hidden,toggle,pick}:UtilityProps) {
  const all = sources.filter(s=>s.community);
  if (!all.length) return null;
  const missing = all.filter(s=>!s.available);
  return <section className={styles.community} aria-label="Community mapping">
    <h3>Community mapping</h3>
    {observations.length>0 ? <>
      <small>Optional OpenStreetMap features within 30 m. Excluded from service counts, profiles and proposal checks.</small>
      <div className={styles.communityRows}>
        {communityKeys.map(key=>{
          const rows = observations.filter(r=>r.group===key);
          if (!rows.length) return null;
          return <div key={key}>
            <label><input type="checkbox" checked={!hidden.includes(key)} onChange={()=>toggle(key)}/>
              <i style={{color:layers[key].colour}}/>{layers[key].label}
            </label>
            <button onClick={()=>pick(rows[0])} aria-label={"Inspect "+layers[key].label.toLowerCase()}>
              {rows.length} · {location(rows[0])}
            </button>
          </div>;
        })}
      </div>
    </> : missing.length<all.length && <small>No features within 30 m in the available OpenStreetMap layers. Mapping is incomplete.</small>}
    {missing.length>0 && <small>Unavailable layers · {missing.map(s=>s.label).join(", ")}</small>}
  </section>;
}

type Method=NonNullable<Utilities["levelMethod"]>;

function Levels({record,method}:{record:RecordLine;method:Method}) {
  const check=record.levelCheck;
  if (!check) return null;
  const {sourceStatus,terrainStatus,review}=check;
  const branch=record.layer==="yvw_sewer_branches";
  const pipe=record.layer==="yvw_sewer_pipes";
  const source:Record<string,string>={
    single:"The provider gives one cover level.",
    agrees:branch ? "Surface, invert and depth agree within rounding." : "Both pipe ends agree with the nearby cover records within rounding.",
    disagrees:branch ? "The recorded invert plus depth differs from the surface level." :
      "The end values disagree with the nearby cover levels in both directions.",
    nonpositive:"A zero or negative entry may be a placeholder.",
    missing:"A required source value is missing.",
    clipped:"The line ends at the edge of the download.",
    unmatched:"An access record could not be matched at both ends.",
    ambiguous:"The endpoints do not have a unique pair of access records.",
  };
  const limit=format(method.terrainLimitM,"m");
  const terrain:Record<string,string>={
    within_limit:`The difference from historical ground is within ${limit}.`,
    outside_limit:branch ? `The surface reading differs from historical ground by over ${limit} at both possible ends.` :
      pipe ? `At least one cover differs from historical ground by over ${limit}.` :
        `The cover differs from historical ground by over ${limit}.`,
    mixed:`Only one possible branch end is within ${limit} of historical ground.`,
    unavailable:"Historical ground is incomplete at this location.",
    not_checked:"Ground comparison withheld.",
  };
  return <section className={styles.levels} aria-label="Sewer level check" data-review={review}>
    <strong>{review ? "Check the level records" : terrainStatus==="within_limit" ? "Level comparison" : "Incomplete level comparison"}</strong>
    <p>{source[sourceStatus]} {terrain[terrainStatus]}</p>
    <small>Assumes metres AHD. Units and vertical datum are unverified.</small>
    <details>
      <summary>How this was checked</summary>
      {pipe && <p>Each pipe end must have one access point within {format(method.matchM,"m",2)} in the source map.
        We test both orders of invert plus estimated depth against the covers.</p>}
      {branch && <p>The source does not establish which branch end carries the surface reading. We test both positions.</p>}
      {(pipe || branch) && <p>Rounding allowance {format(method.sourceTolerance,"",2)} in source units.</p>}
      <p><a href={method.terrainUrl} target="_blank" rel="noreferrer">Vicmap Elevation <ArrowUpRight size={12}/></a> uses historical contours and spot heights.
        The {limit} threshold helps prioritise review. Ground may have changed.</p>
      {method.elevationVersion && <small>Terrain release {method.elevationVersion}</small>}
      <p>These checks cannot establish depths, connections, flow direction or clearance.</p>
    </details>
  </section>;
}

function Details({record,locate,method}:{record:RecordLine;locate:()=>void;method?:Method|null}) {
  return <>
    <div className={styles.recordHeader} data-service-record={recordKey(record)}><i style={{background:utilityColour(record)}}/>
      <b>{location(record)}</b>
      <button onClick={locate} className={styles.locate}><LocateFixed size={14}/>Show on map</button>
    </div>
    <p aria-live="polite">{record.provider} · {record.sourceId}</p>
    {isCommunity(record) && <p>Unverified community feature. Position and connections are uncertain.</p>}
    {record.flag && <p>{record.flag}</p>}
    {!isCommunity(record) && record.relation==="inside" && record.insideM!=null &&
      <p>{record.inset==null ? "Inset test unavailable. A 2 m inset does not fit this site." : record.inset ?
        "At least 1 m of this line remains after a 2 m inset." :
        "Less than 1 m of this line remains after a 2 m inset."}</p>}
    {record.group==="easement" && <p>Linework only. Check the title for rights and widths.</p>}
    {method && <Levels key={recordKey(record)} record={record} method={method}/>}
    {record.attributes?.length>0 && <dl className={styles.attributes} aria-label="Source fields">
      {record.attributes.map(({field,label,value})=><div key={field}>
        <dt title={field}>{label}</dt>
        <dd>{field==="CONST_DATE" ? value.replace(/^(\d{4})(\d{2})(\d{2})$/,"$1-$2-$3") : value}</dd>
      </div>)}
    </dl>}
    {record.layer.startsWith("yvw_") && <small>Provider codes as recorded. Size units, service status and connections are unconfirmed.</small>}
  </>;
}

function CrossingSteps({utilities,lineLayer,selected,pick}:UtilityProps) {
  const layer=lineLayer??selected?.layer;
  if (!layer) return null;
  const rows=lineRecords(utilities.records,layer);
  if (!rows.length || (!lineLayer && rows.length===1)) return null;
  const index=selected ? rows.indexOf(selected) : -1;
  const retained=rows[0].inset==null ? "Inset unavailable" : rows.filter(r=>r.inset).length+" retained";
  const step=(direction:number)=>pick(rows[(index+direction+rows.length)%rows.length],true);
  return <div role="group" aria-label="Site crossings" className={styles.crossingSteps}>
    <div aria-live="polite">
      <b>{lineLabel(rows[0])}</b>
      <small>{index<0 ? rows.length+" inside" : (index+1)+" of "+rows.length+" inside"} · {retained}</small>
    </div>
    {index<0 ? <button onClick={()=>step(1)}>Inspect crossing</button> : rows.length>1 && <>
      <button aria-label="Previous crossing" onClick={()=>step(-1)}><ChevronLeft size={17}/></button>
      <button aria-label="Next crossing" onClick={()=>step(1)}><ChevronRight size={17}/></button>
    </>}
  </div>;
}

export function Services(props:UtilityProps) {
  const reviewList=useRef<HTMLDivElement>(null);
  const inspector=useRef<HTMLSelectElement>(null);
  const {utilities,hidden,selected,pick,toggle} = props;
  const { records,observations,sources,catchment,available } = utilities;
  const inside = records.filter(r=>r.relation==="inside");
  if (!available) return <div className={styles.panel}>
    <h2>Utility records unavailable</h2><p>{utilities.note} The site may still have underground services.</p>
    <p>Use Rain and Proposal to explore the available site data.</p>
  </div>;
  const options = [...records,...observations];
  const flagged=records.filter(r=>r.levelCheck?.review);
  const index=selected ? flagged.indexOf(selected) : -1;
  const count=(relation:string)=>flagged.filter(r=>r.relation===relation).length;
  function inspectFlag() {
    pick(flagged[(index+1)%flagged.length]);
    if (flagged.length===1) inspector.current?.focus({preventScroll:true});
    reviewList.current?.scrollIntoView({block:"start"});
  }
  const option = (r:RecordLine)=><option key={recordKey(r)} value={recordKey(r)}>
    {r.label} · {location(r)} · {r.sourceId}{r.levelCheck?.review && " · Check levels"}
  </option>;
  return <div className={styles.panel}>
    <div>
      <h2>{inside.length===1 ? "1 record inside the lot" : inside.length+" records inside the lot"}</h2>
      <p>{catchment ? nice(catchment)+" catchment at this address" : "Drainage catchment unknown"}</p>
    </div>
    <div className={styles.layerList}>
      <div><span>Service layers</span><span>Inside</span><span>Edge</span><span>Near</span></div>
      {serviceKeys.map(key=>{
        const rows = records.filter(r=>r.group===key);
        return <div key={key}>
          <label>
            <input type="checkbox" checked={!hidden.includes(key)} onChange={()=>toggle(key)} aria-label={layers[key].label}/>
            <i style={{background:layers[key].colour}}/><span>{layers[key].label}</span>
          </label>
          {["inside","boundary","nearby"].map(value=>{
            const hits = rows.filter(r=>r.relation===value);
            return hits.length ? <button key={value} onClick={()=>pick(hits[0])}
              aria-label={layers[key].label+" "+value+" records "+hits.length}>{hits.length}</button>
              : <span key={value}>0</span>;
          })}
        </div>;
      })}
    </div>
    <Community {...props}/>
    {flagged.length>0 && <div ref={reviewList} className={styles.levelSummary} role="group" aria-label="Sewer records to review">
      <div>{flagged.length} sewer {flagged.length===1 ? "record" : "records"} to review
        <small>{sewerLocations({inside:count("inside"),boundary:count("boundary"),nearby:count("nearby")})}</small>
      </div>
      {index<0 || flagged.length>1 ? <button type="button" onClick={inspectFlag}>
        {index<0 ? "Inspect" : "Next record"}
      </button> : <span>Selected</span>}
    </div>}
    <div className={styles.record}>
      <CrossingSteps {...props}/>
      {options.length>0 && <select ref={inspector} aria-label="Inspect utility record" value={selected ? recordKey(selected) : ""}
        onChange={e=>{ const item = options.find(r=>recordKey(r)===e.target.value); if (item) pick(item); }}>
        <option value="" disabled>Inspect a record</option>
        {records.length>0 && <optgroup label="Service records">{records.map(option)}</optgroup>}
        {observations.length>0 && <optgroup label="Community mapping">{observations.map(option)}</optgroup>}
      </select>}
      {props.missingSelection ? <p role="alert">This record is unavailable for the selected site. Choose another record.</p> :
        selected ? <Details record={selected} locate={props.locate} method={utilities.levelMethod}/> : <p>{options.length ?
        "Pick a line or select a record to inspect its source." : "No records returned in the local search window."}</p>}
      {props.check}
      {sources.length>0 && <details className={styles.layerSources}>
        <summary>Sources and reuse · {sources.length} layers</summary>
        <SourceList key={selected?.layer} sources={sources} initial={selected?.layer}/>
      </details>}
    </div>
    <small>{utilities.partial && "The search reaches the edge of the district. "}Coverage is incomplete. A zero count cannot establish clearance.</small>
  </div>;
}
