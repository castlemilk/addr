import { useEffect, useId, useRef, useState } from "react";
import Link from "next/link";
import { dateLabel } from "@/lib/history/types";
import { ArrowLeft, ArrowRight, ArrowUpRight, Check, Download, MapPinned, Sun, X } from "lucide-react";
import { addressParts, changeQuery, download, format, nice } from "@/lib/explorer/display";
import { crossingColour, drainageColour, sewerColour } from "@/lib/sites/map";
import { parseSiteQuestion, registeredStreet } from "@/lib/sites/question";
import { propertyOperation } from "@/lib/property-links";
import { selectionExport } from "@/lib/sites/export";
import { drainageLink, hydroLink, photoLink, reviewLink, serviceLink, siteUrl, useSites } from "@/lib/sites/client";
import { blockColour, heatQuery, heatScopes, pinSummary, share } from "@/lib/sites/heat";
import { HeatFilters } from "./NeighbourhoodHeat";
import { byDrainage, byHeat, clearFilters, developmentFilters, heatFilters, crossingSummary, filters, matchingAddress, sewerLocations, type SiteQuery, type SiteResults, type Totals } from "@/lib/sites/types";
import { metres } from "./FloodMeasures";
import DrainageFilters, { drainageSummary, layerLabel, regionName, splitLabel } from "./DrainageFilters";
import { CrossingFilters, insetLabels } from "./ServiceCrossings";
import { DevelopmentFields,developmentLabel,SaveSites } from "./Development";
import CompareSun from "./CompareSun";
import styles from "./sites.module.css";

const labels={
  flood:{label:"Flood map intersection",options:{
    planning:"Any flood planning control",study:"Any study extent",both:"Both layers",either:"Either layer",
    planningOnly:"Planning only",studyOnly:"Study only",different:"One layer only",neither:"Neither layer"}},
  building:{label:"Building footprint",options:{supported:"Supported",unknown:"Unknown",studyHit:"Study hits building",
    studyMiss:"Study misses building",studyUnknown:"Study hit, building unknown",planningHit:"Planning hits building"}},
  ground:{label:"Terrain coverage",options:{lot:"Any lot grid",buffered:"Lot and surrounding terrain",lotOnly:"Lot grid only",
    slopeOnly:"Slope only",missing:"No elevation"}},
  strip:{label:"Nature strip",options:{estimated:"Estimate available",partial:"Partial frontage",missing:"No estimate",trail:"Mapped trail"}},
  sewerReview:{label:"Sewer level checks",options:{
    flagged:"All sewer flags",inside:"Sewer flags inside the lot",outside:"Sewer flags only at edge or nearby",
    incomplete:"Incomplete sewer checks"}},
  review:{label:"Evidence check",options:{trees:"Canopy and survey disagree",boundary:"Review building boundary",
    tiny:"Clip below 1 m²",nested:"Overlapping outlines",shared:"Multiple addresses"}},
};
const photoOptions:Record<string,string>={
  flagged:"Any flagged area",roof:"Flags within roof outlines",canopy:"Flags within tree crowns",
  paving:"Flags on paths and paving",other:"Flags in other areas",
};
function PhotoOptions({all}:{all:string}) {
  return <>
    <option value="">{all}</option>
    {Object.entries(photoOptions).map(([key,label])=><option key={key} value={key}>{label}</option>)}
  </>;
}

const groups=[
  ["Zones",["plan_zone"]],["Overlays",["plan_overlay"]],["Protected areas",["bushfire_prone_area","heritage_register"]],
] as const;

function ControlFilter({query,planning}:{query:SiteQuery;planning:SiteResults["planning"]}) {
  const [code,setCode]=useState(query.planningCode??"");
  const option=planning?.options.find(item=>item.code===code);
  if (!planning) return <p>Mapped code search is unavailable for this release.</p>;
  return <div className={styles.controlFilter}>
    <label>Mapped control
      <select name="planningCode" value={code} onChange={e=>setCode(e.target.value)}>
        <option value="">Any zone, overlay or protected area</option>
        {code && !option && <option value={code} disabled>{code} unavailable</option>}
        {groups.map(([label,layers])=><optgroup key={label} label={label}>
          {planning.options.filter(o=>layers.some(layer=>layer===o.layer)).map(o=>
            <option key={o.code} value={o.code}>{o.code} · {nice(o.name)}</option>)}
        </optgroup>)}
      </select>
    </label>
    {option && <>
      <small>{format(option.sites)} sites across the district. {format(option.smallSites)} have less than 1% coverage.</small>
      <label>Min. site coverage (%)
        <input type="number" min="0" max="100" step="any" name="minControlPercent" placeholder="Any overlap"
          defaultValue={query.minControlPercent}/>
      </label>
      <small>The percentage always refers to the whole site, even inside a drawing.</small>
    </>}
  </div>;
}

type FilterProps={
  query:SiteQuery;study:boolean;heatAvailable:boolean;sewerAvailable:boolean;hydroIndex:SiteResults["hydroIndex"];drainageIndex:SiteResults["drainageIndex"];utilityIndex:SiteResults["utilityIndex"];planning:SiteResults["planning"];streetNames:string[];
  apply:(values:Record<string,string|null>,results?:boolean)=>void;asked?:string;
};

export function FilterPanel({query,study,heatAvailable,hydroIndex,planning,streetNames,sewerAvailable,utilityIndex,drainageIndex,apply,asked}:FilterProps) {
  const example="Find sites on Cambridge Road with slope at least 10% and canopy below 15%";
  const read=(question:string)=>parseSiteQuestion(question,{study,heatAvailable,planning,streetNames,sewerAvailable,utilityIndex,drainageIndex,hydroIndex});
  // A question asked above the map arrives already read, so its values are here to check.
  const [first]=useState(()=>asked ? read(asked) : undefined);
  const [text,setText]=useState(asked??"");
  const [error,setError]=useState(first?.error??"");
  const [draft,setDraft]=useState<{text:string;query:SiteQuery;revision:number}|undefined>(first?.query && {text:asked!,query:first.query,revision:1});
  const names=useId();
  const request=useRef<HTMLTextAreaElement>(null);
  const review=()=>{
    const result=read(text);
    if (!result.query) {
      setError(result.error);
      request.current?.focus();
      return;
    }
    setError("");
    setDraft(previous=>({text,query:result.query,revision:(previous?.revision??0)+1}));
  };
  const pending=!!text.trim() && draft?.text!==text;
  const chosen=draft?.query??query;
  const area=query.polygon || query.bbox;
  return <>
    <div className={styles.question}>
      <label>Describe the sites you want
        <textarea ref={request} rows={3} maxLength={320} value={text}
          onChange={e=>{setText(e.target.value);setError("");}}
          placeholder={example}
          onKeyDown={e=>{if (e.key==="Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {e.preventDefault();review();}}}/>
      </label>
      <div>
        <button onClick={()=>{setText(text ? "" : example);setError("");request.current?.focus();}}>
          {text ? "Clear question" : "Use example"}
        </button>
        <button className="ex-btn" onClick={review} disabled={!text.trim()}>Review filters<ArrowRight size={14}/></button>
      </div>
      {error ? <p role="alert">{error} The filters below are unchanged.</p> :
        pending ? <small>Review the question to replace the fields below, or clear it to keep them.</small> :
        draft && text ? <p role="status">Review the new values below. Edit them before applying.{area && " The drawn area is still in use."}</p> :
        <small>Review replaces the fields below and keeps any drawing. Missing values never satisfy a numeric filter.</small>}
    </div>
    {heatAvailable && <small>Try “block heat ≥ 8°C and lot canopy below 10%”.</small>}
    {hydroIndex && <small>Try “within 30 m of a hydrant” or “within 0 m of a mapped water area”.</small>}
    {drainageIndex && <small>Try “multiple catchments” or “within 30 m of a waterway”.</small>}
    {utilityIndex && <small>Try “approved easements and retained after inset” or “survey drains on Kipling Avenue”.</small>}
    <form className={styles.filters} key={draft?.revision??0} onSubmit={e=>{
      e.preventDefault();
      if (pending) {
        request.current?.focus();
        return;
      }
      const data=new FormData(e.currentTarget);
      const street=String(data.get("streetName")??"").trim();
      const match=street ? registeredStreet(street,streetNames) : undefined;
      if (street && !match) {
        const field=e.currentTarget.elements.namedItem("streetName") as HTMLInputElement;
        field.setCustomValidity("Choose a registered street including the street type.");
        field.reportValidity();
        return;
      }
      data.set("streetName",match??"");
      const values=Object.fromEntries(Array.from(data,([k,v])=>[k,String(v)||null]));
      apply({heatScope:null,minHeatC:null,blockTreesBelow:null,heatBlock:null,planningCode:null,minControlPercent:null,utilityLayer:null,utilityInset:null,
        hydroLayer:null,maxHydroDistanceM:null,catchmentCode:null,catchmentSplit:null,waterLayer:null,maxWaterDistanceM:null,...values},
        !!draft || !!match || [...heatFilters,"minPhotoPercent","photoReview","sewerReview","utilityLayer","hydroLayer","catchmentCode","catchmentSplit","waterLayer"].some(k=>values[k]));
    }}>
      {!draft && <div className={styles.preset}>
        <span>Worked selection</span>
        <button type="button" onClick={()=>apply({...clearFilters,flood:study ? "either" : "planning",minGrade:"10",canopyBelow:"10",strip:"estimated"})}>
          <MapPinned size={19}/><span>{study ? "Either flood layer" : "Planning overlap"} · slope ≥10%<small>Canopy below 10% and an estimated nature strip</small></span><ArrowUpRight size={15}/>
        </button>
        {heatAvailable && <button type="button" onClick={()=>apply({...clearFilters,...heatQuery,theme:"heat",detail:"heat"},true)}>
          <Sun size={19}/><span>Warmer blocks with low canopy<small>Block ≥8°C above baseline · block trees &lt;15% · lot canopy &lt;10%</small></span><ArrowUpRight size={15}/>
        </button>}
      </div>}
      <label>Street
        <input type="text" name="streetName" list={names} placeholder="Any street" autoComplete="off" maxLength={96}
          defaultValue={chosen.streetName ? nice(chosen.streetName) : ""} onInput={e=>e.currentTarget.setCustomValidity("")}/>
        <datalist id={names}>{streetNames.map(n=><option value={nice(n)} key={n}/>)}</datalist>
      </label>
      <DevelopmentFields query={chosen} planning={planning}/>
      <div className={styles.pair}>
        <label>Min. slope (%)<input placeholder="Any" type="number" min="0" max="1000" step="any" name="minGrade" defaultValue={chosen.minGrade}/></label>
        <label>Canopy below (%)<input placeholder="Any" type="number" min="0" max="100" step="any" name="canopyBelow"
          onInput={e=>e.currentTarget.setCustomValidity(e.currentTarget.valueAsNumber===0 ? "Enter a canopy percentage above zero." : "")} defaultValue={chosen.canopyBelow}/></label>
      </div>
      {heatAvailable && <HeatFilters query={chosen}/>}
      <label>Min. photo overlap (%)
        <input type="number" name="minPhotoPercent" min="0" max="100" step="any"
          defaultValue={chosen.minPhotoPercent} placeholder="Any site"/>
        <small>Enter 0 for any overlap between dates or 100 for the whole lot. Shadow and glare can still limit comparison.</small>
      </label>
      <label>Photo differences
        <select name="photoReview" defaultValue={chosen.photoReview??""}>
          <PhotoOptions all="No requirement"/>
        </select>
        <small>These are colour differences within current outlines. Check each point on both dates.</small>
      </label>
      {hydroIndex && <DrainageFilters hydro query={chosen} index={hydroIndex}/>}
      {drainageIndex && <DrainageFilters query={chosen} index={drainageIndex}/>}
      {utilityIndex && <CrossingFilters query={chosen} index={utilityIndex}/>}
      <ControlFilter query={chosen} planning={planning}/>
      {(Object.keys(labels) as (keyof typeof labels)[]).map(key=>{
        if (key==="sewerReview" && !sewerAvailable && !chosen.sewerReview) return null;
        const {label,options}=labels[key];
        return <label key={key}>{label}
          <select name={key} defaultValue={chosen[key]??""}>
            <option value="">Any</option>
            {Object.entries(options).map(([v,title])=><option key={v} value={v}
              disabled={!study && ((key==="flood" && v!=="planning") || v.startsWith("study") || v==="boundary")}>{title}</option>)}
          </select>
        </label>;
      })}
      <label>Min. strip width (m)<input placeholder="Any" type="number" min="0" step="any"
        name="minStripWidth" defaultValue={chosen.minStripWidth}/></label>
      <p>All conditions must match. Unknown values never count as zero. Each site counts once, including those on two streets.</p>
      <div className={styles.filterActions}>
        {pending && <small>Review or clear the question before applying filters.</small>}
        <button className="ex-btn ex-primary" type="submit" disabled={pending}>Apply filters<Check size={15}/></button>
        <button type="button" onClick={()=>apply(clearFilters)}>Reset all</button>
      </div>
    </form>
  </>;
}

export function FilterTags({query,remove,utilityIndex,drainageIndex,hydroIndex}:{query:SiteQuery;hydroIndex:SiteResults["hydroIndex"];drainageIndex:SiteResults["drainageIndex"];utilityIndex:SiteResults["utilityIndex"];remove:(name:string)=>void}) {
  const keys=filters.filter(k=>query[k]!=null);
  if (!keys.length) return null;
  return <div className={styles.tags}>{keys.map(k=>{
    const value=String(query[k]);
    const dev=developmentFilters.find(key=>key===k);
    const title=dev ? developmentLabel(dev,value) : k==="streetName" ? nice(value) : k==="planningCode" ? value : k==="minControlPercent" ? "Coverage ≥ "+value+"%" :
      k==="heatBlock" ? "Block "+value : k==="heatScope" ? heatScopes[value]??value :
      k==="minHeatC" ? "Block heat ≥ "+value+"°C" : k==="blockTreesBelow" ? "Block trees < "+value+"%" :
      k==="catchmentCode" ? regionName(drainageIndex,value) : k==="catchmentSplit" ? splitLabel(value) :
      k==="hydroLayer" ? "Vicmap · "+layerLabel(hydroIndex,value) :
      k==="maxHydroDistanceM" ? (value==="0" ? "Vicmap · touches or overlaps" : "Vicmap · within "+value+" m") :
      k==="waterLayer" ? layerLabel(drainageIndex,value) : k==="maxWaterDistanceM" ? (value==="0" ? "Touches or overlaps" : "Within "+value+" m") :
      k==="utilityLayer" ? utilityIndex?.options.find(o=>o.layer===value)?.label??"Service crossing" :
      k==="utilityInset" ? insetLabels[value]??value :
      k==="photoReview" ? photoOptions[value]??value :
      k==="minPhotoPercent" ? (Number(value)===0 ? "Two photo dates" : "Photo overlap ≥ "+value+"%") :
      k==="minGrade" ? "Slope ≥ "+value+"%" : k==="canopyBelow" ? "Canopy < "+value+"%" :
      k==="minStripWidth" ? "Strip ≥ "+value+" m" : k==="bbox" ? "Drawn box" : k==="polygon" ? "Drawn polygon" : Object.entries(labels[k as keyof typeof labels].options).find(([v])=>v===value)?.[1]??value;
    return <button key={k} onClick={()=>remove(k)} aria-label={"Remove "+title}>{title}<X size={14}/></button>;
  })}{keys.length>1 && <button onClick={()=>remove("all")}>Clear all</button>}</div>;
}

export function SelectionTotals({totals:t}:{totals:Totals}) {
  const [inside,setInside]=useState(!!t.within);
  const a=inside && t.within ? t.within : t;
  const fields=[
    ["Land",a.lotM2,t.sites],["Flood controls",a.planningM2,t.planningChecked],
    ["Study extents",a.studyM2,t.studyChecked],["Either flood layer",a.eitherM2,t.compared],
    ["Supported footprints",a.footprintM2,t.supported],["Estimated strips",a.stripM2,t.estimatedStrips],
    ["Estimated paving",a.pavingM2,t.estimatedStrips],
  ] as const;
  return <div className={styles.floodTable}>
    {t.within && <div className="ex-switch" role="group" aria-label="Measurement area">
      <button type="button" aria-pressed={inside} onClick={()=>setInside(true)}>Inside drawing</button>
      <button type="button" aria-pressed={!inside} onClick={()=>setInside(false)}>Whole sites</button>
    </div>}
    <p>{t.within && inside ? "Areas stop at the drawn boundary. Checks and counts still refer to whole sites."
      : "Full areas of all matching sites."} Each location is counted once per layer, including where sites overlap.</p>
    <table><thead><tr><th>Coverage</th><th>Sites checked</th><th>Area</th></tr></thead>
      <tbody>{fields.map(([name,area,count])=><tr key={name}>
        <th scope="row">{name}</th><td>{format(count)}</td><td>{area==null ? "Unknown" : area>=100000 ? format(area/10000,"ha",2) : metres(area)}</td>
      </tr>)}</tbody>
    </table>
    <h3>{format(t.planningHits)} sites intersect flood controls</h3>
    {!!t.studyChecked && <>
      <p>{format(t.studyHits)} sites intersect the study. Both layers reach {format(t.both)} sites.</p>
      <div className={styles.values}>
        <span>Building hit<b>{format(t.studyBuildingHits)}</b></span>
        <span>Building missed<b>{format(t.studyHits-t.studyBuildingHits-t.studyBuildingUnknown)}</b></span>
        <span>Unknown<b>{format(t.studyBuildingUnknown)}</b></span>
      </div>
    </>}
    <h3>Terrain at each site’s first address</h3>
    <p>{format(t.lotGrids)} sites have a lot grid. {format(t.bufferedGrids)} also have surrounding terrain.
      {" "}{format(t.graded-t.lotGrids)} have slope only and {format(t.sites-t.graded)} have no elevation.</p>
    <p>{format(t.canopyScanned)} sites have canopy estimates.</p>
  </div>;
}

export function ResultList({first,query,pick}:{first:SiteResults;query:SiteQuery;pick:(key:string)=>void}) {
  const [pages,setPages]=useState<string[]>([]);
  const [compare,setCompare]=useState(false);
  const cursor=pages.at(-1);
  const current=useSites(cursor ? {...query,sewerVersion:first.sewerArchive?.version,photoVersion:first.photoArchive?.version,limit:first.results.length,snapshot:first.release.version,cursor} : undefined);
  const page=cursor ? current.data : first;
  const start=pages.length*first.results.length;
  if (current.error) return <p role="alert">{current.error} <button onClick={current.retry}>Retry</button></p>;
  if (!page) return <p role="status">Opening page…</p>;
  const next=page.nextCursor;
  const archive=first.photoArchive;
  const dates=page.results[0]?.photoCoverage?.captures;
  const sameDates=dates && page.results.every(row=>row.photoCoverage?.captures.every((date,i)=>date.acquired===dates[i]?.acquired));
  const control=first.planning?.options.find(o=>o.code===query.planningCode);
  return <>
    {first.sewerArchive && <div className={styles.selectionSummary}>
      <strong>Sewer level checks</strong>
      <select aria-label="Sewer results filter" value={query.sewerReview} onChange={e=>changeQuery({
        sewerReview:e.target.value,theme:"sewer",detail:null,focus:null,site:null,
      })}>
        {Object.entries(labels.sewerReview.options).map(([k,label])=><option key={k} value={k}>{label}</option>)}
      </select>
      <span>{query.sewerReview==="incomplete" ? "Missing evidence prevents a full comparison. A site can also have separate flagged records." :
        "Review unusual source values and differences from historical ground. A flag does not confirm an asset fault."}</span>
      <small>Dots mark addresses. Checks cover each whole site, including shared lots. Branches within 2 m, other records within 30 m.</small>
      <small>{first.sewerArchive.provider} · Local review only</small>
    </div>}
    {archive && <div className={styles.selectionSummary}>
      <strong>{sameDates ? dates.map(c=>dateLabel(c.acquired)).join(" and ") : "Two photo dates"}</strong>
      {query.photoReview ? <span>Review opens the largest matching patch. The map shows only matching points. Check both dates before drawing conclusions.</span> :
        <><span>Overlap is the share of each lot visible on both dates. The compared area excludes possible shadow and glare.</span>
          <small>Across the district, {format(archive.fullSites)} of {format(archive.coveredSites)} sites with paired photos have full overlap.</small></>}
      <select aria-label="Photo review" value={query.photoReview??""} onChange={e=>changeQuery({
        photoReview:e.target.value||null,minPhotoPercent:String(query.minPhotoPercent??0),theme:"photos",detail:null,focus:null,site:null,
      })}>
        <PhotoOptions all="All sites with both dates"/>
      </select>
    </div>}
    {byHeat(query) && first.heatIndex && <div className={styles.resultCode}>
      <strong>Neighbourhood heat · {first.heatIndex.year}</strong>
      <small>Each reading compares the pin’s block with the non-urban surface baseline. Lot canopy is estimated separately.</small></div>}
    {control && <div className={styles.resultCode}><strong>{control.code} · {nice(control.name)}</strong>
      <small>Coverage on each whole site. Choose a result to inspect the mapped area.</small></div>}
    <SaveSites query={query}/>
    <div className={styles.pager}>
      <button disabled={!pages.length} onClick={()=>{setCompare(false);setPages(pages.slice(0,-1));}} aria-label="Previous results"><ArrowLeft size={17}/></button>
      <span>{page.totals.sites===1 ? "1 site" : format(start+1)+"–"+format(start+page.results.length)+" of "+format(page.totals.sites)+" sites"}</span>
      <button disabled={!next} onClick={()=>{setCompare(false);if (next) setPages([...pages,next]);}} aria-label="Next results"><ArrowRight size={17}/></button>
    </div>
    {compare ? <CompareSun key={cursor??"first"} page={page} start={start} query={query} close={()=>setCompare(false)}/> : <>
      <button className={styles.compareSun} onClick={()=>setCompare(true)}>
        <Sun size={17}/>Compare roof sun <small>{page.results.length} on this page</small>
      </button>
      <div className={styles.resultList}>{page.results.map(s=>{
        const first=matchingAddress(s,query.streetName);
        const street=addressParts(first.name).street;
        const hydro=page.hydroMatches?.[s.addresses[0].id];
        const drainage=page.drainageMatches?.[s.addresses[0].id];
        const crossing=page.utilityMatches?.[s.addresses[0].id];
        const sewer=page.sewerMatches?.[s.addresses[0].id];
        const photo=s.photoCoverage;
        const review=photo?.review;
        const point=reviewLink(s.addresses[0].id,review,query);
        const subset=review && query.photoReview!=="flagged" ? review.spots.filter(p=>p.kind===query.photoReview) : undefined;
        const row=<button key={s.key} onClick={()=>pick(first.uuid)}>
          <span>{street}{s.addresses.length>1 && " +"+(s.addresses.length-1)}
            {s.heat && <small className={styles.serviceLocation}>
              {s.heat.block && <i aria-hidden style={{background:blockColour(s.heat.block,"heat")}}/>}{pinSummary(s.heat)}
            </small>}
            {s.heat && (query.heatScope==="multiple" || query.heatScope==="partial" || !s.heat.block) &&
              <small>{s.heat.shares.length} {s.heat.shares.length===1 ? "block" : "blocks"} · {share(s.heat.coveragePercent)} of lot</small>}
            {crossing && <small className={styles.serviceLocation}>
              <i aria-hidden style={{background:crossingColour(crossing)}}/>{crossingSummary(crossing)}
            </small>}
            {hydro && <small className={styles.serviceLocation}>
              <i aria-hidden style={{background:drainageColour(hydro)}}/>{layerLabel(page.hydroIndex,hydro.layer)} · {drainageSummary(hydro,query)}
            </small>}
            {drainage && <small className={styles.serviceLocation}>
              <i aria-hidden style={{background:drainageColour(drainage)}}/>{drainageSummary(drainage,query)}
            </small>}
            {sewer && <small className={styles.serviceLocation}>
              <i aria-hidden style={{background:sewerColour(sewer)}}/>{sewerLocations(sewer)}
            </small>}
            {review && <small className={styles.photoDifference}>
              {subset ? <>{format(subset.reduce((n,s)=>n+s.areaM2,0),"m²",2)} · {subset.length} of {review.spots.length} {review.spots.length===1 ? "flag" : "flags"}</> :
                <>{format(review.flaggedM2,"m²",2)} flagged · {review.spots.length} {review.spots.length===1 ? "area" : "areas"}</>}
            </small>}
            {((!s.heat && !hydro && !drainage && !sewer && !crossing) || photo || s.planningMatch || (!s.heat && query.canopyBelow!=null) || query.minStripWidth!=null) &&
            <small>{photo ? format(photo.coveragePercent,"%",2)+" shared · "+(photo.litM2 ? format(photo.litM2,"m²",2)+" compared" : "No usable pixels") :
              s.planningMatch ? s.planningMatch.code+" · "+format(s.planningMatch.percent,"%",2)+" · "+metres(s.planningMatch.areaM2) :
              query.canopyBelow!=null ? "Canopy "+format(s.canopyPercent,"%",2) :
              query.minStripWidth!=null ? "Strip "+format(s.stripWidthM,"m",2)+" wide" :
              <>Flood controls {metres(s.planningM2)}{page.release.study && " · Study "+metres(s.studyM2)}</>}</small>}</span>
          {!photo && !hydro && !drainage && !sewer && !crossing && <strong>{s.heat ? format(s.canopyPercent,"%") : format(s.gradePercent,"%")}<small>{s.heat ? "Lot canopy" : "Slope"}</small></strong>}
        </button>;
        return photo || hydro || drainage || sewer || crossing ? <div key={s.key} className={styles.resultRow}>
          {row}
          <div className={styles.rowLinks}>
            {hydro && <Link prefetch={false} href={hydroLink(first,query)} aria-label={"Inspect Vicmap Hydro at "+street}>
              Vicmap Hydro <ArrowUpRight size={15}/>
            </Link>}
            {drainage && <Link prefetch={false} href={drainageLink(first,query)} aria-label={"Inspect drainage at "+street}>
              Water <ArrowUpRight size={15}/>
            </Link>}
            {crossing && query.utilityLayer && <Link prefetch={false}
              href={serviceLink(first,query,query.utilityLayer,crossing.firstSourceId)} aria-label={"Inspect service crossing at "+street}>
              {sewer ? "Line" : "Inspect"} <ArrowUpRight size={15}/>
            </Link>}
            {sewer && <Link prefetch={false} href={serviceLink(first,query,sewer.firstLayer,sewer.firstSourceId)} aria-label={"Inspect sewer record at "+street}>
              {crossing ? "Levels" : "Inspect"} <ArrowUpRight size={15}/>
            </Link>}
            {photo && <Link prefetch={false} href={point??photoLink(first,query)} aria-label={(point ? "Review differences at " : "Compare photos at ")+street}>
              {point ? "Review" : "Photos"} <ArrowUpRight size={15}/>
            </Link>}
          </div>
        </div> : row;
      })}</div>
    </>}
  </>;
}

export function Exports({data,query}:{data:SiteResults;query:SiteQuery}) {
  const [state,setState]=useState<{count?:number;message?:string}>({});
  const active=useRef<AbortController|null>(null);
  const busy=state.count!=null;
  useEffect(()=>()=>active.current?.abort(),[]);
  async function save(format:"csv"|"geojson"|"layers") {
    const c=new AbortController();
    active.current=c;
    setState({count:0});
    try {
      const file=await selectionExport(query,data,c.signal,count=>setState({count}),format);
      if (c.signal.aborted) return;
      const csv=format==="csv";
      download(file,"addr-"+data.release.district.toLowerCase()+"-"+format+"-"+data.totals.sites+(csv?".csv":".geojson"),
        file.type);
      setState({message:"Download ready for "+data.totals.sites+(data.totals.sites===1 ? " site." : " sites.")});
    } catch(error) {
      if (!c.signal.aborted) setState({message:error instanceof Error ? error.message : "Export failed."});
    }
  }
  const pinned={...query,photoVersion:data.photoArchive?.version,sewerVersion:data.sewerArchive?.version};
  const source=data.utilityIndex?.options.find(s=>s.layer===query.utilityLayer);
  const url=siteUrl({...pinned,snapshot:data.release.version});
  const args=Object.fromEntries(Object.entries(pinned).map(([k,v])=>[k.replace(/[A-Z]/g,m=>"_"+m.toLowerCase()),
    k==="polygon" ? safeRing(String(v)) : v]));
  return <div className={styles.exports}>
    <p>Download every matching site across all pages. The files retain linked addresses, source versions and coverage checks.</p>
    {query.streetName && <p>Use <code>matched_address</code> for the first address on {nice(query.streetName)}. The representative address identifies the whole site.</p>}
    {source && <p className={styles.notice}>Local review only. The <code>utility_</code> fields include site counts and the first
      matching {source.label.toLowerCase()} ID. Utility geometry is excluded. {source.provider} · {source.reuse}</p>}
    {byHeat(query) && data.heatIndex && <p className={styles.notice}>
      The <code>heat_</code> fields describe 2018 block and suburb surfaces at the displayed address. Block shares use the whole lot.
      Missing readings remain blank. The lot’s own canopy estimate is separate.
    </p>}
    {query.hydroLayer && data.hydroIndex && <p className={styles.notice}>
      The <code>hydro_</code> fields include the count, distance and nearest Vicmap record. Open Vicmap Hydro at one site for the shapes. {data.hydroIndex.credit}</p>}
    {byDrainage(query) && data.drainageIndex && <p className={styles.notice}>
      The <code>drainage_</code> fields include whole-site shares{query.waterLayer && ", a feature count and the nearest matching record"}.
      For the shapes open the drainage map at one address. {data.drainageIndex.reuse}</p>}
    {data.sewerArchive && <p className={styles.notice}>The <code>sewer_</code> fields include counts for each lot and the first matching record ID.
      Utility coordinates and levels are excluded. {data.sewerArchive.note}</p>}
    {data.photoArchive && <p>Fields starting with <code>photo_</code> include dates, credits and whole-lot measurements. The files contain no photos.</p>}
    {query.photoReview && <p>Site evidence layers include every review point on each matching lot, with its outline category and area. Verify each point on both dates.</p>}
    {query.planningCode && <p>Fields starting with <code>matched_</code> describe {query.planningCode} across each whole site. Site evidence layers include the merged shape as <code>control</code>.</p>}
    {data.totals.within && <p>Fields starting with <code>within_</code> measure only the area in your drawing. Geometries retain their full extent.</p>}
    {data.release.study && <p className={styles.notice}>Includes Melbourne Water study data for private local review. Redistribution rights are unconfirmed.</p>}
    {([["csv","Site measurements","CSV · one row per site"],["geojson","Site outlines","GeoJSON · one feature per site"],
      ["layers","Site evidence layers","GeoJSON · lots, flood clips, buildings and streets"]] as const).map(([id,title,detail])=>
      <button key={id} disabled={busy || !data.totals.sites} onClick={()=>save(id)}>
        <span>{title}<small>{detail}</small></span><Download size={18}/></button>)}
    {busy && <div className={styles.inlineLinks}><output>Preparing {format(state.count)} of {format(data.totals.sites)} sites</output>
      <button onClick={()=>{active.current?.abort();setState({message:"Download cancelled."});}}>Cancel</button></div>}
    {state.message && <output>{state.message}</output>}
    <h3>Use this selection in code</h3>
    <div className={styles.inlineLinks}><a href={url}>Open API query<ArrowUpRight size={15}/></a>
      <a href={propertyOperation("catalog").path}>API catalogue</a></div>
    <details className={styles.details}><summary>MCP tool call</summary>
      <pre>{JSON.stringify({name:"query_sites",arguments:{...args,snapshot:data.release.version}},null,2)}</pre></details>
    <p>{data.release.credit} Snapshot {data.release.version}.</p>
  </div>;
}
function safeRing(raw:string) {
  try { return JSON.parse(raw); } catch { return raw; }
}
