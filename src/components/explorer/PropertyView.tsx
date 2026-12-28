import { Fragment, useEffect, useRef, useState, type ReactNode } from "react";
import { Loading } from "../suburbs/MapNotice";
import Link from "next/link";
import Discuss from "../community/Discuss";
import dynamic from "next/dynamic";
import { useSearchParams } from "next/navigation";
import { GroundPanel } from "../ground/GroundView";
import { useGround } from "../ground/useGround";
import { clearGround, enabled, groundChanges, groundOptions } from "@/lib/ground/view";
import type { GroundQuery } from "@/lib/ground/types";
import { returnToSuburb } from "@/lib/suburbs/links";
import { useRoofPlan } from "@/lib/sites/client";
import { ArrowUpRight, Box, Boxes, DraftingCompass, ChartNoAxesCombined, Check, Copy, Download, House, Images, LandPlot, MapPinned, Mountain, Route, ScanLine, Search, Trees, TreePine, Waves } from "lucide-react";
import { historyLink } from "@/lib/history/links";
import { addressParts, changeQuery, comparisonFor, defaultItem, filterLayer, format, mapLink, metricLayer, nice, resetFilters, saveGeometry, saveItems } from "@/lib/explorer/display";
import { activeProfile, ELEVATION_SOURCE } from "@/lib/elevation";
import { colour } from "@/lib/explorer/plan";
import { scenarioLink } from "@/lib/scenarios/types";
import { DISTRICT, designLink, explorerLink, LICENCE, RESERVE_SOURCE, ROAD_SOURCE } from "@/lib/explorer/street";
import { LAYERS, METRICS, type Item, type Layer, type Metric, type PropertyData } from "@/lib/explorer/types";
import { VICMAP_TREES } from "@/lib/map-estimates/types";
import { StormwaterOverview } from "../property/Stormwater";
import { PinWarning } from "../property/PinCheck";
import NearbyPlan from "../property/NearbyPlan";
import { ServiceAreas } from "../property/ServiceAreas";
import { markUfi, selectedMark } from "../property/SurveyMarks";
import Insights, { Facts } from "./Insights";
import Plan from "./Plan";
import DataAccess from "./DataAccess";
import RecordDialog from "../records/RecordDialog";
import { ClipboardList } from "lucide-react";
import PropertyEvidence from "./PropertyEvidence";

const Studio = dynamic(()=>import("../Deep3DStudio"),{ssr:false,loading:()=> <Loading text="Opening 3D Studio…"/>});

const layerIcons={overview:House,street:Route,elevation:Mountain,roofs:Boxes,trees:Trees,ground:LandPlot,objects:ScanLine,survey:TreePine};
const metricLabels: Record<Layer,string> = {
  elevation:"land slopes",street:"nature strips",overview:"site areas",trees:"canopy cover",survey:"survey counts",objects:"solar detections",ground:"possible pools",roofs:"aerial roofs",
};

// These views live in the same Explorer. Move the URL and selection together,
// including when only the fast register preview has loaded. Modified clicks
// still open the real link in another tab.
function ViewLink({href,className,children}:{href:string;className?:string;children:ReactNode}) {
  return <Link href={href} className={className} prefetch={false} onNavigate={event=>{
    event.preventDefault();
    window.history.pushState(null,"",href);
    window.scrollTo(0,0);
  }}>{children}</Link>;
}

function FeatureList({ data, items, selected, select, preview, layer }: {
  data:PropertyData; items:Item[]; selected?:Item; select:(id:string)=>void; preview:(id?:string)=>void; layer:Layer;
}) {
  const [query,setQuery] = useState("");
  const [scope,setScope] = useState("all");
  const [sort,setSort] = useState("default");
  const terrain=layer==="elevation";
  const search=query.toLowerCase().trim();
  const filtered=items.filter(i=>{
    if (scope==="strip" && !(i.group==="street" || i.kind==="streetPoint" || (i.stripShare ?? 0) > 0)) return false;
    if (scope==="lot" && !(i.group==="lot" || i.kind==="lotPoint" || (i.lotShare ?? 0)>0)) return false;
    return !search || [i.label,i.source,i.scene,i.object,i.group,...(i.facts??[]).map(f=>f.value)].some(v=>String(v??"").toLowerCase().includes(search));
  });
  if (sort==="height" || sort==="area") filtered.sort((a,b)=>(b[sort]??-1)-(a[sort]??-1));
  const tree = layer==="trees";
  const title = layer==="overview" ? "All features" : layer==="street" ? "Street features" : LAYERS[layer];
  return <section className="ex-records" aria-label="Explore features">
    <div className="ex-section-head">
      <h2>{title} <span>{filtered.length}</span></h2>
      <div className="ex-downloads">
        <button type="button" disabled={!filtered.length} onClick={()=>saveItems(data,filtered)}><Download size={15}/> CSV</button>
        <button type="button" disabled={!filtered.length} onClick={()=>saveGeometry(data,filtered)}>GeoJSON</button>
      </div>
    </div>
    <div className="ex-filters">
      <label className="ex-filter"><Search size={16}/><input aria-label="Filter features" placeholder="Filter by feature or source" type="search" value={query} onChange={e=>setQuery(e.target.value)}/></label>
      {!terrain && <><select aria-label="Location" value={scope} onChange={e=>setScope(e.target.value)}>
        <option value="all">All locations</option><option value="lot">On the lot</option><option value="strip">On the strip</option>
      </select>
      <select aria-label="Sort features" value={sort} onChange={e=>setSort(e.target.value)}>
        <option value="default">Original order</option><option value="height">Tallest first</option><option value="area">Largest first</option>
      </select></>}
    </div>
    {filtered.length ? <div className="ex-scroll">
      <table className="ex-table">
        <thead><tr><th>Feature</th><th>Source</th>
          {terrain ? <><th>Elevation (AHD)</th><th>Length</th></> : <>
            <th>Plan area</th><th>Height</th>
            {tree ? <><th>Photo trial</th><th>Nearby trial</th><th>LiDAR</th></> : <><th>Width</th><th>Length</th></>}
          </>}</tr></thead>
        <tbody onMouseLeave={()=>preview()}>{filtered.map(i=><tr key={i.key} data-active={i.key===selected?.key}
          onMouseEnter={()=>preview(i.key)} onClick={()=>select(i.key)}>
          <td><button type="button" aria-pressed={selected?.key===i.key}>
            <i style={{background:colour(i)}}/>{i.label}</button></td><td>{i.source}</td>
          {terrain ? <>
            <td>{i.facts?.map(f=>format(Number(f.value),"m")).join(" to ")}</td>
            <td>{format(i.length,"m")}</td>
          </> : <>
            <td>{format(i.area,"m²")}</td><td>{format(i.height,"m")}</td>
            {tree ? <><td>{format(i.trial?.one.aerial,"m")}</td><td>{format(i.trial?.nearby.aerial,"m")}</td>
              <td>{format(i.reference?.height,"m")}</td></> : <><td>{format(i.width,"m")}</td><td>{format(i.length,"m")}</td></>}
          </>}
        </tr>)}</tbody>
      </table>
    </div> : <p className="ex-note">No features match this filter. <button type="button" className="ex-text" onClick={()=>{setQuery("");setScope("all");}}>Clear filters</button></p>}
    <p className="ex-note">Select a row to locate it on the plan. {terrain
      ? "Each contour follows one ground level. Profiles run from A to B."
      : "Areas describe whole outlines and can overlap. A dash means no supported value."}</p>
  </section>;
}

function Sources({ data,ground }: { data:PropertyData; ground?:Omit<GroundQuery,"key"> }) {
  return <section className="ex-sources" aria-label="Sources and coverage">
    <details>
      <summary>Sources, coverage and limitations</summary>
      <p>Measurements are estimates for visual comparison. A site can serve several addresses. A mapped boundary does not establish ownership of trees or street features.</p>
      {data.status && <p>Register result · {nice(data.status.replaceAll("_"," "))} · {data.titles.join(", ") || "No matched title"}</p>}
      {data.district && <p><a href={"/mooroolbark?pfi="+data.district.pfi}>Vicmap address {data.district.pfi}</a>
        {data.district.zoneCodes?.length ? " · Planning zones "+data.district.zoneCodes.join(", ") : ""}</p>}
      {data.canopy && <p>The selected tree scan covers {format(data.canopy.coverage*100,"%")} of the lot. {data.canopy.crowns===1 ? "1 crown outline overlaps" : data.canopy.crowns+" crown outlines overlap"} it and {data.canopy.centres===1 ? "1 centre is" : data.canopy.centres+" centres are"} inside.
        {data.canopy.fullScans>1 && " Counts range from "+data.canopy.minCrowns+" to "+data.canopy.maxCrowns+" across "+data.canopy.fullScans+" complete photos."}</p>}
      {data.elevation && <p><a href={ELEVATION_SOURCE}>Vicmap Elevation</a> © State of Victoria, Department of Transport and Planning, <a href={LICENCE}>CC BY 4.0</a>.
        Ground estimates use historical Melbourne Water contours and spot heights. Roof and tree heights are relative to ground. Their tops are excluded from the elevation range.</p>}
      {data.street.length>0 && <>
        <p>Street-facing edges follow <a href={RESERVE_SOURCE}>Vicmap road reserves</a> alongside <a href={ROAD_SOURCE}>mapped roads and trails</a>.
          The estimated extent ends where an aerial photo shows a sustained transition to the road. A bend, parked car or shadow can move or hide that edge.
          Visible paving bands suggest paths and crossings. Gaps may include unrecognised paving.</p>
        {data.street.map((s,i)=><p key={i}>{nice(s.name)} · Road {s.roadId} · Reserve {s.reserveIds.join(", ")}.
          {s.strip ? " "+format(100*s.strip.support,"%")+" of sampled cross-sections support the estimated road edge. This measures agreement within the image." : " No reliable width."}</p>)}
        <p>Local photo measurements use Vicmap Basemaps aerial imagery © State of Victoria, Department of Transport and Planning. Capture date unavailable. Displayed scene photos may be from a different flight.</p>
      </>}
      {(data.metrics.survey!=null || data.canopy) && <p><a href={VICMAP_TREES}>Vicmap Tree Urban</a> positions are from 2019. Heights derive from 2017–18 LiDAR.
        A point and a crown are separate observations. A historical match requires an isolated point near the crown centre and a similar size.</p>}
      {data.photos.length>0 && <p>Available photos · {data.photos.map(p=>p.scene+" ("+p.provider+")").join(", ")}.</p>}
      {data.sources.length>0 && <ul>{data.sources.map(s=><li key={s.sha256}><a href={s.url}>{s.provider}</a> · {s.date.slice(0,10)}</li>)}</ul>}
      {data.address.state==="VIC" && <p>Vicmap Property, Transport and Tree Urban © State of Victoria, Department of Transport and Planning · <a href={LICENCE}>CC BY 4.0</a>. addr intersects these sources with property outlines and aerial estimates.</p>}
    </details>
    {data.saved.length>0 && <details><summary>Earlier address analysis</summary>
      <p>These figures belong to an earlier saved analysis. The current map can use a different roof outline or photo.</p><Facts facts={data.saved}/></details>}
    <DataAccess key={ground ? "ground" : "address"} uuid={data.address.uuid} ground={ground}/>
    {data.study && <a className="ex-text" href="/explore/study">Read the tree height study <ArrowUpRight size={15}/></a>}
  </section>;
}

export default function PropertyView({ data,layer,selection,pending }: { data:PropertyData; layer:Layer; selection:string; pending:boolean }) {
  const { address } = data;
  const [hover,setHover] = useState<string>();
  const [copied,setCopied] = useState("");
  const [studio,setStudio] = useState(false);
  const [probe,setProbe] = useState<{key:string; sample:number}>();
  const params = useSearchParams();
  const groundSettings=groundOptions(params);
  const showGround=layer==="elevation" && (enabled(groundSettings) || params.get("groundView")==="1");
  const ground=useGround(showGround && !pending ? address.uuid : undefined,groundSettings,
    o=>changeQuery({...groundChanges(o),groundView:enabled(o) ? null : "1"},true),data.elevation?.version);
  const cover = params.get("cover")==="1";
  const roof=useRoofPlan(!pending && layer==="roofs" && data.items.some(i=>i.kind==="primary") ? address.uuid : undefined);
  const measure = params.get("metric") as Metric | null;
  const metric = measure && Object.hasOwn(METRICS,measure) && metricLayer(measure)===layer ? measure : undefined;
  const panel = useRef<HTMLDivElement>(null);
  const canShowNearby=!pending && !!(data.stormwater || data.surroundings);
  const hasNearbyTab=canShowNearby && !!data.items.length;
  const showNearby=canShowNearby && layer==="overview" && (!data.items.length || params.get("nearby")==="1");
  const tabs = useRef<HTMLElement>(null);
  useEffect(() => {
    const bar = tabs.current;
    const active = bar?.querySelector<HTMLButtonElement>('[aria-pressed="true"]');
    if (!bar || !active) return;
    const left = active.getBoundingClientRect().left - bar.getBoundingClientRect().left;
    if (left<0 || left+active.offsetWidth>bar.clientWidth) {
      bar.scrollLeft += left - (bar.clientWidth-active.offsetWidth)/2;
    }
  },[layer,showGround,showNearby]);
  const items = filterLayer(data.items,layer);
  const chosen = data.items.find(i=>i.key===selection);
  const measured = metric && data.metrics[metric]!=null ? metric : undefined;
  const selected = chosen ?? defaultItem(items,layer,measured);
  const ufi=layer==="elevation" && (!selected || selected.group==="elevation") ? markUfi(params.get("markUfi")) : undefined;
  const mark=!pending && ufi && data.surveyMarks ? selectedMark(data.surveyMarks,ufi) : undefined;
  const profile=activeProfile(data.elevation,selected?.key);
  const profileKey=address.uuid+"/"+profile?.ends.join();
  const last=(profile?.samples.length ?? 1)-1;
  const sample=probe?.key===profileKey ? Math.min(probe.sample,last) : Math.round(last/2);
  const drains=!pending && layer==="overview" ? data.stormwater : undefined;
  const official = address.uuid.startsWith("vicmap-addr-");
  const { street,place }=addressParts(address.full_address);
  const go = (next:Layer,nearby=false) => {
    setHover(undefined);
    changeQuery({...clearGround,groundView:null,layer:next,item:null,metric:null,markUfi:null,nearby:nearby ? "1" : null});
  };
  const select = (key:string) => { setHover(undefined);changeQuery({item:key,markUfi:null},true); };
  const chooseRow = (key:string) => {
    select(key);
    const box = panel.current?.getBoundingClientRect();
    if (box && (box.top<0 || box.bottom>window.innerHeight)) panel.current?.scrollIntoView({block:"start"});
  };
  const compare = (metric:Metric) => {
    changeQuery({...resetFilters,view:"area",metric,suburb:official ? DISTRICT : address.suburb ?? "ALL"});
    window.scrollTo(0,0);
  };
  const available = (Object.keys(METRICS) as Metric[]).filter(key=>data.metrics[key]!=null);
  const copy = async () => {
    const link=new URL(window.location.href);
    if(showGround && ground.data)link.searchParams.set("groundVersion",ground.data.version);
    try { await navigator.clipboard.writeText(link.href);setCopied("Copied"); }
    catch { setCopied("Use address bar"); }
    setTimeout(()=>setCopied(""),2600);
  };
  return <>
    {params.get("record") === "1" && <RecordDialog key={address.uuid} uuid={address.uuid}
      initial={params.get("recordField") || params.get("recordFeature") ? undefined : showGround ? "runoff" : layer}
      field={params.get("recordField") || undefined} feature={params.get("recordFeature") || undefined}/>}
    {data.locality && <nav className="ex-suburb" aria-label="Property location">
      <Link href="/suburbs">Suburbs</Link><span>/</span>
      <Link href={"/suburbs?state="+data.locality.state}>{data.locality.state}</Link><span>/</span>
      <Link prefetch={false} href={returnToSuburb(data.locality,address.uuid,params.get("origin"))}>{data.locality.name}</Link>
      <Discuss place={address.uuid} label="Discuss property" variant="ex-discuss" includeBrief/>
      <Link prefetch={false} href={"/reports/"+address.uuid+(params.has("origin") ? "?"+new URLSearchParams({origin:params.get("origin")!}) : "")}>
        Property report <ArrowUpRight size={14}/></Link>
    </nav>}
    <div className="ex-title">
      <div><h1>{street}</h1>
        <p>{place || [nice(address.suburb??""),address.state,address.postcode].join(" ")}
          {data.pinCount>1 && " · Shared location"}
          {official && <> · <Link href={"/mooroolbark/map?pfi="+address.id}>Vicmap {address.id}</Link></>}
          {data.items.some(i=>i.group==="lot") && <ViewLink className="ex-photo-link" href={historyLink(address,params.get("origin"))}>
            <Images size={16} aria-hidden/>Photo history <ArrowUpRight size={14} aria-hidden/>
          </ViewLink>}
          {pending && <span className="ex-status" role="status">Loading photo details…</span>}
        </p>
      </div>
      <div className="ex-actions">
        <button className="ex-btn" type="button" onClick={()=>changeQuery({record:"1",recordField:null,recordFeature:null},true)}><ClipboardList size={16}/>Property record</button>
        {address.suburb?.toUpperCase()==="MOOROOLBARK" && data.items.some(i=>i.kind==="lot") &&
          <ViewLink className="ex-btn" href={designLink(address)}><DraftingCompass size={16}/>Site design</ViewLink>}
        <ViewLink className="ex-btn" href={scenarioLink(address,layer==="trees" ? "heat" : "flood")}><Waves size={16}/>Scenarios</ViewLink>
        <button type="button" className="ex-btn" onClick={copy}>{copied ? <Check size={16}/> : <Copy size={15}/>}{copied || "Copy link"}</button>
        {(layer==="survey" || layer==="trees") && data.items.some(i=>i.group==="survey" && i.height!=null) &&
          <Link className="ex-btn" href={mapLink(data)+"&treeSurvey=1"}>Historical heights in 3D</Link>}
        {showGround ? null : !official && !data.items.length && !pending ? <Link className="ex-btn" href={mapLink(data)}>View on map</Link>
          : !official ? <Link className="ex-btn ex-primary" href={mapLink(data,true,layer==="street" && !!data.street.length,layer==="elevation")}><Box size={17}/>3D Studio</Link>
          : data.studio ? <button type="button" className="ex-btn ex-primary" onClick={()=>setStudio(true)}><Box size={17}/>3D Studio</button>
          : <Link className="ex-btn" href={"/mooroolbark?pfi="+address.id}>District record</Link>}
      </div>
    </div>
    <PinWarning check={data.pinCheck} address={address} nearby={showNearby} compare={canShowNearby}/>
    {data.other.length>0 && <label className="ex-units">Addresses at this point
      <select value="" onChange={e=>{ const unit = data.other.find(r=>String(r.id)===e.target.value); if(unit) changeQuery({...clearGround,groundView:null,address:String(unit.id), addressUuid:unit.uuid, item:null,markUfi:null,siteOutline:null,vicmapFeature:null,vicmapVersion:null,vicmapScope:null,vicmapPeer:null}); }}>
        <option value="">{street}</option>{data.other.map(r=><option value={r.id} key={r.id}>{addressParts(r.name).street}</option>)}
      </select>
    </label>}
    <nav ref={tabs} className="ex-tabs" aria-label="Property layers">
      {(Object.keys(LAYERS) as Layer[]).map(key=>{
        const Icon=layerIcons[key];
        return <Fragment key={key}>
        <button type="button" aria-pressed={!showGround && layer===key && !(hasNearbyTab && showNearby)} onClick={()=>go(key)}>
          <Icon size={16} aria-hidden/>{LAYERS[key]}
        </button>
        {key==="street" && (data.elevation || showGround) && <button type="button" aria-pressed={showGround}
          onClick={()=>{if(!showGround)changeQuery({...clearGround,layer:"elevation",item:null,metric:null,markUfi:null,nearby:null,
            section:data.street.length ? "1" : null,runoff:data.street.length ? null : "1"});}}><Waves size={16} aria-hidden/>Street &amp; runoff</button>}
        {key==="overview" && hasNearbyTab && <button type="button" aria-pressed={showNearby} onClick={()=>go("overview",true)}><MapPinned size={16} aria-hidden/>Nearby</button>}
      </Fragment>})}
    </nav>
    {showGround ? <GroundPanel control={ground} property={data}/> : <>
    {metric && !pending && <details className="ex-from-area" key={metric}>
      <summary>{METRICS[metric][0]} <b>{data.metrics[metric]==null ? "Unknown" : format(data.metrics[metric],METRICS[metric][1])}</b></summary>
      <p className="ex-note">{METRICS[metric][2]}</p>
    </details>}
    <div className="ex-board" ref={panel} id="property-detail">
      {showNearby ? <NearbyPlan key={address.uuid} data={data} mapUrl={mapLink(data)}/> : <>
      {data.items.length || pending || layer==="elevation" || measured==="solar" || measured==="pool" ? <Insights ufi={ufi} sample={sample} inspect={sample=>setProbe({key:profileKey,sample})} data={data} item={selected} layer={layer} explicit={!!chosen || selected?.kind==="path" || selected?.kind==="crossing"} select={select} go={go} pending={pending} metric={measured}/> :
        <section className="ex-insights ex-none"><h2>Address only</h2><p>No site or photo outlines are linked to this address. Try another address or browse the available coverage.</p>
          <Link className="ex-text" href={explorerLink({id:29790},"street")}>View 27 Cambridge Road <ArrowUpRight size={15}/></Link></section>}
      {data.items.length || mark ? <Plan key={layer} mark={mark} roof={layer==="roofs" ? roof : undefined} profilePoint={last ? sample/last : 0} data={data} selected={selected} layer={layer} onSelect={select} hover={hover} cover={cover && layer==="street"}/> :
        <div className="ex-blank"><span>{pending ? "Loading the site…" : "No mapped outlines"}</span></div>}
      </>}
    </div>
    <div className="ex-meta">
      {showNearby ? <p>Distances are from the address pin.{!data.items.length && " There is no verified site outline for this address."}
        {data.surroundings && " Vicmap © State of Victoria."}{drains && " Stormwater © City of Melbourne."}</p> : layer==="street" && data.street.some(s=>s.strip?.grid) ? <label className="ex-cover">
        <input type="checkbox" checked={cover} onChange={e=>changeQuery({cover:e.target.checked ? "1" : null},true)}/> Show surface detail
        {cover && <><i/>Green cover<i/>Dark or obscured</>}
      </label> : layer==="roofs" && roof.sunlight ? <label className="ex-cover">
        <input type="checkbox" checked={roof.visible} onChange={e=>roof.show(e.target.checked)}/>Show roof sunlight
      </label> : <p>{layer==="trees" && data.canopy ? data.canopy.crowns+(data.canopy.crowns===1 ? " crown overlaps" : " crowns overlap")+" the lot · "+data.canopy.centres+(data.canopy.centres===1 ? " centre inside" : " centres inside") :
        layer==="elevation" && data.elevation ? "Contour labels are metres above Australian Height Datum." :
        layer==="street" ? "Aerial estimates only. The nature strip is excluded from the lot area." : "Estimates vary by photo and available coverage."}</p>}
      {showNearby ? hasNearbyTab && <button type="button" className="ex-text" onClick={()=>go("overview")}>Back to site plan</button> :
        <button type="button" className="ex-text" onClick={()=>compare(comparisonFor[layer])}>
        <ChartNoAxesCombined size={16}/>Compare {metricLabels[layer]}<ArrowUpRight size={15}/></button>}
    </div>
    {drains && !showNearby && <StormwaterOverview data={drains} mapUrl={mapLink(data)}/>}
    {!pending && layer==="overview" && data.serviceAreas && <ServiceAreas data={data.serviceAreas} mapUrl={mapLink(data)}/>}
    {!pending && <PropertyEvidence data={data} layer={layer} roof={roof}/>}
    </>}
    {available.length>0 && <details className="ex-measures" key={"metrics-"+layer} open={layer==="overview"}>
      <summary>Compare this property <span>{available.length} {available.length===1 ? "measurement" : "measurements"}</span></summary>
      <div>{available.map(key=>{
        const [name,unit,definition]=METRICS[key];
        return <button type="button" key={key} onClick={()=>compare(key)} title={definition}>
          {name}<b>{format(data.metrics[key],unit)}</b><ArrowUpRight size={15} aria-hidden/>
        </button>;
      })}</div>
      <p className="ex-note">Select a measurement to compare it with nearby addresses. Registered outlines can differ from the model selected in 3D.</p>
    </details>}
    {!showGround && items.length>0 && <FeatureList key={layer} data={data} items={items} selected={selected} select={chooseRow} preview={setHover} layer={layer}/>}
    {data.warnings.map(w=><p className="ex-note" key={w}>{w}</p>)}
    <Sources data={data} ground={showGround && ground.data ? ground.query : undefined}/>
    {studio && data.studio && <Studio {...data.studio} initialVintage="google-latest" onClose={()=>setStudio(false)}/>}
  </>;
}
