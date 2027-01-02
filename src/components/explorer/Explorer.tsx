"use client";

import { Loading } from "../suburbs/MapNotice";
import { useEffect, useState } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import Link from "next/link";
import dynamic from "next/dynamic";
import { ChartNoAxesCombined, Map as MapIcon } from "lucide-react";
import { daylightFonts } from "@/lib/daylight-fonts";
import SiteHeader from "../shell/SiteHeader";
import AddressTop from "../property/AddressTop";
import AddressSearch from "../property/AddressSearch";
import { changeQuery, comparisonFor, comparisonLink, metricLayer, resetFilters } from "@/lib/explorer/display";
import { LAYERS, METRICS, type AreaRow, type Layer, type Metric, type PropertyData } from "@/lib/explorer/types";
import { sitesLink, DISTRICT, explorerLink, SAMPLE_ADDRESS as sample } from "@/lib/explorer/street";
import PropertyView from "./PropertyView";
import type { Packet } from "@/lib/scenarios/packet";
import { byDrainage, clearFilters, selectionFilters } from "@/lib/sites/types";
import type { HistoryPacket } from "@/lib/history/types";
import ScenarioView from "./ScenarioView";
import AreaView from "./AreaView";

const DesignView=dynamic(()=>import("../design/DesignView"),{loading:()=> <div className="ex-message"><Loading text="Opening site design…"/></div>});
const SitesView=dynamic(()=>import("../sites/SitesView"),{loading:()=> <div className="ex-bounds ex-message"><Loading text="Opening the district…"/></div>});

const PhotoHistory=dynamic(()=>import("./PhotoHistory"),{loading:()=> <div className="ex-message"><Loading text="Opening photo history…"/></div>});

type ViewData=PropertyData & {scenarios?:Packet;dates?:HistoryPacket};

async function load(url: string, signal: AbortSignal) {
  const response = await fetch(url,{signal,cache:"no-store"});
  const result = await response.json();
  if (!response.ok) throw Error(result.error || "This address could not be loaded.");
  return result as ViewData;
}

function addressProfile(params: Pick<URLSearchParams,"get"|"has">) {
  const id = params.get("address");
  const profile = new URLSearchParams();
  profile.set("address",id ?? String(sample.id));
  if (id===null || params.has("addressUuid")) profile.set("addressUuid",params.get("addressUuid") ?? sample.uuid);
  if (params.has("addressName")) profile.set("addressName",params.get("addressName") ?? "");
  return profile;
}

function Property({ query,layer,selection,onArea }: { query:string; layer:Layer; selection:string; onArea:(area:string)=>void }) {
  const view=useSearchParams().get("view");
  const scenarios=view==="scenarios",history=view==="history";
  const [state,setState] = useState<{ query:string; canonical?:string; data?:ViewData; error?:string; preview?:boolean }>();
  const current = state && (state.query===query || state.canonical===query) ? state : undefined;
  const { data,error } = current ?? {};
  // A quick register preview can resolve the address before the detailed read.
  // Keep the original request alive when its canonical URL replaces the input.
  const requested = current?.query ?? query;
  const finished = !!current && !current.preview;
  const pending = !finished;
  const [attempt,setAttempt] = useState(0);
  useEffect(() => {
    if (finished) return;
    const controller = new AbortController();
    const url = "/api/explore?"+requested+(scenarios ? "&scenarios=1" : history ? "&history=1" : "");
    const { signal } = controller;
    let complete = false;
    const show = (value:ViewData,preview:boolean) => {
      if (signal.aborted || complete) return;
      complete = !preview;
      const identity = { address:String(value.address.id), addressUuid:value.address.uuid };
      const canonical = new URLSearchParams(identity).toString();
      setState({query:requested,canonical,data:value,preview});
      // A late result may arrive between the next navigation and effect
      // cleanup. Never write its UUID over a new address or view.
      const p = new URLSearchParams(window.location.search);
      if (window.location.pathname!=="/explore" || p.get("view")!==view ||
          addressProfile(p).toString()!==requested) return;
      onArea(value.address.uuid.startsWith("vicmap-addr-") ? DISTRICT : value.address.suburb ?? "ALL");
      if (p.has("address") && requested!==canonical) {
        changeQuery({ ...identity,addressName:null },true,window.location.hash);
      }
    };
    const timer = setTimeout(() => {
      if (!complete) void load(url+"&preview=1",signal).then(value=>show(value,true)).catch(()=>{});
    },220);
    queueMicrotask(async () => {
      if (signal.aborted) return;
      try {
        show(await load(url,signal),false);
      } catch (reason) {
        if (signal.aborted) return;
        complete = true;
        setState(previous=>({query:requested,...(previous?.query===requested && {
          canonical:previous.canonical,data:previous.data,
        }),error:reason instanceof Error ? reason.message : "This property is unavailable."}));
      }
    });
    return () => { controller.abort(); clearTimeout(timer); };
  },[requested,attempt,finished,onArea,scenarios,history,view]);
  return <>
    {error && <div role="alert" className="ex-message"><h2>{data ? "Showing the property register" : "Property unavailable"}</h2>
      <p>{error}</p><button type="button" className="ex-btn" onClick={() => { setState(undefined); setAttempt(n=>n+1); }}>Try again</button>
      <Link href={explorerLink(sample,"street")}>View 27 Cambridge Road</Link></div>}
    {data && history ? <PhotoHistory key={data.address.uuid} data={data} packet={data.dates} pending={pending}/>
      : data && scenarios ? <ScenarioView key={data.address.uuid} data={data} packet={data.scenarios} pending={pending}/>
      : data ? <PropertyView key={data.address.uuid} data={data} layer={layer} selection={selection} pending={pending}/>
      : pending && <div className="ex-busy" role="status"><h2>Opening the property…</h2><div/><section/></div>}
  </>;
}

export default function Explorer() {
  const params = useSearchParams();
  const router = useRouter();
  const area = params.get("view")==="area";
  const sites = params.get("view")==="sites";
  const design = params.get("view")==="design";
  const scenarios = params.get("view")==="scenarios";
  const history = params.get("view")==="history";
  const returnTheme=history && (params.has("photoReview") || params.has("minPhotoPercent")) ? "photos" :
    design && byDrainage(params) &&
      (params.get("tool")==="water" || !(params.has("utilityLayer") || params.has("sewerReview"))) ? "drainage" :
    design && params.has("utilityLayer") ? "utilities" : design && params.has("sewerReview") ? "sewer" : undefined;
  const id = params.get("address");
  const profile = addressProfile(params);
  const tab = params.get("layer") ?? (id===null ? "street" : "overview");
  const layer = Object.hasOwn(LAYERS,tab) ? tab as Layer : "overview";
  const rawMetric = params.get("metric") ?? "strip";
  const metric = Object.hasOwn(METRICS,rawMetric) ? rawMetric as Metric : "strip";
  const [picked,setPicked] = useState<AreaRow>();
  const [locality,setLocality]=useState("MOOROOLBARK");
  const official = profile.get("addressUuid")?.startsWith("vicmap-addr-");
  const target = area && picked ? new URLSearchParams({address:String(picked.id),addressUuid:picked.uuid}) : profile;
  const currentSite=area ? picked?.uuid : (locality==="MOOROOLBARK" || official) ? profile.get("addressUuid")??undefined : undefined;
  const targetLayer = area ? metricLayer(metric) : layer;
  const map = area && !picked && id===null ? "/map" : "/map?"+target+(targetLayer==="street" ? "&street=1" : "");
  const search=<AddressSearch onSelect={(lat,lon,addressId,identity) => {
          if (!addressId) return router.push("/map?"+new URLSearchParams({lat:String(lat),lon:String(lon)}));
          if (sites) {
            changeQuery({site:identity?.uuid??String(addressId),focus:"site",panel:null,address:String(addressId),addressUuid:identity?.uuid??null});
            return;
          }
          changeQuery({ ...resetFilters,origin:null,...(returnTheme && clearFilters),service:null,photoSpot:null,photoComparison:null,photoView:null,planting:null,treeView:null,historicalHeights:null,address:String(addressId),addressUuid:identity?.uuid ?? null, addressName:identity?.name ?? null,
            view:design ? "design" : scenarios ? "scenarios" : history ? "history" : null,suburb:null,metric:null,layer:scenarios || design || history ? null : targetLayer,item:null,cover:null });
          window.scrollTo(0,0);
        }}/>;
  const ways=!sites && <>
    {returnTheme ? <Link className="ex-text" href={"/explore?view=sites&theme="+returnTheme+"&panel=results&"+selectionFilters(params)}>
      {returnTheme==="drainage" ? "Drainage results" : returnTheme==="photos" ? "Photo results" : returnTheme==="utilities" ? "Service results" : "Sewer results"}</Link> :
      <Link className="ex-text ex-site-link" href={sitesLink(currentSite)}>Show in Find sites</Link>}
    {area ? <button type="button" disabled={!picked} onClick={()=>{
      if (picked) router.push(comparisonLink(picked,metric));
    }}>Open site</button> : <button type="button" onClick={() => changeQuery({
      ...resetFilters, view:"area", metric:scenarios ? params.get("scenario")==="heat" ? "canopy" : params.get("scenario")==="wind" ? "grade" : "planningOverlap"
        : params.has("metric") && metricLayer(metric)===layer ? metric : comparisonFor[layer],
      suburb:official ? DISTRICT : locality,
    })}>
      <ChartNoAxesCombined size={16} aria-hidden/>Compare sites
    </button>}
    {area && <Link href={map} className="ex-btn ex-map-link" aria-label="Map"><MapIcon size={17} aria-hidden/><span>Map</span></Link>}
  </>;
  return <div className={daylightFonts+(sites ? " explorer ex-sites" : history ? " explorer ex-history" :
    area || design || scenarios ? " explorer" : " explorer ex-property")}>
    <SiteHeader active={sites ? "Find sites" : "Property"} search={search} tools={sites && <>
      <Link className="ex-btn ex-compare-sites" href="/explore?view=area&suburb=MOOROOLBARK-VICMAP" aria-label="Compare sites">
        <ChartNoAxesCombined size={16} aria-hidden/><span>Compare sites</span></Link>
    </>}/>
    {area && <div className="ex-header"><div className="ex-bounds"><Link className="ex-section" href="/explore">Explorer</Link><nav aria-label="Explore">{ways}</nav></div></div>}
    {!sites && !area && <AddressTop at={history ? "photos" : "tools"} id={profile.get("address")!} uuid={profile.get("addressUuid") ?? undefined} origin={params.get("origin")} map={map}/>}
    <main className={sites ? "ex-district" : "ex-bounds"}>
      {!sites && !area && <nav className="ex-ways" aria-label="Across the district">{ways}</nav>}
      {sites ? <SitesView/> : design ? <DesignView key={profile.toString()} addressKey={profile.get("addressUuid") || profile.get("address")!}/>
        : area ? <AreaView key={metric+"-"+params.get("suburb")} metric={metric} onSelection={setPicked}
        suburb={params.get("suburb") ?? "MOOROOLBARK"}/>
        : <Property key={scenarios ? "scenarios" : history ? "history" : "property"} onArea={setLocality} query={profile.toString()} layer={layer} selection={params.get("item") ?? ""}/>}
    </main>
  </div>;
}
