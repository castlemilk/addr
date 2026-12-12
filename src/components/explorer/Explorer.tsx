"use client";

import { useEffect, useState } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import Link from "next/link";
import { ChartNoAxesCombined, Layers3, Map as MapIcon } from "lucide-react";
import AddressSearch from "../property/AddressSearch";
import { changeQuery, comparisonFor, comparisonLink, metricLayer, resetFilters } from "@/lib/explorer/display";
import { LAYERS, METRICS, type AreaRow, type Layer, type Metric, type PropertyData } from "@/lib/explorer/types";
import { DISTRICT, explorerLink, SAMPLE_ADDRESS as sample } from "@/lib/explorer/street";
import PropertyView from "./PropertyView";
import type { Packet } from "@/lib/scenarios/packet";
import ScenarioView from "./ScenarioView";
import AreaView from "./AreaView";

type ViewData=PropertyData & {scenarios?:Packet};

async function load(url: string, signal: AbortSignal) {
  const response = await fetch(url,{signal,cache:"no-store"});
  const result = await response.json();
  if (!response.ok) throw Error(result.error || "This address could not be loaded.");
  return result as ViewData;
}

function Property({ query,layer,selection,onArea }: { query:string; layer:Layer; selection:string; onArea:(area:string)=>void }) {
  const scenarios=useSearchParams().get("view")==="scenarios";
  const [state,setState] = useState<{ query:string; canonical?:string; data?:ViewData; error?:string }>();
  const current = state && (state.query===query || state.canonical===query) ? state : undefined;
  const { data,error } = current ?? {};
  const pending = !current?.canonical && !error;
  const [attempt,setAttempt] = useState(0);
  const finished = !!current?.canonical;
  useEffect(() => {
    if (finished) return;
    const controller = new AbortController();
    const url = "/api/explore?"+query+(scenarios ? "&scenarios=1" : "");
    const { signal } = controller;
    let complete = false;
    const preview = setTimeout(() => {
      if (complete) return;
      void load(url+"&preview=1",signal).then(value => {
        if (!signal.aborted && !complete) setState({query,data:value});
      }).catch(() => {});
    },220);
    void load(url,signal).then(value => {
      if (signal.aborted) return;
      complete = true;
      const identity = { address:String(value.address.id), addressUuid:value.address.uuid };
      setState({query,canonical:new URLSearchParams(identity).toString(),data:value});
      onArea(value.address.uuid.startsWith("vicmap-addr-") ? DISTRICT : value.address.suburb ?? "ALL");
      const p = new URLSearchParams(window.location.search);
      if (p.has("address") && (p.has("addressName") || p.get("addressUuid") !== value.address.uuid || p.get("address") !== String(value.address.id))) {
        changeQuery({ ...identity,addressName:null },true);
      }
    }).catch(reason => {
      if (signal.aborted) return;
      complete = true;
      setState(previous=>({query,data:previous?.query===query ? previous.data : undefined,
        error:reason instanceof Error ? reason.message : "This property is unavailable."}));
    });
    return () => { controller.abort(); clearTimeout(preview); };
  },[query,attempt,finished,onArea,scenarios]);
  return <>
    {error && <div role="alert" className="ex-message"><h2>{data ? "Showing the property register" : "Property unavailable"}</h2>
      <p>{error}</p><button type="button" className="ex-btn" onClick={() => { setState(undefined); setAttempt(n=>n+1); }}>Try again</button>
      <Link href={explorerLink(sample,"street")}>View 27 Cambridge Road</Link></div>}
    {data && scenarios ? <ScenarioView key={data.address.uuid} data={data} packet={data.scenarios} pending={pending}/>
      : data ? <PropertyView key={data.address.uuid} data={data} layer={layer} selection={selection} pending={pending}/>
      : pending && <div className="ex-busy" role="status"><h1>Opening the property…</h1><div/><section/></div>}
  </>;
}

export default function Explorer() {
  const params = useSearchParams();
  const router = useRouter();
  const area = params.get("view")==="area";
  const scenarios = params.get("view")==="scenarios";
  const id = params.get("address");
  const profile = new URLSearchParams();
  profile.set("address",id ?? String(sample.id));
  if (id===null || params.has("addressUuid")) profile.set("addressUuid",params.get("addressUuid") ?? sample.uuid);
  if (params.has("addressName")) profile.set("addressName",params.get("addressName") ?? "");
  const tab = params.get("layer") ?? (id===null ? "street" : "overview");
  const layer = Object.hasOwn(LAYERS,tab) ? tab as Layer : "overview";
  const rawMetric = params.get("metric") ?? "strip";
  const metric = Object.hasOwn(METRICS,rawMetric) ? rawMetric as Metric : "strip";
  const [picked,setPicked] = useState<AreaRow>();
  const [locality,setLocality]=useState("MOOROOLBARK");
  const official = profile.get("addressUuid")?.startsWith("vicmap-addr-");
  const target = area && picked ? new URLSearchParams({address:String(picked.id),addressUuid:picked.uuid}) : profile;
  const targetLayer = area ? metricLayer(metric) : layer;
  const map = area && !picked && id===null ? "/map" : "/map?"+target+(targetLayer==="street" ? "&street=1" : "");
  return <div className="explorer">
    <header className="ex-header">
      <div className="ex-bounds">
        <div className="ex-identity"><Link href="/" aria-label="addr home"><Layers3 aria-hidden size={29}/>addr</Link>
          <Link href="/explore">Explorer</Link></div>
        <div className="ex-search"><AddressSearch onSelect={(lat,lon,addressId,identity) => {
          if (!addressId) return router.push("/map?"+new URLSearchParams({lat:String(lat),lon:String(lon)}));
          changeQuery({ ...resetFilters,address:String(addressId),addressUuid:identity?.uuid ?? null, addressName:identity?.name ?? null,
            view:scenarios ? "scenarios" : null,suburb:null,metric:null,layer:scenarios ? null : targetLayer,item:null,cover:null });
          window.scrollTo(0,0);
        }}/></div>
        <nav aria-label="Explore">
          {area ? <button type="button" disabled={!picked} onClick={()=>{
            if (picked) router.push(comparisonLink(picked,metric));
          }}>Open site</button> : <button type="button" onClick={() => changeQuery({
            ...resetFilters, view:"area", metric:scenarios ? params.get("scenario")==="heat" ? "canopy" : params.get("scenario")==="wind" ? "grade" : "planningOverlap"
              : params.has("metric") && metricLayer(metric)===layer ? metric : comparisonFor[layer],
            suburb:official ? DISTRICT : locality,
          })}>
            <ChartNoAxesCombined size={16} aria-hidden/>Compare sites
          </button>}
          <Link href={map} className="ex-btn"><MapIcon size={16} aria-hidden/>Map</Link>
        </nav>
      </div>
    </header>
    <main className="ex-bounds">
      {area ? <AreaView key={metric+"-"+params.get("suburb")} metric={metric} onSelection={setPicked}
        suburb={params.get("suburb") ?? "MOOROOLBARK"}/>
        : <Property key={scenarios ? "scenarios" : "property"} onArea={setLocality} query={profile.toString()} layer={layer} selection={params.get("item") ?? ""}/>}
    </main>
  </div>;
}
