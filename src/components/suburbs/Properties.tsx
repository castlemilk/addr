"use client";

import Link from "next/link";
import Discuss from "../community/Discuss";
import { useEffect,useRef } from "react";
import { streetKey } from "@/lib/community/model";
import { ArrowRight, Box, MapPinned, X } from "lucide-react";
import { useEvidence } from "@/lib/sites/client";
import { isDistrictAddress } from "@/lib/explorer/street";
import { mapLink } from "@/lib/explorer/display";
import { amend,profileKeys,propertyKeys,suburbUrl,subset,type Patch } from "@/lib/suburbs/links";
import { count,number,streetLabel,unit } from "@/lib/suburbs/format";
import type { Address,PinLayer,Point,Profile,Properties as PropertyPage } from "@/lib/suburbs/types";
import { Failure,Loading,Pages,SearchBox,Section,useQuery } from "./Common";
import LocalMap,{type BoundaryRead} from "./LocalMap";
import type { View } from "./MapFrame";

const register=(a:Address)=>(isDistrictAddress(a.uuid) ? "Vicmap " : "Local record ")+a.id;

function SelectedAddress({a,clear,group,origin}:{a:Address;clear:()=>void;group:(p:Patch)=>void;origin:string}) {
  const back=new URLSearchParams({origin});
  return <div className="su-selected">
    <div className="su-section-title"><h3>{streetLabel(a.name)}</h3>
      <button className="su-icon" onClick={clear} aria-label="Clear selected address"><X size={17}/></button></div>
    <p>{a.areaM2!=null ? number(a.areaM2,1)+" m² lot" : "Lot area unknown"} · {a.gradePercent==null ? "Slope unknown" : unit(a.gradePercent,"% slope",2)}
      {a.frontageM!=null && " · "+unit(a.frontageM," m frontage")}</p>
    {a.atPin>1 && <p className="su-meta">{register(a)} · Check the building number and unit. Measurements may be shared.</p>}
    {a.outsideBoundary && <p className="su-meta">This address pin is outside its registered ABS locality.</p>}
    <div className="su-actions">
      <Link prefetch={false} className="su-button su-primary" href={a.explore+"&"+back}>Analyse property <ArrowRight size={15}/></Link>
      <Link prefetch={false} className="su-button" href={"/reports/"+a.uuid+"?"+back}>Property report</Link>
      <Discuss includeUpdates place={a.uuid} label="Discuss property"/>
      <Link prefetch={false} className="su-text" href={mapLink({address:a},true)}><Box size={16}/>Inspect in 3D</Link>
      {a.atPin>1 && <button className="su-text" onClick={()=>group({pin:a.uuid})}>{number(a.atPin)} at this pin</button>}
      {a.parcel && <button className="su-text" onClick={()=>group({parcel:a.parcel})}>On this parcel</button>}
    </div>
  </div>;
}

export default function Properties({profile:{suburb:s,release},boundary}:{profile:Profile;boundary:BoundaryRead}) {
  const {params,change}=useQuery();
  const view=useRef<View|null>(null);
  const list=useRef<HTMLUListElement>(null);
  const filter=subset(params,propertyKeys);
  const current=subset(params,[...propertyKeys,"offset","selected"]);
  const query=amend(current,{version:release.version,limit:30,locate:params.has("selected") && !params.has("offset")});
  const addresses=useEvidence<PropertyPage>(s.addresses ? suburbUrl("suburbProperties",s.salCode,query) : undefined,
    undefined,{pinnedUrl:url=>url,preview:data=>data.suburb.salCode===s.salCode && data.release.version===release.version});
  const pins=useEvidence<PinLayer>(s.addresses ? "/api/suburbs/map?"+amend(new URLSearchParams(filter),{sal:s.salCode,version:release.version}) : undefined);
  const {data,pending,error,retry}=addresses;
  const streets=data?.streets??addresses.preview?.streets??[];
  const selected=data?.selected;
  const street=streets.find(st=>st.name===params.get("street")?.toUpperCase())?.name;
  useEffect(()=>{
    const target=list.current?.querySelector<HTMLElement>('[aria-pressed="true"]');
    if (!list.current || !target || !selected) return;
    const container=list.current.getBoundingClientRect(),row=target.getBoundingClientRect();
    if (row.top<container.top || row.bottom>container.bottom) list.current.scrollTop+=row.top-container.top;
  },[selected]);
  const origin=subset(params,profileKeys).toString();
  const move=(patch:Patch)=>{
    change({offset:null,map:null,selected:null,bbox:null,...patch},"properties");
    list.current?.scrollTo(0,0);
  };
  const group=(patch:Patch)=>move({pin:null,q:null,street:null,mapped:null,parcel:null,...patch});
  const select=(uuid:string)=>change({selected:uuid,map:null,offset:null},"properties");
  const pick=(p:Point)=>p[3]>1 ? move({pin:p[0]}) : select(p[0]);
  const reset=()=>group({});
  if (!s.addresses) return <Section title="Properties" id="properties" tone="tint">
    <p className="su-note">No property register is installed for {s.name}. Its suburb profile and comparisons are available.</p>
    <Link prefetch={false} className="su-text" href="/suburbs?coverage=installed">Browse localities with property records <ArrowRight size={15}/></Link>
  </Section>;
  return <Section id="properties" title="Properties" tone="tint" action={s.salCode==="21755" &&
    <Link className="su-button" prefetch={false} href={"/explore?view=sites&salCode="+s.salCode+(params.has("street")?"&streetName="+encodeURIComponent(params.get("street")!):"")}>
      Screen development sites <ArrowRight size={15}/></Link>}>
    <p>{count(s.addresses,"installed address","installed addresses")} · {number(s.analysed)} with lot measurements · {count(s.sites,"distinct parcel")}.
      Coverage is partial.{s.linkedPairs>0 && " "+number(s.linkedPairs)+" linked register pairs are counted once."}</p>
    <div className="su-address-tools">
      <SearchBox label="Search properties" placeholder="Unit, number or street" value={params.get("q")??""} onChange={q=>move({q})}/>
      <label className="su-control"><span>Street</span>
        <select aria-label="Street" value={params.get("street")??""} onChange={e=>group({street:e.target.value})}>
          <option value="">All streets</option>
          {streets.map(r=><option key={r.name} value={r.name}>{streetLabel(r.name)} ({r.addresses})</option>)}
        </select>
      </label>
      <label className="su-check"><input type="checkbox" checked={params.get("mapped")==="true"} onChange={e=>move({mapped:e.target.checked})}/>Mapped lots only</label>
      {filter.size>0 && <button className="su-text" onClick={reset}>Clear filters</button>}
    </div>
    {street && <div className="su-actions">
      <Discuss includeUpdates place={streetKey(s.salCode,street)} label={"Discuss "+streetLabel(street)} variant="su-text"/>
    </div>}
    {(params.has("pin") || params.has("parcel") || params.has("bbox")) && <div className="su-note">
      {params.has("pin") ? "Showing addresses at one map pin. Check the building number and unit." :
        params.has("parcel") ? "Showing all records on this exact parcel." : "Showing addresses in the selected map area."}
    </div>}
    {error && params.has("selected") && <button className="su-text" onClick={()=>move({})}>Clear selected address</button>}
    {selected && <SelectedAddress a={selected} clear={()=>move({})} group={group} origin={origin}/>}
    <div className="su-addresses">
      <div className="su-property-list">
        <div className="su-list-head"><strong aria-live="polite">{data ? count(data.page.total,"match","matches") : "Addresses"}</strong><span>Lot area</span></div>
        {pending && <Loading text="Finding addresses…"/>}
        {error && <Failure message={error} retry={retry}/>}
        {data && !data.results.length && <div className="su-blank"><h3>No matching addresses</h3><p>Try another number or street.</p>
          <button className="su-button" onClick={reset}>Clear selection</button></div>}
        <ul ref={list} aria-label="Property results">
          {data?.results.map(a=><li key={a.uuid}>
            <button aria-pressed={selected?.uuid===a.uuid || selected?.peerUuid===a.uuid} data-uuid={a.uuid}
              onClick={()=>change({selected:a.uuid,map:null},"properties")}>
              <span className="su-name">{streetLabel(a.name)}
                <small>{!a.parcel ? "No single lot" : a.status==="shared_site" ? "Shared lot" : "Mapped lot"}
                  {a.atPin>1 && " · "+number(a.atPin)+" at pin"}
                  {data.results.some(b=>b.uuid!==a.uuid && b.name===a.name) && " · "+register(a)}</small></span>
              <span className="su-value">{unit(a.areaM2," m²")}</span>
            </button>
          </li>)}
        </ul>
        {data && <Pages page={data.page} go={offset=>{change({offset});list.current?.scrollTo(0,0);}}/>}
      </div>
      <div className="su-property-map">
        <LocalMap s={s} version={release.version} boundary={boundary} pins={pins.data} filter={!selected && params.has("selected") ? undefined : filter.toString()}
          selected={selected} parcel={data?.selectedLot} view={params.get("map")} onPin={pick}
          onParcel={p=>p.count>1 ? move({parcel:p.key}) : select(p.uuid)}
          onView={(v,initial)=>{view.current=v;if (!initial) change({map:v.map});}}/>
        <button className="su-area" onClick={()=>move({bbox:params.has("bbox")?null:view.current?.bounds,map:view.current?.map})}>
          <MapPinned size={15}/>{params.has("bbox")?"Clear area":"Search this area"}
        </button>
        {pins.error && <div className="su-progress"><Failure message={pins.error} retry={pins.retry}/></div>}
        {pins.data?.limited && <div className="su-map-warning">Zoom in to see all pins.</div>}
      </div>
    </div>
    <p className="su-meta su-pin-key"><span>Individual address</span><span>Shared pin</span>Choose an address or pin. Zoom in to select a parcel outline.</p>
  </Section>;
}
