"use client";

import { useRef,useState } from "react";
import dynamic from "next/dynamic";
import Link from "next/link";
import BriefLink from "../brief/BriefLink";
import Discuss from "../community/Discuss";
import { useSearchParams } from "next/navigation";
import { ArrowRight,Box,Download,Images,MapPin,Printer,ScanSearch,Search } from "lucide-react";
import AddressSearch from "../property/AddressSearch";
import { historyLink } from "@/lib/history/links";
import type { HistoryPacket } from "@/lib/history/types";
import PhotoPreview from "../explorer/PhotoPreview";
import ReportNav from "./ReportNav";
import ui from "./report.module.css";
import { propertyPath } from "@/lib/property-links";
import { useEvidence } from "@/lib/sites/client";
import { designLink,explorerLink } from "@/lib/explorer/street";
import { addressParts,download,mapLink } from "@/lib/explorer/display";
import type { PropertyData } from "@/lib/explorer/types";
import type { Design } from "@/lib/design/types";
import type { Profile,Properties,Valuation } from "@/lib/suburbs/types";
import { date,number,percent,unit } from "@/lib/suburbs/format";
import { profileKeys,returnToSuburb,suburbUrl,subset } from "@/lib/suburbs/links";
import Plan from "../explorer/Plan";
import { Back,Facts,Failure,Loading,Section,Shell,Sources } from "./Common";
import { SaveButton } from "./Saved";
import { Benchmarks,RoofEvidence,SiteEvidence,ValueEvidence,useReportRoof,type Property } from "./ReportEvidence";

const Studio=dynamic(()=>import("../Deep3DStudio"),{ssr:false,loading:()=> <Loading text="Opening 3D Studio…"/>});

// Build a standalone, inert document from the displayed evidence. Exclude
// provider imagery, raw API payloads, workspace notes, scripts and UI state.
function exportReport(root:HTMLElement,uuid:string) {
  const doc=document.implementation.createHTMLDocument("addr property report");
  const style=doc.createElement("style");
  style.textContent="body{font:16px/1.5 system-ui;color:#1c1a45;margin:4% auto;padding:0 4%;max-width:900px}h1,h2{letter-spacing:-.03em}h2{color:#1c1a45;border-top:1px solid #dcdcec;padding-top:20px}dt{color:#5b5a82}dd{font-weight:600;margin:0;text-align:right}dl div{display:flex;justify-content:space-between;gap:12px;padding:6px 0;border-bottom:1px solid #e9e8f3}table{border-collapse:collapse;width:100%;font-size:14px}td,th{text-align:left;padding:8px;border-bottom:1px solid #dcdcec}small{display:block}section{overflow:auto}p{overflow-wrap:anywhere}@media print{section{overflow:visible}tr,dl{break-inside:avoid}}";
  const meta=doc.createElement("meta");
  meta.setAttribute("charset","utf-8");
  doc.head.prepend(meta);
  doc.head.append(style);
  const copy=root.cloneNode(true) as HTMLElement;
  copy.querySelectorAll("button,nav,svg,canvas,img,script,iframe,form,.su-actions,.su-save,.explorer,.su-loading,.su-fail,.su-crumb,.su-back,.su-screen").forEach(el=>el.remove());
  const safe=new Set(["H1","H2","H3","H4","P","SPAN","DIV","SECTION","TABLE","THEAD","TBODY","TH","TD","TR","STRONG","SMALL","DL","DT","DD","CODE"]);
  function append(node:Node,parent:HTMLElement) {
    if (node.nodeType===Node.TEXT_NODE) {parent.append(doc.createTextNode(node.textContent??""));return;}
    if (!(node instanceof HTMLElement)) return;
    const value=safe.has(node.tagName) ? doc.createElement(node.tagName) : doc.createElement("span");
    for (const child of node.childNodes) append(child,value);
    parent.append(value);
  }
  append(copy,doc.body);
  download("<!doctype html>\n"+doc.documentElement.outerHTML,"addr-"+uuid+".html","text/html;charset=utf-8");
}

function Inspection({address,data,pending}:{address:NonNullable<Property["address"]>;data?:PropertyData;pending:boolean}) {
  const [key,select]=useState<string>();
  const [studio,open]=useState(false);
  const selected=data?.items.find(i=>i.key===key)??data?.items.find(i=>i.kind==="lot");
  return <div className="su-inspect">
    <div className="explorer">
      {data?.items.length ? <Plan data={data} layer="overview" selected={selected} onSelect={select} selectionBelow cover={false} profilePoint={0}/> :
        <p className="su-note">{pending ? "Loading the property map…" : data ? "No mapped outline for this address." : "Property map unavailable."}</p>}
    </div>
    <div className="su-actions su-screen">
      {data?.studio ? <button className="su-button" onClick={()=>open(true)}><Box size={16}/>Inspect in 3D</button> :
        <Link className="su-button" prefetch={false} href={mapLink({address},true)}><Box size={16}/>Open 3D map</Link>}
      <Link className="su-text" prefetch={false} href={mapLink({address})}>Property map</Link>
      {selected && <span className="su-meta" role="status">{selected.label} {selected.kind==="strip" ?
        unit(selected.width," m") : selected.height ? unit(selected.height," m") : unit(selected.area," m²")}</span>}
    </div>
    {studio && data?.studio && <Studio {...data.studio}
      site={data.studio.site.aerial ? {...data.studio.site,building:data.studio.site.aerial.building} : data.studio.site}
      initialVintage="google-latest" onClose={()=>open(false)}/>}
  </div>;
}

function Body({p}:{p:Property}) {
  const address=p.address!;
  const {uuid}=address;
  const origin=subset(new URLSearchParams(useSearchParams().get("origin")??""),profileKeys).toString();
  const target=explorerLink(address)+(origin ? "&"+new URLSearchParams({origin}) : "");
  const report=useRef<HTMLElement>(null);
  const {street,place}=addressParts(address.name);
  // Load the comparison and the map against the same lot. The public property
  // response carries no image URLs and needn't measure the archive a second time.
  const detail=useEvidence<PropertyData & {dates?:HistoryPacket}>("/api/explore?"+
    new URLSearchParams({address:String(address.id),addressUuid:uuid,studio:"1",history:"1"}));
  const value=useEvidence<Valuation>(propertyPath("valuation",uuid));
  const s=value.data?.evidence.suburb;
  const version=value.data?.evidence.release.version;
  const profile=useEvidence<Profile>(s && version ? suburbUrl("suburbProfile",s.salCode,new URLSearchParams({version})) : undefined);
  const sites=useEvidence<Properties>(s && version ? suburbUrl("suburbProperties",s.salCode,new URLSearchParams({version,selected:uuid,limit:"1"})) : undefined);
  const design=useEvidence<Design>(p.links?.design??undefined);
  const packet=detail.data?.dates;
  const history=packet?.history;
  const photos=historyLink(address,origin);
  const model=useReportRoof(p);
  const roof=detail.data?.items.find(item=>item.kind==="primary");
  const dimensions:[string,string][]=[];
  if (roof?.width && roof.length) dimensions.push(["Roof model span",unit(roof.width," m")+" × "+unit(roof.length," m")]);
  if (p.metrics?.pool) dimensions.push(["Possible pool","Check aerial imagery"]);
  const reads=[value,profile,sites,design,detail,model];
  const pending=reads.some(r=>r.pending);
  const unavailable=reads.filter(r=>r.error);
  // These two reads pin the version received with valuation evidence.
  // Retrying an expired version would keep returning the same 422.
  const expired=[profile,sites].find(r=>r.status===422);
  return <main className={"su-width su-profile su-report "+ui.report} ref={report}>
    <div className="su-crumb">{s && <Back href={returnToSuburb(s,uuid,origin)}>{s.name} properties</Back>}
      <Link prefetch={false} href={target}>Open in Explorer</Link>
      {s && <BriefLink place={uuid} className="su-text"/>}</div>
    <div className="su-title">
      <div><h1>{street}</h1><p><MapPin size={15} aria-hidden/>{place} <span>Property report</span></p></div>
      <div className="su-actions">
        <SaveButton item={{kind:"address",id:uuid,label:street+", "+place}}/>
        <button className="su-button" disabled={pending || !!expired} onClick={()=>window.print()}><Printer size={16}/>Print</button>
        <button className="su-button su-primary" disabled={pending || !!expired} onClick={()=>{if (report.current) exportReport(report.current,uuid);}}><Download size={16}/>Download</button>
      </div>
    </div>
    <ReportNav ready={!pending} photos={packet?.panel ? photos : undefined} hasValue={!!value.data} hasBenchmarks={!!profile.data}/>
    {expired?.error ? <Failure message={expired.error}/> :
      !!unavailable.length && <p className="su-note" role="alert">Some evidence is unavailable. Only the sections that loaded are included.
      <button className="su-text" onClick={()=>unavailable.forEach(r=>r.retry())}>Try again</button></p>}
    {p.warnings.map(w=><p className="su-note" key={w}>{w}</p>)}
    <div id="overview" className={ui.gallery} data-photos={detail.pending || !!packet?.panel}>
      <Inspection address={address} data={detail.data} pending={detail.pending}/>
      {detail.pending && <div className={ui.checking} role="status">
        <Images size={26} aria-hidden/>Checking photo coverage…
      </div>}
      {packet?.panel && history && <section className={ui.photos} id="history" aria-label="Photo history">
        <h2><Images size={21} aria-hidden/>Photo history</h2>
        <div className="su-screen"><PhotoPreview key={history.version} history={history} panel={packet.panel}/></div>
        <div className={ui.acquisitions}>
          {history.captures.map(c=><p key={c.acquired}><time dateTime={c.acquired}>{date(c.acquired)}</time> {c.credit}</p>)}
        </div>
        <p><strong>{percent(history.coveragePercent)} of the lot</strong> is visible on both dates. {history.spots.length>0 ?
          "Colour differences in "+history.spots.length+(history.spots.length===1 ? " area" : " areas")+" may be due to shade or season." :
          history.areas[0]?.litM2 ? "Only well-lit areas were compared." : "There’s no well-lit overlap to compare."}</p>
        <Link className={"su-screen "+ui.compare} prefetch={false} href={photos}>
          <ScanSearch size={18} aria-hidden/>Compare aerial images<ArrowRight size={18} aria-hidden/>
        </Link>
      </section>}
      <section className={"su-block "+ui.facts} id="land">
        <h2>Land and buildings</h2>
        <Facts rows={[
          ["Land area",unit(p.metrics?.lot," m²")],["Frontage",unit(p.metrics?.frontage," m")],
          ["Mapped buildings",number(p.metrics?.buildings)],["Building coverage",percent(p.metrics?.built)],
          ...dimensions,
          ["Slope",percent(p.elevation?.gradePercent)],["Ground relief",unit(p.metrics?.relief," m")],
          ["Mean elevation",unit(p.elevation?.meanAhd," m AHD")],["Zone codes",p.district?.zoneCodes.join(", ")||"—"],
        ]}/>
        {p.pinCount>1 && <p className="su-note">One of {number(p.pinCount)} registered addresses at this pin. Lot and roof measures can be shared across units.</p>}
        <p className="su-meta">Physical estimates only. The register has no room counts. A dash means a measurement is unavailable.</p>
        <div className="su-actions su-screen"><Link className="su-text" prefetch={false} href={target+"&layer=elevation"}>Inspect slope</Link>
          {p.links?.design && <Link className="su-text" prefetch={false} href={designLink(address)}>Test a footprint</Link>}</div>
        {!detail.pending && !packet?.panel && <div className={ui.unavailable} id="history">
          <h3><Images size={18} aria-hidden/> Photo history</h3>
          <p>{detail.error ? "Photo history is unavailable." :
            history?.unavailable || "No verified historical image pair for this property."}</p>
          {packet?.installed && <Link prefetch={false} className="su-text su-screen"
            href="/explore?view=sites&theme=photos&minPhotoPercent=0&panel=results">Find sites with both dates <ArrowRight size={16}/></Link>}
        </div>}
      </section>
    </div>
    <div className={ui.links+" su-screen"}>
      {s && <Discuss includeUpdates place={uuid} label="Discuss property"/>}
      <Link prefetch={false} className="su-text" href="/reports">Saved comparisons</Link>
    </div>
    {value.pending && <Loading text="Checking sales evidence…"/>}
    {value.data ? <ValueEvidence value={value.data} profile={profile.data}/> : value.error && <p className="su-note">Valuation evidence unavailable.</p>}
    {profile.data && <Benchmarks property={p} profile={profile.data} nearby={sites.data?.nearby}/>}
    <RoofEvidence property={p} model={model}/>
    <SiteEvidence property={p} profile={profile.data} design={design.data}/>
    <Section title="Recorded observations" id="observations">
      {p.saved.length ? <Facts rows={p.saved.map(f=>[f.name,typeof f.value==="number" ? unit(f.value,f.unit?" "+f.unit:"",2) : String(f.value)])}/> :
        <p>No dated property observations are installed.</p>}
    </Section>
    <p className="su-meta">Address {uuid}{p.identity?.peer && " · Linked record "+p.identity.peer.uuid}</p>
    <p className="su-meta">{p.attribution}</p>
    {profile.data && <Sources release={profile.data.release}/>}
  </main>;
}

export default function Report({uuid}:{uuid:string}) {
  const {data,error,pending,retry}=useEvidence<Property>(propertyPath("property",uuid));
  const lookup=<>
    <div className={ui.lookup}><AddressSearch key={uuid} compact propertyMode="report"/></div>
    <Link className={ui.find} href="/?open=report#search" aria-label="Find another property" title="Find another property">
      <Search size={19} aria-hidden/>
    </Link>
  </>;
  return <Shell active="Property" tools={lookup} briefPlace={data?.address?.uuid}>{data?.address ? <Body p={data} key={data.address.uuid}/> :
    <main className="su-width"><Back href="/suburbs">Browse suburbs</Back>
      {pending && <Loading text="Opening property report…"/>}{error && <><Failure message={error} retry={retry}/><BriefLink place={uuid}/></>}</main>}</Shell>;
}
