"use client";

import { useRef,useState } from "react";
import dynamic from "next/dynamic";
import Link from "next/link";
import BriefLink from "../brief/BriefLink";
import Discuss from "../community/Discuss";
import { updatesUrl } from "@/lib/community/model";
import { useSearchParams } from "next/navigation";
import { ArrowRight,Box,ChartNoAxesCombined,CloudRain,Download,Images,LandPlot,MapPin,Mountain,Plug,Newspaper,Printer,ScanSearch,Search,Scan,Sun,TreePine,Ruler,Waves,type LucideIcon } from "lucide-react";
import AddressSearch from "../property/AddressSearch";
import { ForSale } from "../homes/Parts";
import { near } from "@/lib/homes/client";
import { historyLink } from "@/lib/history/links";
import type { HistoryPacket } from "@/lib/history/types";
import PhotoPreview from "../explorer/PhotoPreview";
import ReportNav from "./ReportNav";
import ui from "./report.module.css";
import { propertyPath } from "@/lib/property-links";
import { towards } from "@/lib/elevation";
import { useEvidence } from "@/lib/sites/client";
import { sunAssessment } from "@/lib/sites/roof";
import { designLink,explorerLink } from "@/lib/explorer/street";
import { addressParts,download,mapLink } from "@/lib/explorer/display";
import type { PropertyData } from "@/lib/explorer/types";
import type { Design } from "@/lib/design/types";
import { locationPath,type Profile,type Properties,type Valuation } from "@/lib/suburbs/types";
import { count,date,money,number,percent,streetLabel,unit } from "@/lib/suburbs/format";
import { profileKeys,returnToSuburb,suburbUrl,subset } from "@/lib/suburbs/links";
import Plan from "../explorer/Plan";
import { Back,Facts,Failure,Loading,Section,Shell,Sources } from "./Common";
import { SaveButton } from "./Saved";
import { Figure,Share } from "./Figures";
import { Benchmarks,GreenEvidence,RainEvidence,RoofEvidence,SiteEvidence,ValueEvidence,useReportRoof,type Property } from "./ReportEvidence";
import GroundEvidence from "./ReportGround";
import Daylight from "./Daylight";
import { TurningRoof } from "./RoofDrawing";
import Rungs,{type Rung} from "../views/Rungs";
import shared from "./figures.module.css";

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
  const safe=new Set(["H1","H2","H3","H4","P","SPAN","DIV","SECTION","TABLE","THEAD","TBODY","TH","TD","TR","STRONG","SMALL","DL","DT","DD","CODE","UL","LI"]);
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

type Answer={id:string;icon:LucideIcon;name:string;text?:string|null;pending?:boolean;from:string;estimate?:boolean};

/** One line per part of the report. A part with nothing to say still has its place. */
function Answers({rows}:{rows:Answer[]}) {
  const words=["No","One","Two","Three","Four","Five","Six","Seven","Eight","Nine","Ten","Eleven","Twelve"],known=rows.filter(r=>r.text).length;
  return <div className={"su-screen "+ui.short}>
    <h2>{known ? words[known]+(known===1 ? " thing" : " things")+" to know about it" : "What addr looks for"}</h2>
    <p>The short answer first. Open one for the drawings, the sources and what’s still unknown.</p>
    <ul className={ui.answers} aria-label="The short answers">{rows.map(({id,icon:Icon,name,text,pending,from,estimate})=>
      <li key={id+name} data-missing={!text}><a href={"#"+id}><Icon size={22} aria-hidden/><strong>{name}</strong>
        <span>{text || (pending ? "Checking…" : "Not available")}</span>{text && <small data-estimate={estimate}>{from}</small>}</a></li>)}</ul></div>;
}

/** The register writes names in capitals. The words come first, because few people know a code. */
export function controlName({code,name}:{code:string;name:string}) {
  const words=name.replace(/\s*[-–]\s*schedule\b.*$/i,"").trim().toLowerCase();
  return words && words!==code.toLowerCase() ? words[0].toUpperCase()+words.slice(1)+" ("+code+")" : code;
}

function summary(p:Property,roofM2?:number|null,faces?:number) {
  const lot=p.metrics?.lot;
  if (p.pinCount>1) return "One of "+number(p.pinCount)+" registered addresses "+(lot==null ? "at this pin." : "on one site of "+unit(lot," m²")+".");
  const roof=roofM2==null ? "" : "a roof of "+unit(roofM2," m²")+(faces ? " in "+count(faces,"face") : "");
  if (lot==null) return roof ? "The home has "+roof+". The land isn’t measured." : "addr has no land or roof measurements for this address yet.";
  return unit(lot," m²")+" of land"+(roof ? ", and "+roof+"." : ".");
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
  const reads=[value,profile,sites,design,detail,model];
  const pending=reads.some(r=>r.pending);
  const unavailable=reads.filter(r=>r.error);
  // These two reads pin the version received with valuation evidence.
  // Retrying an expired version would keep returning the same 422.
  const expired=[profile,sites].find(r=>r.status===422);
  const mesh=model.data?.catchment?.facets.length && model.data.points.length ? model.data : undefined;
  const estimated=mesh?.profile==="estimated" ? mesh : undefined;
  const light=sunAssessment(estimated,{sun:true,season:"winter",trees:true,min:4});
  const planM2=model.data?.measurements.planM2;
  const strip=p.frontages.find(f=>f.strip);
  const way=towards(p.elevation?.downhillBearing??null);
  const zones=design.data?.planning.available ? design.data.planning.controls.map(controlName) : p.district?.zoneCodes??[];
  const providers=[...new Set(p.serviceAreas?.areas.filter(a=>a.relation!=="nearby").map(a=>a.name))];
  const nearbyLot=sites.data?.nearby?.metrics?.area?.median;
  // What people most often come for is first. The rest follow the report.
  const answers:Answer[]=[
    {id:"land",icon:LandPlot,name:"Land",from:"Mapped lot outline",text:p.metrics?.lot!=null && unit(p.metrics.lot," m²")+(p.metrics.built!=null ? ", "+percent(p.metrics.built)+" built on" : "")+"."},
    {id:value.data ? "value" : "overview",icon:ChartNoAxesCombined,name:"Value",from:"Official sales evidence",pending:value.pending,text:value.data && (value.data.available ?
      money(value.data.lowAud)+" to "+money(value.data.highAud)+"." : "No price. There aren’t enough sales to compare.")},
    {id:"services",icon:Waves,name:"Flood",from:"Planning map",text:p.planning && (p.planning.percent>0 ? percent(p.planning.percent)+" of the lot is in a flood planning control." :
      "No flood planning control is mapped on the lot. That doesn’t rule out flooding.")},
    {id:"services",icon:Scan,name:"Planning",from:"Planning map",pending:design.pending,text:zones.length>0 && zones.join(", ")+"."},
    {id:"ground",icon:Mountain,name:"Ground",from:"Elevation model",estimate:true,text:p.elevation && "Slopes "+percent(p.elevation.gradePercent)+(way ? ", down to the "+way : "")+"."},
    {id:"roof",icon:Sun,name:"Roof and sun",from:"addr roof model",estimate:true,pending:model.pending,text:light && unit(light.total," m²")+" of the sloping roof gets four hours of sun or more on 15 July."},
    {id:"rain",icon:CloudRain,name:"Rain on the roof",from:"addr roof model",estimate:true,pending:model.pending,text:planM2!=null && "10 mm of rain puts "+number(planM2*10)+" L on it."},
    {id:"trees",icon:TreePine,name:"Trees",from:"addr tree scan",estimate:true,text:p.metrics?.canopy!=null && percent(p.metrics.canopy)+" of the lot is under tree crowns."},
    {id:"trees",icon:Ruler,name:"Street edge",from:"Road reserve and photos",estimate:true,text:strip?.strip && "The nature strip on "+streetLabel(strip.name)+" is "+unit(strip.strip.widthM," m")+" wide."},
    {id:"services",icon:Plug,name:"Services",from:"Service area maps",text:providers.length>0 && new Intl.ListFormat("en-AU").format(providers)+"."},
    {id:"history",icon:Images,name:"Photo history",from:"Dated aerial photos",pending:detail.pending,text:packet?.panel && history && percent(history.coveragePercent)+" of the lot is on both dates."},
    {id:profile.data ? "benchmarks" : "land",icon:Search,name:"Nearby",from:"Mapped lots",pending:sites.pending,text:nearbyLot!=null && "The middle lot within 500 m is "+unit(nearbyLot," m²")+"."},
  ].map(row=>({...row,text:row.text || undefined}));
  return <main className={"su-width su-profile su-report "+ui.report} ref={report}>
    <header className={"su-title "+ui.masthead} data-roof={!!mesh}>
      <div className={ui.intro}>
        <div className="su-crumb">{s && <><Back href={returnToSuburb(s,uuid,origin)}>{s.name} properties</Back>
          <Link prefetch={false} href={"/reports/"+uuid+"/street"}>Its street</Link></>}</div>
        <h1>{street}</h1>
        <p><MapPin size={16} aria-hidden/>{place} <span>Property report</span></p>
        <p className={ui.lead}>{summary(p,planM2,estimated?.catchment.facets.length)}</p>
        <div className="su-actions">
          <SaveButton primary item={{kind:"address",id:uuid,label:street+", "+place}}/>
          <button className={"su-button su-download"} disabled={pending || !!expired} onClick={()=>{if (report.current) exportReport(report.current,uuid);}}><Download size={16}/>Download</button>
          {s && <Discuss place={uuid} label="Discuss property"/>}
        </div>
        <div className={"su-actions "+ui.more}>
          <button className="su-text" disabled={pending || !!expired} onClick={()=>window.print()}><Printer size={16}/>Print</button>
          {s && <><BriefLink place={uuid} className="su-text"/><Link className="su-text" prefetch={false} href={updatesUrl(uuid)}><Newspaper size={16}/>Updates</Link></>}
          <Link className="su-text" prefetch={false} href={target}><Box size={16}/>Open in Explorer</Link>
        </div>
      </div>
      {mesh && <TurningRoof model={mesh} name={street}/>}
    </header>
    <div className={"su-screen "+ui.rungs}><Rungs at={s ? 3 : 0} steps={[...(s ? [["/suburbs","Australia","Every suburb"],[locationPath(s),s.name,"One suburb"],
      ["/reports/"+address.uuid+"/street","Its street","Beside the neighbours"]] as Rung[] : []),["/reports/"+address.uuid,street,"One home"],
      ["/measured","A roof up close","How one gets measured"]]}/></div>
    <ReportNav ready={!pending} photos={packet?.panel ? photos : undefined} hasValue={!!value.data} hasBenchmarks={!!profile.data}/>
    {expired?.error ? <Failure message={expired.error}/> :
      !!unavailable.length && <p className="su-note" role="alert">Some evidence is unavailable. Only the sections that loaded are included.
      <button className="su-text" onClick={()=>unavailable.forEach(r=>r.retry())}>Try again</button></p>}
    {p.warnings.map(w=><p className="su-note" key={w}>{w}</p>)}
    <div id="overview" className={ui.opening}>
      <div className={shared.figures} data-lead>
        <Figure value={unit(p.metrics?.lot," m²")} label={p.metrics?.lot==null ? "land area" : "of land"} note={p.pinCount>1 ? "Shared by "+number(p.pinCount)+" addresses" : "Mapped lot outline"}/>
        <Figure value={model.pending ? "…" : unit(planM2," m²")} label="under roof" note={planM2!=null && p.metrics?.lot && p.pinCount<=1 ? percent(Math.round(planM2/p.metrics.lot*100))+" of the block, by addr’s roof model" : "addr’s roof model"}/>
        <Figure value={percent(p.metrics?.canopy)} label="under tree crowns" note="addr’s tree scan"/>
      </div>
    </div>
    <Answers rows={answers}/>
    <Section title="From above" tone="tint"><div className={ui.gallery}>
      <Inspection address={address} data={detail.data} pending={detail.pending}/>
      {detail.pending ? <div className={ui.checking} role="status">
        <Images size={26} aria-hidden/>Checking photo coverage…
      </div> : packet?.panel && history ? <section className={ui.photos} id="history" aria-label="Photo history">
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
      </section> : <section className={ui.unavailable} id="history">
        <h2><Images size={21} aria-hidden/>Photo history</h2>
        <p>{detail.error ? "Photo history is unavailable." :
          history?.unavailable || "No verified historical image pair for this property."}</p>
        {packet?.installed && <Link prefetch={false} className="su-text su-screen"
          href="/explore?view=sites&theme=photos&minPhotoPercent=0&panel=results">Find sites with both dates <ArrowRight size={16}/></Link>}
      </section>}
    </div></Section>
    <Section id="land" title="Land and buildings" action={p.links?.design && <Link className="su-text su-screen" prefetch={false} href={designLink(address)}>Test a footprint</Link>}>
      <div className={shared.figures}>
        <Figure value={unit(p.metrics?.lot," m²")} label="Land area" note={p.pinCount>1 ? "Shared by "+number(p.pinCount)+" registered addresses" : "From the mapped lot outline"}/>
        <Figure value={percent(p.metrics?.built)} label="Building coverage" note="Mapped building outlines over the lot"/>
        <Figure value={unit(p.metrics?.frontage," m")} label="Frontage" note="Along named roads"/>
      </div>
      <div className={shared.pair}>
        <div><h3>How much is built on</h3>{p.metrics?.built!=null ?
          <><Share label="How much of the lot is built on" rest="outside the mapped buildings" parts={[["under mapped buildings",p.metrics.built]]}/>
            {p.metrics.built===0 && <p>No mapped building overlaps this lot.</p>}</> : <p className="su-note">Building coverage isn’t measured here.</p>}</div>
        <div><h3>On the record</h3><Facts rows={[
          ["Mapped buildings",number(p.metrics?.buildings)],...(p.metrics?.pool ? [["Possible pool","Check aerial imagery"]] as [string,string][] : []),
          ["Zone codes",p.district?.zoneCodes.join(", ")||"—"],
        ]}/>
          {p.pinCount>1 && <p className="su-note">One of {number(p.pinCount)} registered addresses at this pin. Lot and roof measures can be shared across units.</p>}
          <p className="su-meta">Physical estimates only. The register has no room counts. A dash means a measurement is unavailable.</p></div>
      </div>
    </Section>
    <GroundEvidence property={p} href={target+"&layer=elevation"}/>
    <RoofEvidence property={p} model={model} href={target+"&layer=roofs"} span={roof?.width && roof.length ? [["Roof model span",unit(roof.width," m")+" × "+unit(roof.length," m")]] : []}/>
    <Daylight property={p} model={estimated}/>
    <RainEvidence model={model} design={design.data} storms={p.links?.rainfall && p.links.design ? designLink(address)+"&tool=storms" : undefined}/>
    <GreenEvidence property={p}/>
    <SiteEvidence property={p} profile={profile.data} design={design.data}/>
    {value.pending && <Loading text="Checking sales evidence…"/>}
    {value.data ? <ValueEvidence value={value.data} profile={profile.data}/> : value.error && <p className="su-note">Valuation evidence unavailable.</p>}
    {profile.data && <Benchmarks property={p} profile={profile.data} nearby={sites.data?.nearby}/>}
    <ForSale title="This home is for sale" choose={homes=>homes.filter(h=>h.property===uuid || h.property===p.identity?.peer?.uuid)}/>
    <ForSale title="For sale nearby" limit={3} choose={homes=>homes.filter(h=>h.property!==uuid && h.property!==p.identity?.peer?.uuid && near(address,h.at)<=2000).sort((a,b)=>near(address,a.at)-near(address,b.at))}><p className="su-meta">Within 2 km, nearest first.</p></ForSale>
    <Section title="Recorded observations" id="observations" action={<Link prefetch={false} className="su-text su-screen" href="/reports">Saved comparisons</Link>}>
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
