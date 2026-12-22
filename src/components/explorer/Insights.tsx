import GroundProfile from "../property/GroundProfile";
import { ProfileSurveyMarks } from "../property/SurveyMarks";
import { useState } from "react";
import { explorerLink } from "@/lib/explorer/street";
import { activeProfile } from "@/lib/elevation";
import { ArrowLeft, ArrowUpRight, ChevronRight, Download } from "lucide-react";
import { changeQuery, download, format, mapLink, nice, profileCsv, sceneLink } from "@/lib/explorer/display";
import type { Fact, Item, Layer, Metric, PropertyData } from "@/lib/explorer/types";

export function Facts({ facts }: { facts:Fact[] }) {
  return <dl className="ex-facts">{facts.map(({name,value,unit,recordKey},i)=><div key={recordKey || name+i}>
    <dt>{recordKey ? <button type="button" className="ex-fact-check" aria-label={"Check "+name+" in property record"}
      onClick={()=>changeQuery({record:"1",recordField:recordKey,recordFeature:null},true)}>{name}<ChevronRight size={14}/></button> : name}</dt>
    <dd>{typeof value==="string" ? value : format(value,unit)}</dd>
  </div>)}</dl>;
}

function Pair({ label,value,unit }: { label:string; value?:number; unit?:string }) {
  return <div><dt>{label}</dt><dd>{format(value,unit)}</dd></div>;
}

export function Bars({ rows, total }: { rows:{ label:string; value:number; unit?:string; colour?:string }[]; total?:number }) {
  const max = total ?? Math.max(.01,...rows.map(r=>r.value));
  return <div className="ex-bars">{rows.map(({label,value,unit,colour})=><div key={label}>
    <div><span>{label}</span><b>{format(value,unit)}</b></div>
    <div className="ex-track"><i style={{ width:Math.min(100,value/max*100)+"%", background:colour }}/></div>
  </div>)}</div>;
}

function Street({ data, item, select }: { data:PropertyData; item:Item; select:(id:string)=>void }) {
  const side = Number(item.key.split("-")[1]);
  const edge = data.street[side];
  if (!edge) return null;
  const strip = edge.strip;
  const parts = strip ? [
    { label:"Remaining strip",value:strip.remaining,colour:"#0a7467" },
    { label:"Possible path",value:strip.pathArea,colour:"#8a6db2",key:item.key+"-path" },
    { label:"Crossings outside path",value:strip.crossingArea,colour:"#c06a3d",key:item.key+"-crossing-0" },
  ].filter(p=>p.value>0) : [];
  return <>
    <div className="ex-kicker">{nice(edge.name)} · Outside the lot</div>
    <h2>{strip ? format(strip.area,"m²",0) : format(edge.length,"m")} <span>{strip ? "estimated strip" : "mapped frontage"}</span></h2>
    {data.street.length>1 && <div className="ex-switch" role="group" aria-label="Street side">
      {data.street.map((s,i)=><button type="button" key={i} aria-pressed={side===i} onClick={()=>select("side-"+i)}>{i+1} · {nice(s.name)}</button>)}
    </div>}
    {strip ? <>
      <dl className="ex-numbers">
        <Pair label="Frontage" value={edge.length} unit="m"/>
        <Pair label="To road edge" value={strip.width} unit="m"/>
        {strip.path ? <Pair label="Path width" value={strip.path[1]-strip.path[0]} unit="m"/> :
          <Pair label="Edge support" value={100*strip.support} unit="%"/>}
      </dl>
      <div className="ex-breakdown">
        <div className="ex-band" aria-hidden>{parts.map(p=><i key={p.label} style={{width:p.value/strip.area*100+"%",background:p.colour}}/>)}</div>
        {parts.map(p=><div key={p.label}>
          <i style={{background:p.colour}}/>
          {p.key ? <button type="button" onClick={()=>select(p.key!)}>{p.label}<ChevronRight size={14}/></button> : <span>{p.label}</span>}
          <b>{format(p.value,"m²")}</b>
        </div>)}
      </div>
      <p className="ex-note">{format(strip.green,"m²",0)} of the remainder looks green in the photo.
        {strip.dark>=1 ? " "+format(strip.dark,"m²",0)+" is dark or obscured." : ""} Green can include overhanging trees.</p>
      {strip.support<.35 && <p className="ex-note">Only {format(100*strip.support,"%")} of sample lines agree on the road edge. Check the photo before using the estimate.</p>}
      {data.metrics.streetTrees!=null && <button type="button" className="ex-text" onClick={()=>select(data.items.find(i=>i.kind==="streetPoint")?.key ?? item.key)}
          disabled={!data.metrics.streetTrees}>
        {data.metrics.streetTrees} historical tree {data.metrics.streetTrees===1 ? "point" : "points"} {data.street.length===1 ? "in the strip" : "across all strips"}
        {!!data.metrics.streetTrees && <ChevronRight size={16}/>}
      </button>}
    </> : <p>{item.notes} A road centreline cannot establish the width of a nature strip.</p>}
  </>;
}

function Overview({ data, go }: { data:PropertyData; go:(layer:Layer)=>void }) {
  const counts = (group:Item["group"]) => data.items.filter(i=>i.group===group).length;
  const roof = data.items.find(i=>i.kind==="primary");
  const lot = data.metrics.lot ?? (counts("lot")===1 ? data.items.find(i=>i.group==="lot")?.area : undefined);
  const edges = data.street.reduce((sum,s)=>sum+s.length,0);
  const rows: [Layer,string,string][] = [
    ["roofs", roof ? "Roof footprint" : "Building outlines",roof ? format(roof.area,"m²") : counts("roofs") ? String(counts("roofs")) : "—"],
    ["trees","Crown centres on site",format(data.canopy?.centres)],
    ["street","Street frontage",edges ? format(edges,"m") : "—"],
    ["elevation","Land slope",format(data.elevation?.grade,"%")],
    ["ground","Ground features",counts("ground") ? String(counts("ground")) : "—"],
    ["objects","Detected objects",counts("objects") ? String(counts("objects")) : "—"],
    ["survey","Historical points on site",format(data.metrics.survey)],
  ];
  return <>
    <div className="ex-kicker">{data.titles.length>1 ? "Multiple titles" : data.status==="shared_site" ? "Shared site" : "Property register"}</div>
    <h2>{lot ? <>{format(lot,"m²",0)} <span>site area</span></> : "Site overview"}</h2>
    <div className="ex-list">{rows.map(([key,name,amount])=><button type="button" key={key} onClick={()=>go(key)}>
      {name}<b>{amount}</b><ChevronRight size={15}/></button>)}</div>
    <p className="ex-note">Site figures exclude the street. A dash means no supported figure is available.</p>
  </>;
}

function TreeComparison({ item,study }: { item:Item; study:boolean }) {
  const [near,setNear] = useState(false);
  const trial = near ? item.trial?.nearby : item.trial?.one;
  const rows = [
    {label:"Current map",value:item.height,colour:"#758c90"},
    {label:"Size adjustment",value:trial?.scaleOnly,colour:"#3c9584"},
    {label:"Geometry model",value:trial?.geometry,colour:"#477b72"},
    {label:"Aerial model",value:trial?.aerial,colour:"#08695a"},
    {label:"2017–18 LiDAR match",value:item.reference?.height,colour:"#b75928"},
  ].flatMap(r=>r.value==null ? [] : [{...r,value:r.value,unit:"m"}]);
  return <>
    {item.trial && <div className="ex-switch" role="group" aria-label="Height comparison">
      <button type="button" aria-pressed={!near} onClick={()=>setNear(false)}>One photo</button>
      <button type="button" aria-pressed={near} onClick={()=>setNear(true)}>Neighbourhood</button>
    </div>}
    <Bars rows={rows}/>
    <p className="ex-note">{trial?.fallback ? "No trial estimate. "+nice(trial.fallback)+"." : item.trial ?
      "The trial uses "+(near ? "nearby trees across photos" : "other trees in this photo")+" to adjust crown size." : ""}
      {" "}{item.reference ? "The older LiDAR match cannot verify today’s height." : "No unambiguous historical height match."}</p>
    {study && <a className="ex-text" href="/explore/study">Tree height study <ArrowUpRight size={15}/></a>}
  </>;
}

function Detail({ item, data }: { item: Item; data:PropertyData }) {
  const facts: Fact[] = [...item.facts ?? []];
  const official=data.address.uuid.startsWith("vicmap-addr-");
  const link=sceneLink(item,official ? undefined : data.address.id);
  if (item.radius!=null) facts.push({name:"Crown radius",value:item.radius,unit:"m"});
  if (item.lotShare!=null) facts.push({name:"Over the lot",value:item.lotShare*100,unit:"%"});
  if (item.stripShare!=null && item.stripShare>.001) facts.push({name:"Over the strip",value:item.stripShare*100,unit:"%"});
  const tree = item.kind==="tree";
  return <>
    <div className="ex-kicker">{item.source}</div>
    <h2 className="ex-object-title">{item.label}</h2>
    <dl className="ex-numbers">
      {item.area!=null && <Pair label="Plan area" value={item.area} unit="m²"/>}
      {item.height!=null && <Pair label={item.kind==="primary" ? "Peak" : item.shape==="point" ? "2017–18 height" : "Height"} value={item.height} unit="m"/>}
      {item.width!=null && <Pair label="Width" value={item.width} unit="m"/>}
      {item.length!=null && !tree && <Pair label="Length" value={item.length} unit="m"/>}
    </dl>
    {tree && <TreeComparison item={item} study={data.study}/>}
    {facts.length>0 && <Facts facts={facts}/>}
    {item.notes && <p className="ex-note">{item.notes}</p>}
    <div className="ex-links">
      {item.group==="roofs" && !official && <a href={mapLink(data,true)} className="ex-text">Open 3D Studio <ArrowUpRight size={15}/></a>}
      {item.recordPrefix && <button type="button" className="ex-text"
        onClick={()=>changeQuery({record:"1",recordFeature:item.recordPrefix!,recordField:null},true)}>
        Check this feature <ChevronRight size={15}/></button>}
      {link && <a href={link} className="ex-text">Inspect source photo <ArrowUpRight size={15}/></a>}
    </div>
  </>;
}

export default function Insights({ data,layer,item,go,select,explicit,pending,metric,inspect,sample,ufi }: {
  ufi?:number; sample:number;
  inspect:(sample:number)=>void;
  data:PropertyData; layer:Layer; item?:Item; go:(layer:Layer)=>void; select:(key:string)=>void; explicit:boolean; pending:boolean; metric?:Metric;
}) {
  const street = item && ["strip","frontage"].includes(item.kind);
  const overview = layer==="overview" && !explicit;
  if (layer==="elevation" && (!item || item.group==="elevation")) {
    const marks=!pending && data.surveyMarks && <ProfileSurveyMarks address={data.address} ufi={ufi}
      data={data.surveyMarks} mapUrl={mapLink(data,false,false,!!data.elevation)}/>;
    if (!data.elevation) return <section className="ex-insights ex-none">
      <h2>{pending ? "Checking elevation…" : marks ? "Lot profile unavailable" : "Elevation unavailable"}</h2>
      <p>Land slope needs one mapped lot with enough nearby ground measurements.
        {marks && " Nearby survey marks describe individual points."}</p>
      {marks}
      <button type="button" className="ex-text" onClick={()=>go("overview")}>Site overview <ChevronRight size={15}/></button>
    </section>;
    const section=activeProfile(data.elevation,item?.key);
    return <section className="ex-insights" aria-label="Elevation details">
      <div className="ex-kicker">Estimated ground elevation</div>
      {item?.kind==="contour" && <p className="ex-note">Selected {item.label}</p>}
      <GroundProfile at={sample} site={data.elevation} selected={item?.key} select={select} inspect={inspect}/>
      {marks}
      <div className="ex-links">
        <a className="ex-text" href={explorerLink(data.address,"elevation")+(data.street.length ? "&section=1" : "&runoff=1")}>Street &amp; runoff <ArrowUpRight size={15}/></a>
        <a className="ex-text" href={mapLink(data,false,false,true)}>Show terrain on map <ArrowUpRight size={15}/></a>
        {section && <button type="button" className="ex-text" onClick={()=>download(profileCsv(data,section),
          "addr-"+data.address.id+"-profile.csv","text/csv;charset=utf-8")}><Download size={15}/>Profile CSV</button>}
      </div>
    </section>;
  }
  if (!item && !pending && (metric==="solar" || metric==="pool") && data.metrics[metric]!=null) {
    return <section className="ex-insights ex-none">
      <h2>Earlier detection</h2>
      <p>The saved analysis flagged {metric==="solar" ? "solar panels" : "a possible pool"}. No matching outline is available in the current view.</p>
      <button type="button" className="ex-text" onClick={()=>go("overview")}>Site overview <ChevronRight size={15}/></button>
    </section>;
  }
  if (!item && !overview) return <section className="ex-insights ex-none">
    <h2>{pending ? "Checking photos…" : layer==="street" ? "Frontage unavailable" : "No linked features"}</h2>
    <p>{pending ? "The property register is ready. Photo details will appear here." : layer==="street"
      ? "This address has no supported straight edge along a mapped road in the local coverage area."
      : "There are no supported features in this layer. Coverage varies by address and photo."}</p>
    {!pending && <button type="button" className="ex-text" onClick={()=>go("overview")}>Site overview <ChevronRight size={15}/></button>}
  </section>;
  return <section className="ex-insights" aria-label="Feature details">
    {explicit && !street && (layer==="street" || layer==="overview") &&
      <button type="button" className="ex-text ex-back" onClick={()=>select(layer==="street" && item?.group==="street" ? item.key.split("-").slice(0,2).join("-") : "")}><ArrowLeft size={15}/>{layer==="street" ? "Nature strip" : "Site overview"}</button>}
    {overview ? <Overview data={data} go={go}/> : street ? <Street data={data} item={item} select={select}/> : item && <Detail data={data} item={item}/>}
  </section>;
}
