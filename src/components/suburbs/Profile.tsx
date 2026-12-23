"use client";

import { useEffect,useState,type ReactNode } from "react";
import Link from "next/link";
import Image from "next/image";
import BriefLink from "../brief/BriefLink";
import Discuss from "../community/Discuss";
import Landscape from "../community/Landscape";
import { ArrowRight,ArrowUpRight,BookOpen,Check,ChevronRight,Pill,School,ShoppingBasket,Stethoscope,Trees,type LucideIcon } from "lucide-react";
import { hasOriginalLandscape,landscapeSrc,printNotes } from "@/lib/community/landscapes";
import { useEvidence } from "@/lib/sites/client";
import { count,growth,money,number,percent,period,unit,zone } from "@/lib/suburbs/format";
import { returnToSearch,suburbUrl } from "@/lib/suburbs/links";
import { locationPath,stateNames,type Boundary,type Profile as ProfileData,type Suburb } from "@/lib/suburbs/types";
import Reel from "../shell/Reel";
import { Facts,Failure,Loading,Section,Shell,Sources,useQuery } from "./Common";
import Compare,{codesFrom,toggleCode} from "./Comparison";
import LocalMap from "./LocalMap";
import Market from "./Market";
import Properties from "./Properties";
import { SaveButton } from "./Saved";
import ui from "./profile.module.css";

type Value=number|null|undefined;
const known=(values:[string,Value][])=>values.filter((row):row is [string,number]=>row[1]!=null && row[1]>0);

/** One bar split between parts of a whole. What the source leaves out stays blank, and the key says so. */
function Share({label,parts,rest}:{label:string;parts:[string,Value][];rest:string}) {
  const rows=known(parts);
  const left=100-rows.reduce((sum,[,value])=>sum+value,0);
  if (!rows.length) return null;
  return <figure className={ui.share} aria-label={label}>
    <div aria-hidden>{rows.map(([name,value],i)=><i key={name} data-part={i} style={{flexGrow:value}}/>)}
      {left>.5 && <i data-part="rest" style={{flexGrow:left}}/>}</div>
    <ul>{rows.map(([name,value],i)=><li key={name} data-part={i}><strong>{percent(value)}</strong> {name}</li>)}
      {left>.5 && <li data-part="rest"><strong>{percent(left)}</strong> {rest}</li>}</ul>
  </figure>;
}

function Bars({values}:{values:[string,Value][]}) {
  return <dl className="su-bars">{values.map(([label,value])=><div key={label}>
    <dt>{label}</dt><dd><span>{value!=null && <i style={{width:Math.max(0,Math.min(100,value))+"%"}}/>}</span>{percent(value)}</dd>
  </div>)}</dl>;
}

function Figure({value,label,note}:{value:string;label:string;note:ReactNode}) {
  return <div className={ui.figure} data-missing={value==="—"}>
    <strong>{value==="—" ? "Not available" : value}</strong><span>{label}</span><small>{note}</small></div>;
}

function People({data:{suburb:s,census:c}}:{data:ProfileData}) {
  return <Section id="population" title="People" action={<p>2021 Census</p>}>
    <div className={ui.figures}>
      <Figure value={number(s.medianAge)} label="is the median age" note="Half are younger, half are older"/>
      <Figure value={money(c.median_weekly_per_income)} label="a week is the median personal income"
        note={"Household: "+(s.medianIncome==null ? "not available" : money(s.medianIncome)+" a week")}/>
      <Figure value={s.population==null || !(s.areaKm2>0) ? "—" : number(s.population/s.areaKm2)} label="residents per km²"
        note={(s.population==null ? "No resident count" : count(s.population,"resident"))+" on "+unit(s.areaKm2," km²",2)}/>
    </div>
    <div className={ui.pair}>
      <div><h3>Work and study</h3><Facts rows={[
        ["Bachelor’s degree or higher",percent(c.pct_bachelor_or_higher)],
        ["Labour force participation",percent(c.labour_force_participation_rate)],
        ["Unemployment",percent(c.unemployment_rate)],
      ]}/></div>
      <div><h3>Advantage and disadvantage</h3><Decile value={c.seifa_irsad_decile_aus}/></div>
    </div>
  </Section>;
}

function Decile({value}:{value:Value}) {
  return <>
    {value==null ? <p className="su-note">No national ranking is available for this locality.</p> :
      <div className={ui.decile} role="img" aria-label={"Decile "+value+" of 10"}>
        {Array.from({length:10},(_,i)=><i key={i} data-on={i+1===value}>{i+1}</i>)}
      </div>}
    <p className="su-meta">The ABS IRSAD decile compares areas nationally. Higher deciles indicate greater relative advantage.</p>
  </>;
}

function Homes({data:{census:c}}:{data:ProfileData}) {
  const held:[string,Value][]=[["owned outright",c.pct_owned_outright],["with a mortgage",c.pct_owned_mortgage],["rented",c.pct_rented]];
  const [most]=known(held).sort((a,b)=>b[1]-a[1]);
  const heading=!most ? "How homes are held" : most[0]==="rented" ? "Renting is the most common" :
    most[0]==="owned outright" ? "Owning outright is the most common" : "Paying off a mortgage is the most common";
  return <Section id="homes" title="Homes" action={<p>{c.dwelling_count!=null ? count(c.dwelling_count,"dwelling")+" · " : ""}2021 Census</p>}>
    <div className={ui.pair}>
      <div><h3>{heading}</h3>
        <Share label="How homes are held" rest="other or not stated" parts={held}/>
        {!most && <p className="su-note">Tenure is unavailable for this locality.</p>}</div>
      <div><h3>What’s built, and who lives there</h3>
        <Bars values={[["Separate houses",c.pct_separate_house],["Flats and apartments",c.pct_flat_apartment],
          ["One-person households",c.pct_lone_person_household],["Couples with children",c.pct_couple_with_children]]}/></div>
    </div>
    <p className="su-meta">Dwelling type, tenure and household composition are separate measures. Only selected categories are shown.</p>
  </Section>;
}

function Tile({icon:Icon,label,value,note}:{icon:LucideIcon;label:string;value:Value;note?:string}) {
  return <li data-missing={value==null}><Icon size={24} aria-hidden/><span>{label}</span>
    <strong>{value==null ? "Not available" : number(value)}</strong>{note && <small>{note}</small>}</li>;
}

function Lifestyle({data:{amenities:a,connectivity:c,suburb:s}}:{data:ProfileData}) {
  const kinds=known([["government",a.schoolsGov],["Catholic",a.schoolsCatholic],["independent",a.schoolsIndependent]]);
  const near=([["Supermarket",a.nearestSupermarketKm],["Train station",a.nearestTrainKm],["Secondary school",a.nearestSecondaryKm],
    ["Hospital",a.nearestHospitalKm],["Coast",a.distToCoastKm]] as [string,Value][])
    .sort((x,y)=>(x[1]??Infinity)-(y[1]??Infinity));
  // The coast can be hundreds of kilometres away. Scale to the errands instead.
  const reach=Math.max(1,...near.filter(([name])=>name!=="Coast").map(([,km])=>km??0));
  return <Section id="lifestyle" title="Day to day">
    <ul className={ui.tiles}>
      <Tile icon={School} label="Schools" value={a.schoolsTotal} note={kinds.map(([name,n])=>number(n)+" "+name).join(", ")}/>
      <Tile icon={ShoppingBasket} label="Supermarkets" value={a.supermarketsTotal}/>
      <Tile icon={Trees} label="Parks" value={a.parksCount}/>
      <Tile icon={Stethoscope} label="GP clinics" value={a.gpCount}/>
      <Tile icon={Pill} label="Pharmacies" value={a.pharmacyCount}/>
      <Tile icon={BookOpen} label="Libraries" value={a.librariesCount}/>
    </ul>
    <div className={ui.pair}>
      <div><h3>How far to the nearest</h3>
        <dl className={ui.near}>{near.map(([name,km])=><div key={name}><dt>{name}</dt>
          <dd><span aria-hidden>{km!=null && <i data-far={km>reach} style={{width:Math.max(2,Math.min(100,km/reach*100))+"%"}}/>}</span>{unit(km," km")}</dd></div>)}</dl>
        <p className="su-meta">Distances are suburb estimates. Check routes, school enrolment areas and broadband at the address.</p></div>
      <div><h3>Within reach and online</h3><Facts rows={[
        ["Amenity density",unit(s.amenityScore," / 100")],
        ["NBN technology",c?.tech],["Connectivity score",number(c?.score)],
      ]}/></div>
    </div>
  </Section>;
}

function Climb({low,middle,high}:{low:Value;middle:Value;high:Value}) {
  if (low==null || high==null || high<=low) return null;
  const at=middle==null ? undefined : Math.max(0,Math.min(100,(middle-low)/(high-low)*100));
  return <figure className={ui.climb} aria-label={"Ground from "+number(low)+" to "+number(high)+" metres above sea level"}>
    <svg viewBox="0 0 300 90" preserveAspectRatio="none" aria-hidden><path d="M0 84L300 12V90H0Z"/></svg>
    {at!=null && <i style={{left:at+"%"}} aria-hidden/>}
    <figcaption><span><strong>{unit(low," m",0)}</strong> lowest</span>
      {middle!=null && <span><strong>{unit(middle," m",0)}</strong> median</span>}
      <span><strong>{unit(high," m",0)}</strong> highest</span></figcaption>
  </figure>;
}

function Environment({data:{suburb:s,hazards:h,heat,elevation:e}}:{data:ProfileData}) {
  const climb=e.elevationMinM!=null && e.elevationMaxM!=null && e.elevationMaxM>e.elevationMinM;
  return <Section id="environment" title="Land and nature">
    <div className={ui.pair}>
      <div><h3>How the ground lies</h3>
        <Climb low={e.elevationMinM} middle={s.elevationM} high={e.elevationMaxM}/>
        <Facts rows={[
          ...(climb ? [] : [["Median elevation",unit(s.elevationM," m")],["Lowest sample",unit(e.elevationMinM," m")],
            ["Highest sample",unit(e.elevationMaxM," m")]] as [string,ReactNode][]),
          ["Tree cover",percent(heat?.treePercent)],["Vegetation cover",percent(heat?.vegetationPercent)],
          ["Surface heat excess",unit(heat?.excessC," °C")]]}/>
        <p className="su-meta">{heat ? "Historical Melbourne heat layer, labelled 2018. Source dates differ. Excess is relative to the study’s non-urban baseline." :
          "Urban heat and canopy evidence is unavailable for this locality."}</p>
      </div>
      <div><h3>Mapped area</h3><Bars values={[
        ["Flood planning",s.floodPercent],["Bushfire prone",s.bushfirePercent],["Permanent water",h.permanentWaterSharePct],
      ]}/><p className="su-meta">{h.floodSource??"No flood planning layer available."}</p>
        <p className="su-meta">{h.bushfireSource??"No bushfire layer available."}</p>
        <p className="su-note">These shares describe the whole locality. Check the parcel, drainage and official advice for site-specific exposure.</p>
      </div>
    </div>
  </Section>;
}

function Planning({data:{suburb:s,planning:p,council:c}}:{data:ProfileData}) {
  const parts=Object.entries(p?.zoneSharesPct??{}).sort((a,b)=>(b[1]??0)-(a[1]??0));
  const authority=c?.website && /^https?:\/\//.test(c.website) ?
    <a href={c.website} target="_blank" rel="noreferrer" className="su-text">{c.displayName} <ArrowUpRight size={15}/></a> : c?.displayName;
  return <Section id="planning" title="Planning and council" action={authority}>
    <div className={ui.pair}>
      <div><h3>What the land is zoned for</h3>
        {parts.length ? <>
          <Share label="Zone mix" rest="other zones or unmapped" parts={parts.slice(0,4).map(([k,v])=>[zone(k),v])}/>
          {parts.length>4 && <details><summary>All {number(parts.length)} zones</summary><Bars values={parts.map(([k,v])=>[zone(k),v])}/></details>}
        </> : <p className="su-note">{p && s.planningCoverage!=null && s.planningCoverage<50 ?
            "Less than half the locality has zoning coverage. Zone mix and heritage shares are withheld." :
            "No zone composition is available. Check the relevant council’s planning map."}</p>}
        <p className="su-meta">Shares use the whole locality. Unmapped land stays unknown.</p>
      </div>
      <div><h3>Controls and heritage</h3>
        <Facts rows={[
          ["Zoning coverage",percent(s.planningCoverage)],["Heritage area",percent(p?.heritageSharePct)],
          ["Mapped heritage items",number(p?.heritageItemCount)],["Council area share",c?.share!=null ? percent(c.share*100) : "—"],
          ...(p?.nswHeightMedianM!=null || p?.nswMinLotMedianM2!=null || p?.nswFsrMedian!=null ? [
            ["Median height control",unit(p.nswHeightMedianM," m")],["Median minimum lot",unit(p.nswMinLotMedianM2," m²")],
            ["Median floor space ratio",number(p.nswFsrMedian,2)],
          ] as [string,ReactNode][] : []),
        ]}/>
        {!!p?.planningInstruments?.length && <p className="su-meta">{p.planningInstruments.join(" · ")}</p>}
        <p className="su-meta">Confirm site-specific controls and approval requirements with the planning authority.</p>
      </div>
    </div>
  </Section>;
}

/** A suburb's own print when it has one, and the first letter on sky blue when it doesn't. */
function Print({s}:{s:Suburb}) {
  const [failed,setFailed]=useState(false);
  const own=hasOriginalLandscape(s.salCode) && !failed;
  return <span className={ui.print} aria-hidden>{own ?
    <Image alt="" src={landscapeSrc(s.salCode)} fill sizes="260px" style={{objectPosition:"70% center"}} onError={()=>setFailed(true)}/> : s.name[0]}</span>;
}

function Places({title,places,codes,toggle}:{title:string;places:Suburb[];codes:string[];toggle:(sal:string)=>void}) {
  return <Reel label={title} noun={places.length===1 ? "place" : "places"} width={236} strip={places.map(s=><Print key={s.salCode} s={s}/>)}>
    {places.map(s=>{
      const added=codes.includes(s.salCode);
      return <article key={s.salCode} className={ui.place}>
        <Link prefetch={false} href={locationPath(s)}><Print s={s}/><strong>{s.name}</strong>
          <small>{s.state} {s.postcodes[0]}{s.population!=null && " · "+count(s.population,"resident")}</small></Link>
        <button className="su-button su-small" aria-label={(added ? "Remove " : "Compare ")+s.name} aria-pressed={added}
          disabled={!added && codes.length>=6} onClick={()=>toggle(s.salCode)}>{added ? <><Check size={14}/>Added</> : "Compare"}</button>
      </article>;
    })}
  </Reel>;
}

const sections=[["population","People"],["homes","Homes"],["market","Prices"],["lifestyle","Day to day"],["environment","Land and nature"],
  ["planning","Planning"],["properties","Addresses"],["compare","Compare"]] as const;

/** The section that crosses the upper third of the window. */
function useSectionInView() {
  const [current,setCurrent]=useState("");
  useEffect(()=>{
    const watch=new IntersectionObserver(entries=>{
      for (const entry of entries) {
        if (entry.isIntersecting) setCurrent(entry.target.id);
        else setCurrent(old=>old===entry.target.id ? "" : old);
      }
    },{rootMargin:"-30% 0px -69% 0px"});
    for (const [id] of sections) {
      const element=document.getElementById(id);
      if (element) watch.observe(element);
    }
    return ()=>watch.disconnect();
  },[]);
  return current;
}

function Body({data}:{data:ProfileData}) {
  const {suburb:s,release,neighbours,similar}=data;
  const {params,change}=useQuery();
  const {version}=release;
  const detail=useEvidence<Boundary>(suburbUrl("suburbBoundary",s.salCode,new URLSearchParams({version})));
  const codes=codesFrom(params.get("compare"),s.salCode);
  const setCodes=(next:string[])=>change({compare:next.length>1 ? next.join(",") : null});
  const toggle=(sal:string)=>setCodes(toggleCode(codes,sal));
  const from=params.get("from")??"";
  const current=useSectionInView();
  useEffect(()=>{
    const id=window.location.hash.slice(1);
    if (sections.some(([section])=>section===id)) document.getElementById(id)?.scrollIntoView();
  },[s.salCode]);
  return <>
    <nav className={"su-nav "+ui.jump} aria-label="Suburb profile">{sections.map(([id,name])=>
      <a key={id} href={"#"+id} aria-current={current===id ? "true" : undefined}>{name}</a>)}</nav>
    <div className={"su-overview "+ui.overview}>
      <div className="su-overview-map">
        <LocalMap s={s} boundary={detail} version={version} neighbours={neighbours}/>
      </div>
      <div className="su-overview-info">
        <div className="su-highlights">
          <div><p>House median · {s.price==null ? "official" : period(s)}</p><strong>{s.price==null ? "Unavailable" : money(s.price)}</strong>
            <small>{s.growth==null ? "Annual change unavailable" : growth(s.growth)+" in one year"}</small></div>
          <div><p>Population</p><strong>{number(s.population)}</strong><small>2021 Census</small></div>
          <div><p>Household income</p><strong>{money(s.medianIncome)}</strong><small>Per week · 2021</small></div>
          <div><p>Median rent</p><strong>{money(s.medianRent)}</strong><small>Per week · 2021</small></div>
        </div>
        <div className="su-context">
          <p>{s.zone ? zone(s.zone)+" is the largest mapped zone." : "Zone mix is unavailable."}
            {data.census.pct_separate_house!=null && " Separate houses account for "+percent(data.census.pct_separate_house)+" of dwellings."}</p>
          <p className="su-meta">{s.postcodes.length ? "Approximate postal areas · "+s.postcodes.join(", ") : "No postcode association available"}</p>
          <p className="su-coverage">{s.addresses ? "Partial property register" : "Suburb profile only · no installed addresses"}</p>
        </div>
      </div>
    </div>
    <People data={data}/><Homes data={data}/>
    <Section id="market" title={s.price==null ? "Prices" : money(s.price)+" is the median house price"}
      action={s.price!=null && <p>{period(s)}{s.growth!=null && " · "+growth(s.growth)+" in one year"}</p>}><Market data={data}/></Section>
    <Lifestyle data={data}/><Environment data={data}/><Planning data={data}/>
    <Properties profile={data} boundary={detail}/>
    <Section id="compare" title="Compare suburbs">
      <Compare codes={codes} change={setCodes} base={s.salCode} version={version} from={from}/>
      <div className={ui.places}>
        <h3>Next door</h3>
        {neighbours.length ? <Places title="Neighbouring localities" places={neighbours} codes={codes} toggle={toggle}/> :
          <p>No shared locality edges recorded.</p>}
      </div>
      <div className={ui.places}>
        <h3>Suburbs like this one</h3>
        {similar.length ? <Places title="Similar localities" places={similar} codes={codes} toggle={toggle}/> :
          <p>Insufficient data to rank similar localities.</p>}
        <p className="su-meta">Same state, ranked by population, household income and amenity score.</p>
      </div>
    </Section>
    <Sources release={data.release}/>
  </>;
}

function Masthead({s,scene,council,from}:{s:Suburb;scene:string;council?:string;from:string|null}) {
  const note=printNotes[scene];
  const facts=[council,unit(s.areaKm2," km²",2),s.postcodes[0] && "Postcode "+s.postcodes[0],"ABS locality "+s.salCode].filter(Boolean);
  return <header className={ui.masthead} data-long={s.name.length>14}>
    <Landscape key={scene} scene={scene} sal={s.salCode}/>
    <nav aria-label="Where you are" className={ui.trail}>
      <Link prefetch={false} href={returnToSearch(from)}>Suburbs</Link><ChevronRight size={14} aria-hidden/>
      <Link prefetch={false} href={"/suburbs?state="+s.state}>{stateNames[s.state as keyof typeof stateNames]??s.state}</Link>
    </nav>
    <h1>{s.name}</h1>
    <p>{facts.join(" · ")}</p>
    <div className="su-actions">
      {s.addresses>0 && <a className="su-button su-primary" href="#properties">Browse {count(s.addresses,"address","addresses")} <ArrowRight size={16}/></a>}
      <SaveButton item={{id:s.salCode,kind:"suburb",label:s.name+", "+s.state}}/>
      <BriefLink place={s.salCode}/>
      <Discuss includeUpdates place={s.salCode} label="Discuss suburb"/>
      <a className="su-button" href="#compare">Compare suburbs</a>
    </div>
    <small className={ui.credit}>AI illustration inspired by the wider area. {note ?
      <>{note.text} <a href={note.url} target="_blank" rel="noopener noreferrer">{note.publisher}&nbsp;↗</a></> :
      "The buildings, terrain and distances may differ from the actual place."}</small>
  </header>;
}

export default function Profile({s,scene}:{s:Suburb;scene:string}) {
  const {params}=useQuery();
  const {data,pending,error,retry}=useEvidence<ProfileData>(suburbUrl("suburbProfile",s.salCode));
  return <Shell briefPlace={s.salCode}><main className={"su-width su-profile "+ui.page}>
    <Masthead s={s} scene={scene} council={data?.council?.displayName} from={params.get("from")}/>
    {pending && <Loading text={"Opening "+s.name+"…"}/>}
    {error && <Failure message={error} retry={retry}/>}
    {data && <Body key={data.suburb.salCode} data={data}/>}
  </main></Shell>;
}
