"use client";

import { useEffect,useRef,useState,type ReactNode } from "react";
import Link from "next/link";
import { ArrowRight,ArrowUpRight,BookOpen,Check,Columns3,MapPinned,Pill,School,ShoppingBasket,Stethoscope,Trees,Wifi,type LucideIcon } from "lucide-react";
import { useEvidence } from "@/lib/evidence-client";
import { councilName,count,growth,money,number,percent,period,portion,unit,zone } from "@/lib/suburbs/format";
import { returnToSearch,suburbUrl } from "@/lib/suburbs/links";
import { councilPath,councilSlug } from "@/lib/council/links";
import { publicSite } from "@/lib/public/mode";
import { locationPath,stateNames,type Boundary,type Profile as ProfileData,type Suburb } from "@/lib/suburbs/types";
import { useVisit } from "@/components/public/shell";
import { Above,Discuss,ForSale,Ladder,Properties } from "@/components/public/held";
import Reel from "../shell/Reel";
import { Facts,Failure,Loading,Section,Shell,Sources,useQuery } from "./Common";
import Compare,{codesFrom,toggleCode} from "./Comparison";
import LocalMap from "./LocalMap";
import Market from "./Market";
import Masthead from "./Masthead";
import Print from "./Print";
import { SaveButton } from "./Saved";
import { InShort,Onward } from "./Short";
import { Bars,Figure,Share,known,type Value } from "./Figures";
import shared from "./figures.module.css";
import ui from "./profile.module.css";

function People({data:{suburb:s,census:c}}:{data:ProfileData}) {
  const crowd=s.population==null || !(s.areaKm2>0) ? null : s.population/s.areaKm2;
  // Less than one person in a square kilometre isn’t none.
  const density=number(crowd,crowd!=null && crowd<1 ? 2 : 0);
  return <section id="population" className={"su-section "+ui.people} aria-label="People">
    <h2 className="sr-only">People</h2>
    <div className={shared.figures} data-lead>
      <Figure value={number(s.population)} label={s.population===1 ? "person" : "people"} note="Census 2021"/>
      <Figure value={number(s.medianAge)} label="is the median age" note="Census 2021"/>
      <Figure value={money(s.medianIncome)} label="a week is the median household income" note="Census 2021"/>
      <Figure value={density} label="residents per km²" note={s.areaKm2==null ? undefined : "Across "+unit(s.areaKm2," km²",2)}/>
    </div>
    <div className={shared.pair}>
      <div><h3>Work and study</h3><Facts rows={[
        ["Bachelor’s degree or higher",percent(c.pct_bachelor_or_higher)],
        ["Labour force participation",percent(c.labour_force_participation_rate)],
        ["Unemployment",percent(c.unemployment_rate)],
        ["Median personal income a week",money(c.median_weekly_per_income)],
      ]}/></div>
      <div><h3>Advantage and disadvantage</h3><Decile value={c.seifa_irsad_decile_aus}/></div>
    </div>
  </section>;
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

const ways:Record<string,string>={"owned outright":"own it outright","with a mortgage":"are paying it off",rented:"rent"};
function Homes({data:{census:c}}:{data:ProfileData}) {
  const held=known([["with a mortgage",c.pct_owned_mortgage],["owned outright",c.pct_owned_outright],["rented",c.pct_rented]]);
  const [most]=[...held].sort((a,b)=>b[1]-a[1]);
  const [built]=known([["separate houses",c.pct_separate_house],["flats and apartments",c.pct_flat_apartment]]).sort((a,b)=>b[1]-a[1]);
  return <section className="su-section" id="homes" data-tone="tint" aria-label="Homes">
    <div className={shared.pair}>
      <div><h2>{most ? portion(most[1])+" "+ways[most[0]] : "How homes are held"}</h2>
        <Share label="How homes are held" rest="other or not stated" parts={held}/>
        {!most && <p className="su-note">Tenure is unavailable for this locality.</p>}</div>
      <div><h2>{built ? portion(built[1])+" are "+built[0] : "What’s built"}</h2>
        <Bars values={[["Separate houses",c.pct_separate_house],["Flats and apartments",c.pct_flat_apartment],
          ["One-person households",c.pct_lone_person_household],["Couples with children",c.pct_couple_with_children]]}/></div>
    </div>
    <p className="su-meta">Census 2021{c.dwelling_count!=null && ", "+count(c.dwelling_count,"dwelling")}. Dwelling type, tenure and household composition are separate measures. Only selected categories are shown.</p>
  </section>;
}

function Tile({icon:Icon,label,value,note}:{icon:LucideIcon;label:string;value:ReactNode;note?:string}) {
  return <li data-missing={value==null}><Icon size={24} aria-hidden/><span>{label}</span>
    <strong>{value==null ? "Not available" : value}</strong>{note && <small>{note}</small>}</li>;
}

function Lifestyle({data:{amenities:a,connectivity:c,suburb:s}}:{data:ProfileData}) {
  const kinds=known([["government",a.schoolsGov],["Catholic",a.schoolsCatholic],["independent",a.schoolsIndependent]]);
  const near=([["Supermarket",a.nearestSupermarketKm],["Train station",a.nearestTrainKm],["Secondary school",a.nearestSecondaryKm],
    ["Hospital",a.nearestHospitalKm],["Coast",a.distToCoastKm]] as [string,Value][])
    .sort((x,y)=>(x[1]??Infinity)-(y[1]??Infinity));
  // The coast can be hundreds of kilometres away. Scale to the errands instead.
  const reach=Math.max(1,...near.filter(([name])=>name!=="Coast").map(([,km])=>km??0));
  const total=(n:Value)=>n==null ? undefined : number(n);
  return <Section id="lifestyle" title="Day to day" tone="tint" split>
    <div className={ui.reach}><p>What’s mapped in the suburb. Check walking routes, school enrolment areas and broadband at your own address.</p>
      <h3>How far to the nearest</h3>
      <dl className={ui.near}>{near.map(([name,km])=><div key={name}><dt>{name}</dt>
        <dd><span aria-hidden>{km!=null && <i data-far={km>reach} style={{width:Math.max(2,Math.min(100,km/reach*100))+"%"}}/>}</span>{unit(km," km")}</dd></div>)}</dl>
      <p className="su-meta">Distances are suburb estimates.</p></div>
    <ul className={ui.tiles}>
      <Tile icon={School} label="Schools" value={total(a.schoolsTotal)} note={kinds.map(([name,n])=>number(n)+" "+name).join(", ")}/>
      <Tile icon={ShoppingBasket} label="Supermarkets" value={total(a.supermarketsTotal)}/>
      <Tile icon={Trees} label="Parks" value={total(a.parksCount)}/>
      <Tile icon={BookOpen} label="Libraries" value={total(a.librariesCount)}/>
      <Tile icon={Stethoscope} label="GP clinics" value={total(a.gpCount)}/>
      <Tile icon={Pill} label="Pharmacies" value={total(a.pharmacyCount)}/>
      <Tile icon={Wifi} label="NBN technology" value={c?.tech||undefined} note={c?.score==null ? undefined : "Connectivity score "+number(c.score)}/>
      <Tile icon={MapPinned} label="Amenity density" value={s.amenityScore==null ? undefined : number(s.amenityScore,1)+" of 100"} note="How much is close by"/>
    </ul>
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
    <div className={shared.pair}>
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
      ]}/><p className="su-meta">{h.floodSource??(publicSite && s.state!=="VIC" ? "addr shows flood planning areas for Victoria only." : "No flood planning layer available.")}</p>
        <p className="su-meta">{h.bushfireSource??(publicSite && s.state!=="VIC" ? "addr shows bushfire prone areas for Victoria only." : "No bushfire layer available.")}</p>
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
    <div className={shared.pair}>
      <div><h3>What the land is zoned for</h3>
        {parts.length ? <>
          <Share label="Zone mix" rest="other zones or unmapped" parts={parts.slice(0,4).map(([k,v])=>[zone(k),v])}/>
          {parts.length>4 && <details><summary>All {number(parts.length)} zones</summary><Bars values={parts.map(([k,v])=>[zone(k),v])}/></details>}
        </> : <p className="su-note">{p && s.planningCoverage!=null && s.planningCoverage<50 ?
            "Less than half the locality has zoning coverage. Zone mix and heritage shares are withheld." :
            (publicSite && s.state!=="VIC" ? "addr shows zoning for Victoria only. " : "No zone composition is available. ")+"Check the relevant council’s planning map."}</p>}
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
        {councilPage(c) && <Link prefetch={false} className="su-text" href={councilPage(c)+"?pick="+s.salCode}>
          {c?.displayName} through the council lenses <ArrowRight size={15}/></Link>}
      </div>
    </div>
  </Section>;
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

const every=[["population","People"],["homes","Homes"],["market","Prices"],["lifestyle","Day to day"],["environment","Land and nature"],
  ["planning","Planning"],["properties","Addresses"],["for-sale","For sale"],["compare","Compare"]] as const;
const sections=every.filter(([id])=>id!=="properties" || !publicSite);

/** The section that crosses the upper third of the window. */
function useSectionInView(homes:number) {
  const [current,setCurrent]=useState("");
  // Homes for sale join the page once they are read, so the watch starts again with them.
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
  },[homes]);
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
  const [homes,setHomes]=useState(0),menu=useRef<HTMLElement>(null);
  const current=useSectionInView(homes);
  useEffect(()=>{
    // The menu slides sideways on a phone. Keep the part being read in sight, without moving the page.
    const bar=menu.current,here=bar?.querySelector<HTMLElement>("[aria-current]");
    // Back above the first part, the menu starts from its first link again.
    if (bar && !here && (document.getElementById(sections[0][0])?.getBoundingClientRect().top ?? 0)>0) bar.scrollLeft=0;
    if (bar && here && (here.offsetLeft<bar.scrollLeft+12 || here.offsetLeft+here.offsetWidth>bar.scrollLeft+bar.clientWidth-16))
      bar.scrollLeft=here.offsetLeft-(bar.clientWidth-here.offsetWidth)/2;
  },[current]);
  useEffect(()=>{
    const id=window.location.hash.slice(1);
    if (sections.some(([section])=>section===id)) document.getElementById(id)?.scrollIntoView();
  },[s.salCode]);
  return <>
    <InShort data={data}/><Onward data={data} homes={homes} council={councilPage(data.council)}/>
    <nav className={"su-nav "+ui.jump} aria-label="Suburb profile" ref={menu}>{sections.filter(([id])=>id!=="for-sale" || homes>0).map(([id,name])=>
      <a key={id} href={"#"+id} aria-current={current===id ? "true" : undefined}>{name}</a>)}</nav>
    <Ladder sal={s.salCode}/>
    <People data={data}/><Homes data={data}/>
    <Section id="market" title={s.price==null ? "Prices" : money(s.price)+" is the median house price"}
      action={s.price!=null && <p>{period(s)}{s.growth!=null && " · "+growth(s.growth)+" in one year"}. Half of the houses sold went for more than this, and half for less.</p>}><Market data={data}/></Section>
    <Lifestyle data={data}/><Environment data={data}/>
    <Above sal={s.salCode}/>
    <Planning data={data}/>
    <Properties profile={data} boundary={detail}/>
    <ForSale id="for-sale" found={setHomes} title={"For sale in "+s.name} choose={homes=>homes.filter(h=>h.place?.sal===s.salCode)}/>
    <Section id="compare" title="Beside its neighbours">
      <div className={"su-overview "+ui.overview}>
        <div className="su-overview-map"><LocalMap s={s} boundary={detail} version={version} neighbours={neighbours}/></div>
        <div className="su-context">
          <p>{s.zone ? zone(s.zone)+" is the largest mapped zone." : "Zone mix is unavailable."}
            {data.census.pct_separate_house!=null && " Separate houses account for "+percent(data.census.pct_separate_house)+" of dwellings."}</p>
          <p>{s.postcodes.length ? "Approximate postal areas · "+s.postcodes.join(", ") : "No postcode association available"} · ABS locality {s.salCode}</p>
          {!publicSite && <p className="su-coverage">{s.addresses ? "Partial property register" : "Suburb profile only · no installed addresses"}</p>}
        </div>
      </div>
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

/** Opens the comparison further down, ready for a second name. */
function openCompare() {
  requestAnimationFrame(()=>document.querySelector<HTMLInputElement>("#compare .su-picker input")?.focus({preventScroll:true}));
}
const councilPage=(c?:ProfileData["council"])=>!publicSite && c?.kind==="council" && c.stateCode ? councilPath({state:c.stateCode,slug:councilSlug(c.displayName)}) : undefined;

function Head({s,scene,council,from}:{s:Suburb;scene:string;council?:ProfileData["council"];from:string|null}) {
  const facts=[s.areaKm2!=null && unit(s.areaKm2," km²",2),s.postcodes[0] && "Postcode "+s.postcodes[0]].filter(Boolean),page=councilPage(council);
  return <Masthead short scene={scene} sal={s.salCode} title={s.name} text={<>{council && <>{page ? <Link className={ui.council} href={page} prefetch={false}>{councilName(council.displayName)}</Link> : council.displayName} · </>}{facts.join(" · ")}</>} trail={[
    ["Suburbs",returnToSearch(from)],[stateNames[s.state as keyof typeof stateNames]??s.state,"/suburbs?state="+s.state]]}>
    <div className="su-actions">
      <SaveButton primary short item={{id:s.salCode,kind:"suburb",label:s.name+", "+s.state}}/>
      <a className="su-button" href="#compare" onClick={openCompare}><Columns3 size={16} aria-hidden/>Compare</a>
      <Discuss place={s.salCode} label="Discuss suburb" text="Discuss"/>
    </div>
  </Masthead>;
}

export default function Profile({s,scene}:{s:Suburb;scene:string}) {
  useVisit({kind:"suburb",id:s.salCode,title:s.name,detail:"Suburb, "+s.state,path:locationPath(s)});
  const {params}=useQuery();
  const {data,pending,error,retry}=useEvidence<ProfileData>(suburbUrl("suburbProfile",s.salCode));
  return <Shell briefPlace={s.salCode}><main className={"su-width su-profile "+ui.page}>
    <Head s={s} scene={scene} council={data?.council} from={params.get("from")}/>
    {pending && <Loading text={"Opening "+s.name+"…"}/>}
    {error && <Failure message={error} retry={retry}/>}
    {data && <Body key={data.suburb.salCode} data={data}/>}
  </main></Shell>;
}
