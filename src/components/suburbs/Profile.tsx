"use client";

import { useEffect } from "react";
import Link from "next/link";
import BriefLink from "../brief/BriefLink";
import Discuss from "../community/Discuss";
import { ArrowRight,ArrowUpRight,ChevronRight } from "lucide-react";
import { useEvidence } from "@/lib/sites/client";
import { count,growth,money,number,percent,period,unit,zone } from "@/lib/suburbs/format";
import { returnToSearch,suburbUrl } from "@/lib/suburbs/links";
import type { Boundary,Profile as ProfileData,Suburb } from "@/lib/suburbs/types";
import { Back,Facts,Failure,Loading,PlaceRow,Section,Shell,Sources,useQuery } from "./Common";
import Compare,{codesFrom,toggleCode} from "./Comparison";
import LocalMap from "./LocalMap";
import Market from "./Market";
import Properties from "./Properties";

function Bars({values}:{values:[string,number|null|undefined][]}) {
  return <dl className="su-bars">{values.map(([label,value])=><div key={label}>
    <dt>{label}</dt><dd><span>{value!=null && <i style={{width:Math.max(0,Math.min(100,value))+"%"}}/>}</span>{percent(value)}</dd>
  </div>)}</dl>;
}

function People({data:{suburb:s,census:c}}:{data:ProfileData}) {
  return <Section id="population" title="Population and housing" action={<p>2021 Census</p>}>
    <div className="su-twins">
      <div className="su-block"><h3>People and income</h3><Facts rows={[
        ["Residents",number(s.population)],["Median age",unit(s.medianAge," years")],
        ["Weekly household income",money(s.medianIncome)],["Weekly personal income",money(c.median_weekly_per_income)],
        ["Bachelor’s degree or higher",percent(c.pct_bachelor_or_higher)],["Labour force participation",percent(c.labour_force_participation_rate)],
        ["Unemployment",percent(c.unemployment_rate)],["Advantage and disadvantage decile",unit(c.seifa_irsad_decile_aus," / 10")],
      ]}/><p className="su-meta">The ABS IRSAD decile compares areas nationally. Higher deciles indicate greater relative advantage.</p></div>
      <div className="su-block"><h3>{number(c.dwelling_count)} dwellings</h3>
        <Bars values={[["Separate houses",c.pct_separate_house],["Flats and apartments",c.pct_flat_apartment],
          ["Owned outright",c.pct_owned_outright],["With a mortgage",c.pct_owned_mortgage],["Rented",c.pct_rented],
          ["One-person households",c.pct_lone_person_household],["Couples with children",c.pct_couple_with_children]]}/>
        <p className="su-meta">Dwelling type, tenure and household composition are separate measures. Only selected categories are shown.</p></div>
    </div>
  </Section>;
}

function Lifestyle({data:{amenities:a,connectivity:c,suburb:s}}:{data:ProfileData}) {
  const km=(v:number|null)=>unit(v," km");
  return <Section id="lifestyle" title="Lifestyle and transport">
    <div className="su-twins">
      <div className="su-block"><h3>Local amenities</h3><Facts rows={[
        ["Schools",number(a.schoolsTotal)],["Government schools",number(a.schoolsGov)],
        ["Catholic schools",number(a.schoolsCatholic)],["Independent schools",number(a.schoolsIndependent)],
        ["Supermarkets",number(a.supermarketsTotal)],["Parks",number(a.parksCount)],["Libraries",number(a.librariesCount)],
        ["GP clinics",number(a.gpCount)],["Pharmacies",number(a.pharmacyCount)],
      ]}/></div>
      <div className="su-block"><h3>Access and connectivity</h3><Facts rows={[
        ["Nearest train station",km(a.nearestTrainKm)],["Nearest secondary school",km(a.nearestSecondaryKm)],
        ["Nearest supermarket",km(a.nearestSupermarketKm)],["Nearest hospital",km(a.nearestHospitalKm)],
        ["Coast",km(a.distToCoastKm)],["NBN technology",c?.tech],["Connectivity score",number(c?.score)],["Amenity density",unit(s.amenityScore," / 100")],
      ]}/><p className="su-meta">Distances are suburb estimates. Check routes, school enrolment areas and broadband at the address.</p></div>
    </div>
  </Section>;
}

function Environment({data:{suburb:s,hazards:h,heat,elevation:e}}:{data:ProfileData}) {
  return <Section id="environment" title="Environment">
    <div className="su-twins">
      <div className="su-block"><h3>Elevation and vegetation</h3>
        <Facts rows={[["Median elevation",unit(s.elevationM," m")],["Lowest sample",unit(e.elevationMinM," m")],
          ["Highest sample",unit(e.elevationMaxM," m")],["Tree cover",percent(heat?.treePercent)],
          ["Vegetation cover",percent(heat?.vegetationPercent)],["Surface heat excess",unit(heat?.excessC," °C")]]}/>
        <p className="su-meta">{heat ? "Historical Melbourne heat layer, labelled 2018. Source dates differ. Excess is relative to the study’s non-urban baseline." :
          "Urban heat and canopy evidence is unavailable for this locality."}</p>
      </div>
      <div className="su-block"><h3>Mapped area</h3><Bars values={[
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
    <div className="su-twins">
      <div className="su-block"><h3>Zone composition</h3>
        {parts.length ? <Bars values={parts.map(([k,v])=>[zone(k),v])}/> :
          <p className="su-note">{p && s.planningCoverage!=null && s.planningCoverage<50 ?
            "Less than half the locality has zoning coverage. Zone mix and heritage shares are withheld." :
            "No zone composition is available. Check the relevant council’s planning map."}</p>}
        <p className="su-meta">Shares use the whole locality. Unmapped land stays unknown.</p>
      </div>
      <div className="su-block"><h3>Controls and heritage</h3>
        <Facts rows={[
          ["Zoning coverage",percent(s.planningCoverage)],["Heritage area",percent(p?.heritageSharePct)],
          ["Mapped heritage items",number(p?.heritageItemCount)],["Council area share",c?.share!=null ? percent(c.share*100) : "—"],
        ]}/>
        {(p?.nswHeightMedianM!=null || p?.nswMinLotMedianM2!=null || p?.nswFsrMedian!=null) && <Facts rows={[
          ["Median height control",unit(p.nswHeightMedianM," m")],["Median minimum lot",unit(p.nswMinLotMedianM2," m²")],
          ["Median floor space ratio",number(p.nswFsrMedian,2)],
        ]}/>}
        {!!p?.planningInstruments?.length && <p className="su-meta">{p.planningInstruments.join(" · ")}</p>}
        <p className="su-meta">Confirm site-specific controls and approval requirements with the planning authority.</p>
      </div>
    </div>
  </Section>;
}

const sections=["Properties","Market","Population","Lifestyle","Environment","Planning","Compare"];
function Body({data}:{data:ProfileData}) {
  const {suburb:s,release,neighbours,similar}=data;
  const {params,change}=useQuery();
  const {version}=release;
  const detail=useEvidence<Boundary>(suburbUrl("suburbBoundary",s.salCode,new URLSearchParams({version})));
  const codes=codesFrom(params.get("compare"),s.salCode);
  const setCodes=(next:string[])=>change({compare:next.length>1 ? next.join(",") : null});
  const from=params.get("from")??"";
  const nearby=(records:Suburb[])=>records.map(row=><PlaceRow key={row.salCode} s={row} checked={codes.includes(row.salCode)}
    disabled={codes.length>=6} toggle={()=>setCodes(toggleCode(codes,row.salCode))}/>);
  useEffect(()=>{
    const id=window.location.hash.slice(1);
    if (sections.some(section=>section.toLowerCase()===id)) document.getElementById(id)?.scrollIntoView();
  },[s.salCode]);
  return <>
    <div className="su-title">
      <div><h1>{s.name} <span>{s.state} {s.postcodes[0]}</span></h1>
        <p>{data.council?.displayName && data.council.displayName+" · "}{unit(s.areaKm2," km²",2)} · ABS locality {s.salCode}</p></div>
      <div className="su-actions">
        <BriefLink place={s.salCode}/>
        <Discuss includeUpdates place={s.salCode} label="Discuss suburb"/>
        <a className="su-button" href="#compare">Compare suburbs</a>
        {s.addresses>0 && <a className="su-button su-primary" href="#properties">Browse {count(s.addresses,"address","addresses")} <ArrowRight size={16}/></a>}
      </div>
    </div>
    <div className="su-overview">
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
          <p className="su-meta">{number(data.amenities.schoolsTotal)} schools · {number(data.amenities.parksCount)} parks · {number(data.amenities.supermarketsTotal)} supermarkets</p>
          <p className="su-meta">{s.postcodes.length ? "Approximate postal areas · "+s.postcodes.join(", ") : "No postcode association available"}</p>
          <p className="su-coverage">{s.addresses ? "Partial property register" : "Suburb profile only · no installed addresses"}</p>
        </div>
      </div>
    </div>
    <nav className="su-nav" aria-label="Suburb profile">{sections.map(section=><a key={section} href={"#"+section.toLowerCase()}>{section}</a>)}</nav>
    <Properties profile={data} boundary={detail}/>
    <Section id="market" title="Market"><Market data={data}/></Section>
    <People data={data}/><Lifestyle data={data}/><Environment data={data}/><Planning data={data}/>
    <Section id="compare" title="Compare suburbs">
      <Compare codes={codes} change={setCodes} base={s.salCode} version={version} from={from}/>
      <div className="su-twins">
        <div className="su-block"><h3>Neighbouring localities</h3>{nearby(neighbours.slice(0,8))}
          {!neighbours.length && <p>No shared locality edges recorded.</p>}
          {neighbours.length>8 && <details><summary>{neighbours.length-8} more</summary>{nearby(neighbours.slice(8))}</details>}</div>
        <div className="su-block"><h3>Similar localities</h3>{nearby(similar)}
          {!similar.length && <p>Insufficient data to rank similar localities.</p>}
          <p className="su-meta">Same state, ranked by population, household income and amenity score.</p></div>
      </div>
    </Section>
    <Sources release={data.release}/>
  </>;
}

export default function Profile({s}:{s:Suburb}) {
  const {params}=useQuery();
  const {data,pending,error,retry}=useEvidence<ProfileData>(suburbUrl("suburbProfile",s.salCode));
  return <Shell briefPlace={s.salCode}><main className="su-width su-profile">
    <div className="su-crumb">
      <Back href={returnToSearch(params.get("from"))}>Suburbs</Back><ChevronRight size={13}/>
      <Link href={"/suburbs?state="+s.state}>{s.state}</Link><ChevronRight size={13}/><span>{s.name}</span>
    </div>
    {pending && <Loading text={"Opening "+s.name+"…"}/>}
    {error && <><Failure message={error} retry={retry}/><BriefLink place={s.salCode}/></>}
    {data && <Body key={data.suburb.salCode} data={data}/>}
  </main></Shell>;
}
