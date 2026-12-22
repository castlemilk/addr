import { load } from "cheerio/slim";
import { snapshot } from "../../src/lib/suburbs/database";
import { states, stateNames } from "../../src/lib/suburbs/types";
import { describe, months, type Observation } from "../../src/lib/updates/model";
import { australian, check, day, type Input } from "./normalize";

// The same ordered SDMX dimensions drive the request, response validation
// and link to the original table. Empty dimensions vary by geography.
const units={UNIT_MEASURE:"NUM",UNIT_MULT:"0"};
const persons={UNIT_MEASURE:"PSNS"};
export const statistics={
  approvals:{name:"Building approvals",path:"industry/building-and-construction/building-approvals-australia",
    measure:"approvals",flow:"BA_LGA",units,dimensions:{
      MEASURE:"1",SECTOR:"9",WORK_TYPE:"TOT",BUILDING_TYPE:"TOT",REGION_TYPE:"",REGION:"",FREQ:"M"}},
  regional:{name:"Regional population",path:"people/population/regional-population",
    measure:"population",flow:"ERP_LGA",units:persons,dimensions:{MEASURE:"ERP",REGION_TYPE:"",REGION:"",FREQ:"A"}},
  population:{name:"Quarterly population",path:"people/population/national-state-and-territory-population",
    measure:"population",flow:"ERP_Q",units:persons,dimensions:{MEASURE:"1",SEX:"3",AGE:"TOT",REGION:"",FREQ:"Q"}},
  prices:{name:"Mean dwelling prices",path:"economy/price-indexes-and-inflation/total-value-dwellings",
    measure:"meanPrice",flow:"RES_DWELL_ST",units:{UNIT_MEASURE:"AUD",UNIT_MULT:"3"},dimensions:{MEASURE:"5",REGION:"",FREQ:"Q"}},
  completions:{name:"Completed dwellings",path:"industry/building-and-construction/building-activity-australia",
    measure:"completions",flow:"BUILDING_ACTIVITY",units,dimensions:{
      MEASURE:"M7",REGION:"",PRICE_ADJ:"CUR",BLD_WORK_TYPE:"TOT",SECTOR_OWN:"9",TYPE_BLDG:"TOT",TSEST:"10",FREQ:"Q"}},
  buyers:{name:"First home buyer lending",path:"economy/finance/lending-indicators",
    measure:"firstBuyerLoans",flow:"LEND_HOUSING",units,dimensions:{
      MEASURE:"FIN_NUM",DATA_ITEM:"NEWCOMMITS",LOAN_TYPE:"DV8368",LOAN_PURPOSE:"TOTHOUS",LENDER_TYPE:"TOT",
      HOUSING_PURPOSE:"DV5167_FHB",TSEST:"10",REGION:"",FREQ:"Q"}},
} as const;
export type Statistic=keyof typeof statistics;
const digits=(n:number)=>String(n).padStart(2,"0");
const number=new Intl.NumberFormat("en-AU");

function periodFor(key:Statistic,reference:string) {
  if (key==="regional") {
    const range=/^(\d{4})-(\d\d) financial year$/.exec(reference);
    check(range && (Number(range[1])+1)%100===Number(range[2]),"Unknown regional reference year");
    return String(Number(range[1])+1);
  }
  const match=/^([A-Z][a-z]+)(?: Quarter)? (\d{4})$/.exec(reference);
  const month=match ? months.indexOf(match[1])+1 : 0;
  check(match && month>0 && (key==="approvals" || month%3===0),"Unknown reference period");
  return match[2]+"-"+(key==="approvals" ? digits(month) : "Q"+month/3);
}

// Read the landing page before the API. The ABS rolls council series over
// into new datasets. Never guess the current vintage from the wall clock.
export function release(key:Statistic,html:string,today=australian.format(new Date())) {
  const $=load(html);
  const reference=$(".field--name-field-abs-reference-period .field__item").first().text().trim();
  const period=periodFor(key,reference);
  const date=/^(\d\d)\/(\d\d)\/(\d{4})\b/.exec($(".field--name-field-abs-release-date .field__item").first().text().trim());
  check(date,"Missing ABS release date");
  const publishedOn=day([date[3],date[2],date[1]].join("-"));
  check(publishedOn<=today,"Unreleased statistics");
  const spec=statistics[key];
  let flow:string=spec.flow;
  if (key==="approvals" || key==="regional") {
    const pattern=new RegExp("^"+spec.flow+"[0-9]{4}$");
    const datasets=$("a[href*='dataexplorer.abs.gov.au/']").toArray().map(el=>
      new URL($(el).attr("href")!).searchParams.get("df[id]")??"").filter(id=>pattern.test(id));
    check(datasets.length,"The release does not identify a council series");
    flow=datasets.sort().at(-1)!;
  }
  const selection=key==="regional" ? "all" : Object.values(spec.dimensions).join(".");
  const url="https://data.api.abs.gov.au/rest/data/"+flow+"/"+selection+"?lastNObservations=2&format=structurespecificdata";
  return {url,read:(xml:string)=>observations(key,xml,flow,period,publishedOn)};
}

function headline(name:string,obs:Observation) {
  const {value,period,measure,previous}=obs;
  const label=describe(measure,period);
  const figure=(n:number)=>(measure==="meanPrice"?"$":"")+number.format(n);
  const prior=previous ? " The figure for "+describe(measure,previous.period)+" was "+figure(previous.value)+"." : "";
  if (measure==="approvals") return {
    title:figure(value)+(value===1?" dwelling":" dwellings")+" approved in "+name+" in "+label,
    summary:"The ABS counts dwelling units at the approval stage."+prior+" Construction may start later or fall through.",
  };
  if (measure==="completions") return {
    title:figure(value)+" dwellings completed in "+name+" in the "+label,
    summary:"This counts completed dwelling units across all sectors. Figures are unadjusted for seasonal changes."+prior,
  };
  if (measure==="firstBuyerLoans") return {
    title:figure(value)+" first home buyer loan commitments in "+name+" in the "+label,
    summary:"New loans for owner-occupiers, excluding refinancing. A commitment can precede a purchase or fall through. Figures are unadjusted for seasonal changes."+prior,
  };
  if (measure==="population") return {
    title:name+" had an estimated "+figure(value)+" residents in "+label,
    summary:"The ABS estimates the number of usual residents at the end of "+label+"."+prior,
  };
  return {
    title:"Mean dwelling price in "+name+" was "+figure(value)+" in the "+label,
    summary:(obs.preliminary?"Preliminary estimate. ":"")+"This average covers the entire stock of residential dwellings."+prior,
  };
}

function observations(key:Statistic,xml:string,flow:string,period:string,publishedOn:string) {
  check(!/<!DOCTYPE|<!ENTITY/i.test(xml) && xml.trimEnd().endsWith("</message:StructureSpecificData>"),"Invalid ABS data");
  const $=load(xml,{xml:true});
  check($("message\\:DataSetID").text()===flow && $("Series").length<=1000,"Unexpected ABS series");
  const councils=new Map(snapshot().db.prepare("SELECT code,info FROM council WHERE json_extract(info,'$.kind')='council'")
    .all().map(row=>[String(row.code),JSON.parse(String(row.info))]));
  const {measure,dimensions,units}=statistics[key];
  const rules=Object.entries({...dimensions,...units}).filter(([,value])=>value!=="");
  const items:Input[]=[];
  let skipped=0;
  for (const el of $("Series").toArray()) {
    const series=$(el);
    check(rules.every(([field,value])=>series.attr(field)===value),"Unexpected ABS unit or measure");
    const code=series.attr("REGION")??"",geo=series.attr("REGION_TYPE")??"";
    let place,name;
    if (/^LGA\d{4}$/.test(geo)) {
      const council=councils.get(code);
      if (!council || states[Number(code[0])-1]!==council.stateCode) { skipped++;continue; }
      place="LGA:"+code;
      name=council.displayName+" council area";
    } else {
      // The quarterly series supersedes the annual state and national estimates.
      if (key==="regional") continue;
      if (code==="AUS") {place="AU";name="Australia";}
      else if (/^[1-8]$/.test(code)) {place=states[Number(code)-1];name=stateNames[place];}
      else {skipped++;continue;}
    }
    const points=series.children("Obs").toArray().flatMap(node=>{
      const obs=$(node),value=obs.attr("OBS_VALUE"),time=obs.attr("TIME_PERIOD");
      const status=obs.attr("OBS_STATUS")??"";
      if (!value || !["","p","r"].includes(status)) return [];
      check(time && /^\d+(\.\d+)?$/.test(value) && (key!=="regional" || obs.attr("REPYEAREND")==="30-6"),
        "Unexpected ABS observation");
      const n=Number(value)*(measure==="meanPrice"?1000:1);
      check(Math.abs(n-Math.round(n))<0.00001,"Non-integral ABS observation");
      return [{period:time,value:Math.round(n),preliminary:status==="p"}];
    }).sort((a,b)=>b.period.localeCompare(a.period));
    if (!points.length || points[0].period!==period) {skipped++;continue;}
    const [point,previous]=points;
    const observation:Observation={measure,...point,previous,geography:geo||undefined};
    const selection=Object.keys(dimensions).map(field=>series.attr(field)).join(".");
    const catalogue=key==="approvals"?"INDUSTRY_TOPICS":key==="regional"?"PEOPLE_TOPICS":"ABS_ABS_TOPICS";
    const params=new URLSearchParams({"df[ag]":"ABS","df[id]":flow,"df[ds]":catalogue,"df[vs]":key==="buyers"?"1.1":"1.0.0",dq:selection,
      pd:(previous?.period??period)+","+period,"ly[cl]":"TIME_PERIOD","ly[rw]":"REGION"});
    const url="https://dataexplorer.abs.gov.au/vis?"+params;
    items.push({id:place+"/"+period,places:[place],url,publishedOn,observation,reference:flow+" · "+code,...headline(name,observation)});
  }
  check(items.length && items.length>skipped,"Latest ABS period unavailable or geography has changed");
  return {items,skipped};
}
