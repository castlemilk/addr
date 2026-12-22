import { csv, format } from "../explorer/display";
import { propertyPath } from "../property-links";
import type { DesignDetail, EventInput } from "./types";
import { selectedGauge, type RainDay, type Rainfall, type RainInput } from "./rainfall";

// Brushy Creek's reporting day ends at 09:00 AEST on 26 October.
// Its eighth hour is 16:00–17:00 on the preceding afternoon.
export const intenseHour={gauge:"229249A",rainDate:"2022-10-26",through:"8"} as const;

export const mm=(value?:number|null)=>format(value,"mm",2);
export const litres=(value?:number|null)=>format(value,"L",0);
export const distance=(m:number)=>m<1000 ? format(m,"m",0) : format(m/1000,"km",2);
export const height=(m?:number|null)=>format(m,"m",3);
export const rate=(v?:number|null)=>format(v,"m³/s",3);

export function flowReason(flow:NonNullable<Rainfall["hours"][number]["flow"]>) {
  if (flow.status==="checked") return "";
  if (flow.status==="missing") return "No hourly mean was published.";
  if (flow.status==="incomplete") return "The source samples could not verify this hour.";
  if (flow.status==="mismatch") return "The hourly mean differs from the source samples.";
  if (flow.quality===110) return "The provider marked this hour as an estimate (code 110).";
  return "The hourly mean has quality code "+(flow.quality??"unknown")+". Only code 10 is shown.";
}

// The source supplies +10:00 all year. Do not let the viewer's locale or
// Melbourne daylight saving move an observation to a different hour or day.
export function dayName(iso:string,year=false) {
  return new Date(iso.slice(0,10)).toLocaleDateString("en-AU",{
    day:"numeric",month:"short",year:year?"numeric":undefined,timeZone:"UTC",
  });
}

export function clock(stamp:string,year=false) {
  return dayName(stamp,year)+" · "+stamp.slice(11,16);
}

export function gaugeURL(key:string,fields:{date?:string;gauge?:string;version?:string},browse=false) {
  const params=new URLSearchParams();
  for (const key of ["date","gauge","version"] as const) {
    if (fields[key]!=null) params.set(key,fields[key]);
  }
  if (browse) {
    params.set("includeMonth","true");
    params.set("includePeaks","true");
  }
  return propertyPath("rainfall",key)+"?"+params;
}

export function status(day:RainDay) {
  switch (day.status) {
    case "checked": return "Checked";
    case "quality": return "Quality "+(day.quality??"unknown");
    case "review": return "Outlier";
    case "mismatch": return "Totals differ";
    case "incomplete": return "Incomplete";
    default: return "Missing";
  }
}

export function reason(day:RainDay) {
  switch (day.status) {
    case "checked": return "";
    case "quality": return "The daily reading has quality code "+(day.quality??"unknown")+". The model requires code 10 (A).";
    case "mismatch": return "The interval readings add to "+mm(day.sumMm)+". The published total is "+mm(day.totalMm)+".";
    case "incomplete": return "The interval readings are missing or include values that failed the quality check.";
    case "review": return "This gauge reported "+mm(day.totalMm)+", less than a tenth of every other checked total that day. Compare the other stations before using a different gauge.";
    default: return "There is no published total for this day. Missing rain cannot be treated as zero.";
  }
}

export function rainFields(rain?:RainInput|null) {
  if (!rain) return;
  return {rainRecord:rain.rainRecord,rainStation:rain.gauge,rainStationName:rain.name,rainDistanceM:rain.distanceM,
    rainStart:rain.start,rainEnd:rain.end,rainCredit:rain.credit,rainLicence:rain.licence,rainSource:rain.source};
}

export function gaugeCsv(data:Rainfall,site:DesignDetail,event:EventInput,steps?:RainInput["steps"]) {
  const station=selectedGauge(data);
  const day=station.day!;
  const headers=["gauge","name","distance_m","date_ending_09_AEST","status","published_mm","quality_code","sum_mm",
    "hour","end_inclusive","rain_mm","cumulative_mm","gauge_high_m","gauge_high_at","level_samples",
    "address_pfi","roof_uuid","snapshot","lot_m2","ground_retention_mm","tank_free_l","cumulative_rain_l","existing_runoff_l",
    "proposed_runoff_l","tank_captured_l","new_roof_overflow_l","rain_record","version","credit","licence","source","site_credit",
    "flow_start_inclusive","flow_mean_m3s","flow_quality","flow_status","flow_day_mean_m3s","flow_day_quality",
    "flow_day_status","flow_checked_hours","flow_version"];
  return csv([headers,...data.hours.map((h,i)=>{
    const step=steps?.[i];
    return [station.id,station.name,station.distanceM,data.date,day.status,day.totalMm,day.quality,day.sumMm,
      h.hour,h.end,h.rainMm,h.throughMm,h.highM,h.highAt,h.levelSamples,data.addressPfi,data.roofUuid,data.snapshot,data.lotM2,
      step && event.lossMm,step && event.storageL,h.grossL,step?.existingRunoffL,step?.proposedRunoffL,
      step?.capturedL,step?.overflowL,h.rainRecord,data.version,data.credit,data.licence,data.source,site.assessment.release.credit,
      h.flow?.start,h.flow?.meanM3s,h.flow?.quality,h.flow?.status,data.flow?.meanM3s,data.flow?.quality,
      data.flow?.status,data.flow?.checkedHours,data.flow?.version];
  })]);
}

export function stationHighsCsv(data:Rainfall) {
  const {gauge,version,credit,licence,source,peaks}=data;
  const {name}=selectedGauge(data);
  const groups={days:peaks?.days,hours:peaks?.hours,levels:peaks?.levels,flows:data.flow?.highs};
  return csv([
    ["gauge","name","metric","rank","date_ending_09_AEST","hour","end_or_sample_at","value","unit","rain_status",
      "version","credit","licence","source","flow_version"],
    ...Object.entries(groups).flatMap(([metric,rows])=>(rows??[]).map((p,i)=>[
      gauge,name,metric,i+1,p.date,p.hour,p.at,p.value,p.unit,p.status,version,credit,licence,source,
      metric==="flows" ? data.flow?.version : undefined,
    ])),
  ]);
}

export function gaugeRange(rows:RainInput["comparisons"]) {
  const amounts=rows.map(r=>r.balance!.throughMm);
  const lo=Math.min(...amounts), hi=Math.max(...amounts);
  return lo===hi ? mm(hi) : format(lo,"",2)+"–"+mm(hi);
}

export function gaugePoints(data:Rainfall,site:DesignDetail,event:EventInput,comparisons:RainInput["comparisons"],
  designQuery?:object,through=24) {
  const point=(p:{lon:number;lat:number},properties:object)=>({
    type:"Feature",geometry:{type:"Point",coordinates:[p.lon,p.lat]},properties,
  });
  const {snapshot,version,credit,licence,source,start,end,addressPfi}=data;
  const byStation=new Map(comparisons.map(c=>[c.gauge,c.balance]));
  return {type:"FeatureCollection",notes:data.notes,selectedGauge:data.gauge,selectedSources:data.sources,
    selectedFlowSources:data.flow?.sources,
    siteAssumptions:comparisons.length ? {lotM2:site.lotM2,lossMm:event.lossMm,storageL:event.storageL,
      selectedDesign:designQuery,credit:site.assessment.release.credit} : undefined,
    features:[point(data,{kind:"registeredAddress",addressPfi,roofUuid:data.roofUuid,snapshot,credit:site.assessment.release.credit}),
      ...data.gauges.map(g=>point(g,{kind:"gauge",id:g.id,name:g.name,sourceName:g.sourceName,
        ...g.day,distanceM:g.distanceM,addressPfi,snapshot,version,start,end,credit,licence,source,
        ...(g.id===data.gauge && data.flow && flowFields(data.flow,data.hours[through-1])),
        ...comparisonFields(byStation.get(g.id))}))]};
}

function flowFields(day:NonNullable<Rainfall["flow"]>,hour:Rainfall["hours"][number]) {
  const flow=hour?.flow;
  if (!flow) return;
  return {flowVersion:day.version,flowStart:flow.start,flowEnd:hour.end,flowMeanM3s:flow.meanM3s,
    flowQuality:flow.quality,flowStatus:flow.status,flowDayMeanM3s:day.meanM3s,flowDayQuality:day.quality,
    flowDayStatus:day.status,flowCheckedHours:day.checkedHours};
}

function comparisonFields(step?:RainInput["steps"][number]|null) {
  if (!step) return;
  const {end,...amounts}=step;
  return {...amounts,throughEnd:end};
}
