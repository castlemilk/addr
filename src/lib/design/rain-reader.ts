import { readFile } from "node:fs/promises";
import path from "node:path";
import { haversineDistance } from "../geo-engine";
import { EvidenceError } from "../explorer/evidence-error";
import { siteModelKey, sitePin, type Assessment } from "../sites/types";
import { weatherPeriods } from "../scenarios/wind-reader";
import { gaugeTime as stamp } from "./gauge-time";
import { verifiedLayer } from "./local-layer";
import { observation, recordParts, type Gauge, type RainDay, type Rainfall, type RainQuery } from "./rainfall";

type Sample = [seconds:number, height:number, count:number];
type Day = Omit<RainDay,"date"|"highAt"|"highM"|"levelSamples"> & {
  amounts:number[]; levels:(Sample|null)[];
};
type Station = Omit<Gauge,"distanceM"|"day"|"cumulativeMm"> & {days:Record<string,Day>};
type Archive = {schema:number; stations:Station[]; periods:[string,string][]};
type Sources = {sha256:string; files:Record<string,{url:string; sha256:string; generated?:string}>};
type Flow = NonNullable<Rainfall["flow"]>;
type FlowHour = NonNullable<Rainfall["hours"][number]["flow"]>;
type FlowDay = Pick<Flow,"status"|"meanM3s"|"quality"|"checkedHours"> & {hours:Omit<FlowHour,"start">[]};
type FlowStation = Pick<Station,"id"|"lat"|"lon"|"sourceName"> & {days:Record<string,FlowDay>};
type FlowArchive = {schema:number; stations:FlowStation[]};

const directory="data/observations/mooroolbark";
const content=verifiedLayer<Archive>(raw=>JSON.parse(raw.toString("utf8")));
const discharge=verifiedLayer<FlowArchive>(raw=>JSON.parse(raw.toString("utf8")));
const credit="© Melbourne Water Corporation (Melbourne Water) via Bureau of Meteorology Water Data Online";
const licence="https://creativecommons.org/licenses/by/4.0/";
const source="https://www.bom.gov.au/waterdata/wiski-web-public/copyright.htm";

function seriesSources(files:Sources["files"],gauge:string,date:string,seriesNames:string[]) {
  return seriesNames.map(series=>{
    const file=files[series==="station" ? gauge : gauge+"-"+date.slice(0,4)+"-"+series];
    if (!file?.url.startsWith("https://www.bom.gov.au/waterdata/services?") || !/^[a-f0-9]{64}$/.test(file.sha256)) {
      throw new EvidenceError(422,"Gauge sources could not be verified.");
    }
    return {series,...file,generated:file.generated??""};
  });
}

async function load(folder:string) {
  try {
    const manifest:Sources=JSON.parse(await readFile(path.join(folder,"rainfall.sources.json"),"utf8"));
    const archive=await content(path.join(folder,"rainfall.json"),manifest.sha256);
    if (archive?.schema===1 && archive.stations.length) {
      return {...archive,version:manifest.sha256.slice(0,24),files:manifest.files};
    }
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code!=="ENOENT") console.error("Cannot read local gauge archive",error);
  }
  throw new EvidenceError(422,"The local gauge archive is unavailable. Enter a manual amount in Rain.");
}

function highest(levels:Day["levels"]) {
  let peak:Sample|undefined;
  for (const value of levels) {
    if (value && (!peak || value[1]>peak[1])) peak=value;
  }
  return peak;
}

type Peaks=NonNullable<Rainfall["peaks"]>;
const top=(items:Peaks["days"])=>items.sort((a,b)=>b.value-a.value || a.at.localeCompare(b.at)).slice(0,5);
const peakCache=new WeakMap<Station,Peaks>();

// Cache against the verified archive object, never the station ID alone.
// Level samples remain useful even when the daily rain is held for review.
function stationPeaks(station:Station):Peaks {
  const cached=peakCache.get(station);
  if (cached) return cached;
  const years=new Map<number,Peaks["coverage"][number]>();
  const days:Peaks["days"]=[], hours:Peaks["hours"]=[], levels:Peaks["levels"]=[];
  for (const [date,day] of Object.entries(station.days)) {
    const year=Number(date.slice(0,4));
    const coverage=years.get(year)??{year,days:0,checked:0,sampled:0};
    years.set(year,coverage);
    coverage.days++;
    const {status,amounts,totalMm}=day;
    const high=highest(day.levels);
    if (high) {
      coverage.sampled++;
      levels.push({date,status,hour:Math.ceil(high[0]/3600),at:stamp(date,high[0]),value:high[1],unit:"m"});
    }
    if (status!=="checked") continue;
    coverage.checked++;
    if (totalMm==null || totalMm<=0) continue;
    days.push({date,status,hour:24,at:stamp(date,86400),value:totalMm,unit:"mm"});
    const value=Math.max(...amounts);
    const hour=amounts.indexOf(value)+1;
    if (value>0) hours.push({date,status,hour,at:stamp(date,hour*3600),value,unit:"mm"});
  }
  const coverage=[...years.values()].sort((a,b)=>a.year-b.year);
  const peaks={coverage,days:top(days),hours:top(hours),levels:top(levels)};
  peakCache.set(station,peaks);
  return peaks;
}

// Only rank full days. A partially observed storm can hide its true peak.
// Look up rain status at request time since flow and rain can refresh separately.
const flowCache=new WeakMap<FlowStation,Pick<Flow,"checkedDays"|"highs">>();
function flowPeaks(station:FlowStation,rain:Station) {
  let result=flowCache.get(station);
  if (!result) {
    const items:Flow["highs"]=[];
    for (const [date,day] of Object.entries(station.days)) {
      if (day.status!=="checked") continue;
      const values=day.hours.map(h=>h.meanM3s!);
      const value=Math.max(...values);
      const hour=values.indexOf(value)+1;
      items.push({date,hour,value,at:stamp(date,hour*3600),unit:"m³/s",status:""});
    }
    result={checkedDays:items.length,highs:top(items)};
    flowCache.set(station,result);
  }
  return {...result,highs:result.highs.map(p=>({...p,status:rain.days[p.date].status}))};
}

async function readFlow(folder:string,rain:Station,date:string,withPeaks:boolean) {
  try {
    const manifest:Sources=JSON.parse(await readFile(path.join(folder,"streamflow.sources.json"),"utf8"));
    const archive=await discharge(path.join(folder,"streamflow.json"),manifest.sha256);
    if (archive?.schema!==1) return;
    const station=archive.stations.find(s=>s.id===rain.id);
    if (!station || station.lat!==rain.lat || station.lon!==rain.lon || station.sourceName!==rain.sourceName) return;
    const day=station.days[date];
    if (day?.hours.length!==24) return;
    const {hours,...summary}=day;
    const flow:Flow={...summary,version:manifest.sha256.slice(0,24),
      sources:seriesSources(manifest.files,station.id,date,["discharge","hourly","daily"]),
      ...(withPeaks ? flowPeaks(station,rain) : {highs:[]})};
    return {flow,hours};
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code!=="ENOENT") console.error("Cannot read local streamflow archive",error);
  }
}

function summary(date:string,day:Day):RainDay {
  const {levels,quality,totalMm,status,sumMm,readingCount,rejected,omitted}=day;
  const fields={quality,totalMm,status,sumMm,readingCount,rejected,omitted};
  const peak=highest(levels);
  const levelSamples=levels.reduce((n,sample)=>n+(sample?.[2]??0),0);
  return {...fields,date,levelSamples,highM:peak?.[1]??null,highAt:peak && stamp(date,peak[0])};
}

function cumulative(day:Day) {
  let total=0;
  return day.amounts.map(amount=>Number((total+=amount).toFixed(6)));
}

function timeSeries(station:Station,date:string,version:string,area:number,checked:number[],flow?:FlowDay["hours"]) {
  const day=station.days[date];
  // An outlier may still have observed intervals worth inspecting.
  const totals=checked.length ? checked : cumulative(day);
  return day.levels.map((peak,i)=>{
    const hour=i+1;
    const rainMm=day.amounts[i]??null;
    const throughMm=totals[i]??null;
    return {hour,end:stamp(date,hour*3600),rainMm,throughMm,
      flow:flow && {...flow[i],start:stamp(date,i*3600)},
      grossL:checked[i]!=null ? area*checked[i] : null,
      highM:peak?.[1]??null,highAt:peak ? stamp(date,peak[0]) : undefined,levelSamples:peak?.[2]??0,
      rainRecord:checked[i]!=null ? [station.id,date,hour,version].join(":") : undefined};
  });
}

export async function readRainfall({uuid,release,site}:Assessment,
  q:Pick<RainQuery,"date"|"gauge"|"version"|"includeMonth"|"includePeaks">,folder=directory):Promise<Rainfall> {
  const date=q.date!;
  if (!Number.isFinite(Date.parse(date)) || new Date(date).toISOString().slice(0,10)!==date) {
    throw new EvidenceError(400,"Enter a valid calendar date.");
  }
  const {version,stations,periods,files}=await load(folder);
  if (q.version!=null && q.version!==version) throw new EvidenceError(422,"The rain archive changed. Choose a reading again.");
  if (!periods.some(([first,last])=>first<=date && date<=last)) {
    throw new EvidenceError(422,"Date outside the local gauge archive. Check periods in the rainfall response.");
  }
  const pin=sitePin(site,uuid);
  if (!pin) throw new EvidenceError(422,"No verified address pin for this site.");
  const gauges=stations.map(({days,...g})=>({...g,day:summary(date,days[date]),
    cumulativeMm:days[date].status==="checked" ? cumulative(days[date]) : [],
    distanceM:haversineDistance(pin.lat,pin.lon,g.lat,g.lon)})).sort((a,b)=>a.distanceM-b.distanceM);
  const gauge=q.gauge??gauges[0].id;
  const selected=stations.find(s=>s.id===gauge);
  if (!selected) throw new EvidenceError(422,"Choose a station from gauges in the rainfall response.");
  const [stream,overlap]=await Promise.all([
    readFlow(folder,selected,date,!!q.includePeaks),
    q.includeMonth ? weatherPeriods(periods,path.join(folder,"wind")) : [],
  ]);
  const hours=timeSeries(selected,date,version,site.lotM2,gauges.find(g=>g.id===gauge)!.cumulativeMm,stream?.hours);
  const month=q.includeMonth ? Object.entries(selected.days).filter(([d])=>d.startsWith(date.slice(0,7)))
    .map(([d,row])=>summary(d,row)) : [];
  const sources=seriesSources(files,gauge,date,["station","total","rain","level"]);
  return {uuid,roofUuid:siteModelKey({site,uuid}),addressPfi:pin.id,lon:pin.lon,lat:pin.lat,lotM2:site.lotM2,snapshot:release.version,version,
    weatherPeriods:overlap,date,gauge,start:stamp(date,0),end:stamp(date,86400),periods:periods.map(([first,last])=>({first,last})),
    gauges,hours,month,flow:stream?.flow,peaks:q.includePeaks ? stationPeaks(selected) : undefined,credit,licence,source,sources,notes:[
      "A gauge day ends at 09:00 AEST (UTC+10). Distances are from the registered address pin. Rain at a gauge can differ from rain at the site.",
      "Checked totals require Water Data Online quality A (10) for the daily and interval readings, with matching sums. Blank amounts are unknown.",
      "Review flags a total at least 50 mm below and less than one tenth of all three other checked totals. The published value is unchanged.",
      "Levels are the highest quality A samples in each hour, relative to that gauge. They cannot establish site water depth, flooding or a drainage connection.",
      stream ? "Mean flow is discharge at the station in m³/s. Only quality A means within 0.001 m³/s of the continuous series are shown. Gaps may hide higher flows. Creek flow has no effect on site runoff."
        : "No matching local flow archive. Rain and creek levels can still be inspected.",
    ]};
}

export async function resolveRainRecord(assessment:Assessment,ref:string,folder=directory) {
  const query=recordParts(ref);
  if (!query) throw new EvidenceError(400,"Choose a rainRecord from the local station history.");
  const selected=observation(await readRainfall(assessment,query,folder),query.hours,ref);
  if (!selected) throw new EvidenceError(422,"This rainfall observation is not available for a site test. Choose a checked date.");
  return selected;
}
