import { readFile } from "node:fs/promises";
import path from "node:path";
import { gaugeTime } from "../design/gauge-time";
import { verifiedLayer } from "../design/local-layer";
import { EvidenceError } from "../explorer/evidence-error";
import { haversineDistance } from "../geo-engine";
import { sitePin, type Assessment } from "../sites/types";
import { sectorIndex, speedBands, type Station, type WindMoment, type WindQuery, type WindReport } from "./station-wind";

// One slot per UTC hour. Null means no report. Zero speed is explicitly calm.
// A report can contain a temperature even if the wind pair failed quality checks.
type Hour = [from:number|null, speedTenths:number|null, airTenths:number|null]|null;
type StationSite=Pick<Station,"name"|"lat"|"lon"|"elevationM"|"location">;
type Recordings=StationSite & Pick<Station,"id"|"sourceName"|"sources"> & {
  hours:Hour[]; history:(StationSite & Period)[];
};
type Period=WindReport["rainPeriods"][number];
type Archive = Pick<WindReport,"first"|"last"|"timeZone"> & {
  schema:number; periods:(Period & {offset:number})[]; calendar:number[]; stations:Recordings[];
};
type Filters = Pick<WindQuery,"season"|"year"|"hour"|"minAirC">;
const directory="data/observations/mooroolbark/wind";
const archive=verifiedLayer(raw=>{
  const data:Archive=JSON.parse(raw.toString("utf8"));
  // A gap between file periods must never be treated as consecutive clock hours.
  let length=0,prior="";
  for (const {first,last,offset} of data.periods) {
    if (first<=prior || last<first || offset!==length) throw Error("Invalid observation periods");
    length+=1+24*(1+(Date.parse(last)-Date.parse(first))/86_400_000);
    prior=last;
  }
  const ids=new Set(data.stations.map(s=>s.id));
  // A station is joined by ID, including at each endpoint. Duplicate IDs can pair
  // a station with itself or apply another location’s reading to the map.
  if (data.schema!==2 || data.timeZone!=="Australia/Melbourne" || !length || data.calendar.length!==length ||
      ids.size<2 || ids.size!==data.stations.length || data.stations.some(s=>
        !/^\d{11}$/.test(s.id) || !s.location?.bureauId || !Array.isArray(s.history) ||
        !s.sources?.length || s.hours.length!==length || !Number.isFinite(s.lat) || !Number.isFinite(s.lon))) {
    throw Error("Unexpected station data");
  }
  return data;
});

async function load(folder:string,requested?:string) {
  try {
    const sha=(await readFile(path.join(folder,"wind.sha256"),"utf8")).trim();
    const version=sha.slice(0,24);
    const data=/^[a-f0-9]{64}$/.test(sha) && await archive(path.join(folder,"wind.json"),sha);
    if (data && (!requested || requested===version)) return {data,version};
  } catch {
    // The optional station archive cannot prevent an independent sightline test.
  }
  throw new EvidenceError(422,requested ? "The station archive changed or is unavailable. Reload the observations."
    : "The local weather station archive is unavailable.");
}

export function commonPeriods(gauges:[string,string][],periods:Period[]):Period[] {
  return gauges.flatMap(([start,end])=>periods.flatMap(p=>{
    const first=p.first>start ? p.first : start;
    const last=p.last<end ? p.last : end;
    return first<=last ? [{first,last}] : [];
  }));
}

export async function weatherPeriods(gauges:[string,string][],folder:string) {
  try {
    return commonPeriods(gauges,(await load(folder)).data.periods);
  } catch (error) {
    if (error instanceof EvidenceError) return [];
    throw error;
  }
}

const seasons=["summer","autumn","winter","spring"];

export function selectedHours(calendar:number[],{season="all",year,hour}:Filters,sample:Period) {
  const indices:number[]=[];
  const start=Number(sample.first.replaceAll("-",""))*100;
  const end=Number(sample.last.replaceAll("-",""))*100+23;
  // YYYYMMDDHH in local civil time. Identical labels during autumn have separate UTC indices.
  calendar.forEach((stamp,index)=>{
    if (stamp<start || stamp>end) return;
    if (year!=null && Math.trunc(stamp/1e6)!==year) return;
    if (hour!=null && stamp%100!==hour) return;
    const month=Math.trunc(stamp/1e4)%100;
    if (season==="all" || season===seasons[Math.trunc(month%12/3)]) indices.push(index);
  });
  return indices;
}

export function rose(hours:Hour[],indices:number[],minimum?:number) {
  const sectors=Array.from({length:8},(_,i)=>({bearing:i*45,count:0,under10:0,from10:0,from20:0,from30:0}));
  let missing=0,rejected=0,missingAir=0,belowMinimum=0,count=0,calm=0;
  let readings=0,sum=0,low=Infinity,high=-Infinity;
  // Same indices at every station. Keep an excluded hour separate from a calm hour (-1).
  const directions=indices.map(i=>{
    const slot=hours[i];
    if (!slot) { missing++;return null; }
    const [from,speed,temp]=slot;
    if (speed==null || (speed>0 && from==null)) { rejected++;return null; }
    if (minimum!=null) {
      if (temp==null) { missingAir++;return null; }
      if (temp/10<minimum) { belowMinimum++;return null; }
    }
    if (temp!=null) {
      readings++;
      sum+=temp;
      low=Math.min(low,temp);
      high=Math.max(high,temp);
    }
    count++;
    if (from==null) { calm++;return -1; }
    const index=sectorIndex(from);
    const sector=sectors[index];
    sector.count++;
    // A tenth of a metre per second is 0.36 km/h. Bin the unrounded speed.
    sector[speedBands[Math.min(3,Math.trunc(speed*36/1000))]]++;
    return index;
  });
  const air=readings ? {count:readings,lowC:low/10,highC:high/10,meanC:sum/(10*readings)} : undefined;
  return {directions,summary:{missing,rejected,missingAir,belowMinimum,count,calm,sectors,air}};
}

export function agreement(a:(number|null)[],b:(number|null)[]) {
  let both=0,bothCalm=0,bothDirectional=0,sameSector=0,oppositeSector=0;
  for (let i=0;i<a.length;i++) {
    const x=a[i],y=b[i];
    if (x==null || y==null) continue;
    both++;
    if (x===-1 && y===-1) bothCalm++;
    if (x===-1 || y===-1) continue;
    bothDirectional++;
    if (x===y) sameSector++;
    if (Math.abs(x-y)===4) oppositeSector++;
  }
  return {both,bothCalm,bothDirectional,sameSector,oppositeSector};
}

// Derive the local clock from the same calendar as the rose. Duplicate clock
// labels in autumn are distinguishable by their explicit UTC offsets.
function localStamp(label:number,instant:number) {
  const digits=String(label);
  const time=digits.slice(0,4)+"-"+digits.slice(4,6)+"-"+digits.slice(6,8)+"T"+digits.slice(8)+":00:00";
  const offset=(Date.parse(time+"Z")-instant)/3_600_000;
  if (offset!==10 && offset!==11) throw new EvidenceError(422,"The station calendar is inconsistent.");
  return time+"+"+offset+":00";
}

export function windDay(date:string,{periods,calendar,stations}:Pick<Archive,"periods"|"calendar"|"stations">) {
  const midnight=Date.parse(date+"T00:00:00Z");
  if (!Number.isFinite(midnight) || new Date(midnight).toISOString().slice(0,10)!==date) {
    throw new EvidenceError(422,"Use a real gauge day in YYYY-MM-DD format.");
  }
  const period=periods.find(p=>p.first<=date && date<=p.last);
  if (!period) throw new EvidenceError(422,"This gauge day falls outside the local weather station archive. Check rainPeriods.");
  const start=Date.parse(gaugeTime(date,0));
  const first=period.offset+(midnight-Date.parse(period.first))/3_600_000;
  const timeline:WindMoment[]=Array.from({length:25},(_,step)=>{
    const index=first+step;
    const readings=stations.map(({id:stationId,hours})=>{
      const slot=hours[index];
      if (!slot) return {stationId,status:"missing"};
      const [from,speed,air]=slot;
      const status=speed==null ? "rejected" : speed===0 ? "calm" : "directional";
      return {stationId,status,fromDegrees:from??undefined,
        speedKmh:speed!=null ? speed*36/100 : undefined,airC:air!=null ? air/10 : undefined};
    });
    return {step,gaugeTime:gaugeTime(date,step*3600),localTime:localStamp(calendar[index],start+step*3_600_000),readings};
  });
  // Follow the rain convention (start, end]. Opening observations provide context only.
  return {timeline,indices:timeline.slice(1).map(t=>first+t.step)};
}

export async function readStationWind({uuid,site,release}:Assessment,q:WindQuery,folder=directory):Promise<WindReport> {
  const pin=sitePin(site,uuid);
  if (!pin) throw new EvidenceError(422,"No verified address pin for this site.");
  const {data,version}=await load(folder,q.version);
  const {first,last,timeZone}=data;
  const {season="all",year,hour,minAirC,rainDate}=q;
  const rainPeriods=data.periods.map(({first,last})=>({first,last}));
  const {timeline,indices}=rainDate ? windDay(rainDate,data) : {timeline:[],indices:selectedHours(data.calendar,q,data)};
  // Source years use UTC even for local 1 January. Preserve the full source list
  // for the wind rose, but a replay only needs its one or two annual files.
  const firstYear=rainDate ? new Date(timeline[0].gaugeTime).getUTCFullYear() : Number(first.slice(0,4))-1;
  const lastYear=rainDate ? new Date(timeline[24].gaugeTime).getUTCFullYear() : Number(last.slice(0,4));
  const summaries=data.stations.map(({hours,sources:files,history,id,sourceName,...current})=>{
    const {name,lat,lon,elevationM,location}=history.find(h=>rainDate && h.first<=rainDate && rainDate<=h.last)??current;
    const station={id,sourceName,name,lat,lon,elevationM,location};
    const sources=files.filter(s=>s.year>=firstYear && s.year<=lastYear);
    const distanceM=haversineDistance(pin.lat,pin.lon,station.lat,station.lon);
    const {directions,summary}=rose(hours,indices,minAirC);
    return {station:{...station,sources,distanceM,...summary},directions};
  }).sort((a,b)=>a.station.distanceM-b.station.distanceM);
  const pairs=summaries.flatMap((a,i)=>summaries.slice(i+1).map(b=>({
    stationA:a.station.id,stationB:b.station.id,...agreement(a.directions,b.directions),
  })));
  return {uuid,addressPfi:pin.id,lon:pin.lon,lat:pin.lat,snapshot:release.version,version,
    first,last,timeZone,season,year,hour,minAirC,rainDate,rainPeriods,timeline,scheduled:indices.length,stations:summaries.map(s=>s.station),pairs,
    credit:"NOAA National Centers for Environmental Information · Integrated Surface Database (Global Hourly)",
    source:"https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database",
    formatUrl:"https://www.ncei.noaa.gov/nerms/api/document/5b2ced2e766e4f7091d66ab228a58813/download",
    notes:[
      "Historical sample at the station. Terrain, elevation and local shelter differ. These readings cannot establish conditions at the property.",
      "Approximate distance from the registered pin uses Bureau of Meteorology site metadata. See location for the separate NOAA CSV coordinates and elevation.",
      "Sectors are centred on the direction wind comes from. Divide by count including calm. Wind speeds use km/h and air temperatures use °C.",
      "Use normal winds with direction and speed quality 1 or explicit calm with speed quality 1. Air summaries use only quality 1 at qualifying hours.",
      "A temperature filter applies at each station separately. Agreement compares the same UTC hours when both recorded a direction.",
      ...(rainDate?.startsWith("2011-") ? ["The February 2011 observations are generally three hours apart. All other hours are left empty."] : []),
      ...(rainDate ? ["The 24 hourly endpoints follow the gauge day ending at 09:00 AEST. Step 0 is the opening observation. Values are station reports at those instants, never hourly extremes or property measurements."] : []),
    ]};
}
