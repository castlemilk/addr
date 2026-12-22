import { gaugeTime } from "../design/gauge-time";
import type { Rainfall } from "../design/rainfall";
import { csv } from "../explorer/display";
import { propertyOperation, propertyPath } from "../property-links";
import { frequency, speedBands, type WindQuery, type WindReport } from "./station-wind";
import type { ScenarioSeries, Settings } from "./types";

export type WindSettings=Extract<Settings,{scenario:"wind"}>;
export type WindSelection=Omit<WindQuery,"key">;
const sampleControls=["windHour","windSeason","windYear","windMinC"] as const;
const eventControls=["windDay","windThrough","windGauge","windRainVersion","windVersion","windCreek","windPin"] as const;
export const windControls=["windStation",...sampleControls,...eventControls] as const;
export type WindEvent={date:string;through:number;gauge?:string;rainVersion?:string;flow?:boolean;registry?:boolean};

type Rule={type:string;minimum?:number;maximum?:number;enum?:(string|number)[]};
const rules:Record<string,Rule>=Object.fromEntries(propertyOperation("stationWind").parameters.map(p=>[p.name,p.schema]));
export const seasons=rules.season.enum!.filter(value=>typeof value==="string");
export const years=Array.from({length:rules.year.maximum!-rules.year.minimum!+1},(_,i)=>rules.year.minimum!+i);

export function windSelection(params:Pick<URLSearchParams,"getAll">) {
  let invalid=false;
  const value=(key:typeof windControls[number],fallback:string)=>{
    const values=params.getAll(key);
    if (!values.length) return fallback;
    if (values.length>1 || !values[0]) invalid=true;
    return values[0];
  };
  const station=value("windStation","");
  if (station && !/^\d{11}$/.test(station)) invalid=true;
  let event:WindEvent|undefined;
  if (eventControls.some(key=>params.getAll(key).length)) {
    const date=value("windDay","");
    const step=value("windThrough","24");
    const gauge=value("windGauge",""),rainVersion=value("windRainVersion",""),version=value("windVersion","");
    const creek=value("windCreek",""),pin=value("windPin","");
    if ((creek && creek!=="flow") || (pin && pin!=="registry")) invalid=true;
    if (!/^\d{4}-\d{2}-\d{2}$/.test(date) || !/^(?:[1-9]|1\d|2[0-4])$/.test(step) ||
        (gauge && !/^\d{6}[A-Z]?$/.test(gauge)) || (rainVersion && !/^[0-9a-f]{24}$/.test(rainVersion)) ||
        (version && !/^[0-9a-f]{24}$/.test(version)) || sampleControls.some(key=>params.getAll(key).length)) invalid=true;
    event={date,through:Number(step),gauge,rainVersion,flow:creek==="flow",registry:pin==="registry"};
    const query:WindSelection={rainDate:date,...(version && {version})};
    return {query,station,invalid,event};
  }
  const query:WindSelection={season:value("windSeason","all")};
  if (!seasons.includes(query.season!)) invalid=true;
  for (const [key,raw] of [
    ["hour",value("windHour","15")],["year",value("windYear","all")],["minAirC",value("windMinC","all")],
  ] as const) {
    if (raw==="all") continue;
    const n=Number(raw);
    if (!/^-?\d+(?:\.\d+)?$/.test(raw) || (key!=="minAirC" && !Number.isInteger(n)) ||
        n<rules[key].minimum! || n>rules[key].maximum!) invalid=true;
    else query[key]=n;
  }
  return {query,station,invalid,event};
}

export function stationUrl(uuid:string,selection:WindSelection) {
  const params=new URLSearchParams();
  for (const [k,v] of Object.entries(selection)) if (v!=null) params.set(k,String(v));
  return propertyPath("stationWind",uuid)+"?"+params;
}

export function windEventUrl(link:string,report:WindReport,event:WindEvent,station:string,bearing:number) {
  return link+"&"+new URLSearchParams({
    windDay:event.date,windThrough:String(event.through),windStation:station,windVersion:report.version,bearing:String(bearing),
    ...(event.flow && {windCreek:"flow"}),...(event.registry && {windPin:"registry"}),
    ...(event.gauge && {windGauge:event.gauge}),...(event.rainVersion && {windRainVersion:event.rainVersion}),
  });
}

export function gaugeEventUrl(link:string,event:WindEvent) {
  return link+"&"+new URLSearchParams({tool:"storms",rainDate:event.date,through:String(event.through),
    ...(event.flow && {creek:"flow"}),...(event.gauge && {gauge:event.gauge}),
    ...(event.rainVersion && {rainVersion:event.rainVersion})})+"#hour-weather";
}

export function matchesGaugeDay(report:WindReport,date:string) {
  return report.rainDate===date && report.scheduled===24 && report.stations.length>0 && report.timeline?.length===25 &&
    report.timeline.every((t,i)=>t.step===i && t.gaugeTime===gaugeTime(date,i*3600) &&
      Date.parse(t.localTime)===Date.parse(t.gaugeTime) &&
      t.readings.length===report.stations.length && report.stations.every(s=>t.readings.some(r=>r.stationId===s.id)));
}

export function forGauge(report:WindReport|undefined,rain:Rainfall) {
  if (report && report.uuid===rain.uuid && report.addressPfi===rain.addressPfi && report.snapshot===rain.snapshot &&
      matchesGaugeDay(report,rain.date) && report.timeline[0].gaugeTime===rain.start && report.timeline[24].gaugeTime===rain.end &&
      rain.hours.length===24 && rain.hours.every((h,i)=>h.hour===i+1 && h.end===report.timeline[i+1].gaugeTime)) return report;
}

export function windDayCsv(report:WindReport) {
  const header=["address_uuid","address_pfi","site_snapshot","wind_version","gauge_date","step","gauge_time","melbourne_time",
    "station","isd_id","bureau_id","station_lat","station_lon","station_elevation_m","distance_m","wind_status",
    "wind_from_degrees","speed_kmh","air_c","observation_credit","source_csv","sha256","station_metadata_url","inferred_location","location_note"];
  const rows=report.timeline.flatMap(time=>report.stations.map(s=>{
    const reading=time.readings.find(r=>r.stationId===s.id)!;
    const source=s.sources.find(f=>f.year===new Date(time.gaugeTime).getUTCFullYear());
    return [report.uuid,report.addressPfi,report.snapshot,report.version,report.rainDate,time.step,time.gaugeTime,time.localTime,
      s.name,s.id,s.location.bureauId,s.lat,s.lon,s.elevationM,s.distanceM,reading.status,reading.fromDegrees,reading.speedKmh,
      reading.airC,report.credit,source?.url,source?.sha256,s.location.url,s.location.inferred ? "yes" : "no",s.location.note];
  }));
  return csv([header,...rows]);
}

export function windCsv(report:WindReport,settings:WindSettings,series?:ScenarioSeries) {
  const {uuid,addressPfi,first,last,version,snapshot,year,hour,minAirC,season,timeZone,scheduled}=report;
  const source=stationUrl(uuid,{version,season,year:year??undefined,hour:hour??undefined,minAirC:minAirC??undefined});
  const header=["address_uuid","address_pfi","site_snapshot","archive_version","archive_start","archive_end",
    "time_zone","year","season","clock_hour","minimum_station_air_c","station","isd_id","bureau_id","station_lat",
    "station_lon","station_elevation_m","distance_m","scheduled_hours","missing_reports","rejected_wind","excluded_missing_air",
    "below_minimum","included_wind","calm","air_count","mean_station_air_c","min_station_air_c","max_station_air_c",
    "wind_from_degrees","sector_count","percent_including_calm","speed_under_10_kmh","speed_10_to_under_20_kmh",
    "speed_20_to_under_30_kmh","speed_30_plus_kmh","modelled_open_paths_percent","trees","historical_heights",
    "planting","observation_credit","station_metadata_url","source_json"];
  const rows=report.stations.flatMap(s=>s.sectors.map(entry=>[
    uuid,addressPfi,snapshot,version,first,last,timeZone,year??"all",season,hour??"all",minAirC,s.name,s.id,
    s.location.bureauId,s.lat,s.lon,s.elevationM,s.distanceM,scheduled,s.missing,s.rejected,s.missingAir,s.belowMinimum,
    s.count,s.calm,s.air?.count??0,s.air?.meanC,s.air?.lowC,s.air?.highC,entry.bearing,entry.count,frequency(entry.count,s.count),
    ...speedBands.map(b=>entry[b]),series?.points.find(p=>p.at===entry.bearing)?.percent,String(settings.trees),
    String(!!settings.historicalHeights),settings.planting,report.credit,s.location.url,source,
  ]));
  return csv([header,...rows]);
}
