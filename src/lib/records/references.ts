import type { Geometry } from "../annotations/model";
import { siteFrame } from "../design/geometry";
import { readRainfall } from "../design/rain-reader";
import { readUtilities } from "../design/utilities";
import { EvidenceError } from "../explorer/evidence-error";
import type { PropertyContext } from "../explorer/property";
import { propertyOperation, type PropertyOperation } from "../property-links";
import { study } from "../scenarios/study";
import { readStationWind } from "../scenarios/wind-reader";
import type { Assessment } from "../sites/types";
import { fingerprint } from "./identity";
import type { Field } from "./fields";

export function optionalCoverage(error: unknown) {
  if (error instanceof EvidenceError && (error.status === 422 || error.status === 404)) return undefined;
  throw error;
}

// The protobuf annotations define the public examples. A field describes that specific
// observation period or scenario. It must never be confused with an actual site reading.
function defaults(id:PropertyOperation) {
  return Object.fromEntries(propertyOperation(id).parameters.map(p => [p.name,"default" in p.schema ? p.schema.default : undefined]));
}

export async function referencesFor(context: PropertyContext, assessment?: Assessment) {
  const fields:Field[] = [];
  const credits = new Set<string>();
  const notes:string[] = [];
  const model = context.surfaceKey;
  if (model) {
    const {hour,season,trees} = defaults("heat");
    const {bearing} = defaults("wind");
    const {rise} = defaults("flood");
    const sun = study(context,{scenario:"heat",hour:Number(hour),season:season==="winter" ? "winter" : "summer",trees:!!trees}).result;
    const wind = study(context,{scenario:"wind",bearing:Number(bearing),trees:!!defaults("wind").trees}).result;
    const flood = study(context,{scenario:"flood",rise:Number(rise)}).result;
    const release = [model,context.data.elevation?.version];
    if (sun?.scenario === "heat") {
      const source = `addr shade scenario · ${season} at ${hour}:00 · trees included`;
      const base = {dimension:"heat" as const,subject:"Modelled shade",source,release,minimum:0};
      fields.push({...base,key:"scenario.shade",label:"Area in shade",value:sun.shadeM2,unit:"m²"},
        {...base,key:"scenario.tree-shade",label:"Shade added by trees",value:sun.treeShadeM2,unit:"m²"},
        {...base,key:"scenario.direct",label:"Mean direct exposure",value:sun.meanDirectPercent,unit:"%",maximum:100});
    }
    if (wind?.scenario === "wind") {
      fields.push({dimension:"wind",key:"scenario.wind",subject:"Modelled shelter",label:"Open to wind",unit:"%",
        value:wind.openPercent,minimum:0,maximum:100,release,source:`addr exposure from ${bearing}° · trees included · no wind speed estimate`});
    }
    if (flood?.scenario === "flood") {
      const source = `addr scenario · water level ${rise} m above the low point · no flood probability`;
      fields.push({dimension:"flood",key:"scenario.wet",subject:"Level water scenario",label:"Area below water level",
        unit:"m²",value:flood.wetM2,minimum:0,release,source});
    }
  }
  if (!assessment) return {fields,notes,credits};
  const [utilities,rain,wind] = await Promise.all([
    readUtilities(siteFrame(assessment),assessment),
    readRainfall(assessment,{date:String(defaults("rainfall").date)}).catch(optionalCoverage),
    readStationWind(assessment,{key:assessment.uuid}).catch(optionalCoverage),
  ]);
  // Local-only assets can be viewed in the design study. Never propagate their
  // identifiers, attributes or alignments through a portable property record.
  const open = new Map(utilities.sources.filter(s => s.available && !s.community && s.reuse==="CC BY 4.0").map(s => [s.layer,s]));
  for (const line of utilities.records) {
    const licence = open.get(line.layer);
    if (!licence) continue;
    credits.add(licence.credit+" · "+licence.reuse);
    const id = fingerprint([line.layer,line.sourceId]);
    const subject = line.label+" · "+line.sourceId;
    const base = {dimension:line.group==="easement" ? "land" as const : "utilities" as const,
      subject,source:`${line.provider} · ${licence.sourceDate || licence.retrieved} · mapped geometry only`,
      geometry:line.paths.length===1 ? line.paths[0] as Geometry : undefined,
      release:[licence.retrieved,licence.sourceDate,line.paths]};
    fields.push({...base,key:"asset."+id+".relation",label:"Relation to lot",value:line.relation},
      {...base,key:"asset."+id+".distance",label:"Distance from lot",value:line.distanceM,unit:"m",minimum:0});
    if (line.insideM != null && line.insideM>0) fields.push({...base,key:"asset."+id+".length",
      label:"Length inside lot",value:line.insideM,unit:"m",minimum:0});
  }
  notes.push("Only open-licence utility records are included. Service territories do not establish connections. Check easements against title.");
  if (rain) {
    credits.add(rain.credit+" · "+rain.licence);
    for (const gauge of rain.gauges) {
      if (gauge.day?.status!=="checked" || gauge.day.totalMm==null) continue;
      fields.push({key:"gauge."+gauge.id+".day",dimension:"rain",subject:gauge.name,label:"Gauge rainfall",
        value:gauge.day.totalMm,unit:"mm",minimum:0,release:rain.version,
        source:`${gauge.id} · 24 h ending ${rain.date} at 09:00 AEST · ${(gauge.distanceM/1000).toFixed(1)} km from address`});
    }
  }
  if (wind) {
    credits.add(wind.credit);
    for (const station of wind.stations) {
      const source = `${station.id} · ${wind.first} to ${wind.last} · ${(station.distanceM/1000).toFixed(1)} km from address`;
      const base = {subject:station.name,source,release:wind.version};
      if (station.count>0) fields.push({...base,key:"wind."+station.id+".calm",dimension:"wind",
        label:"Calm hours in valid observations",unit:"%",minimum:0,maximum:100,value:100*station.calm/station.count});
      if (station.air?.meanC!=null) fields.push({...base,key:"air."+station.id+".mean",dimension:"heat",
        label:"Station mean air temperature",unit:"°C",value:station.air.meanC});
    }
  }
  if (rain || wind) notes.push("Weather station readings describe the named station and period. They are not measurements at this address.");
  return {fields,notes,credits};
}
