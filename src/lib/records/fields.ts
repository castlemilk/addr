import { featureIdentity, fingerprint } from "./identity";
import type { Geometry } from "../annotations/model";
import { featureCollection } from "../explorer/display";
import type { PropertyContext } from "../explorer/property";
import { METRICS, type Metric } from "../explorer/types";
import type { SectionReport } from "../ground/types";
import type { Assessment } from "../sites/types";
import type { Kind, Reading, RecordAddress } from "./types";
import { metricDimension, type Dimension } from "./dimensions";
export { dimensions } from "./dimensions";

// Observations whose absence cannot be inferred from a scan. Keep event measurements
// separate from historical surveys, planning layers and hypothetical weather scenarios.
type Extra = [Dimension, string, string, Kind, string?, number?, number?];
const observations: Extra[] = [
  ["land","boundary","Boundary discrepancy seen","boolean"],
  ["land","easement","Easement on title","text"],
  ["buildings","use","Observed use","text"],
  ["buildings","levels","Storeys","integer","",1],
  ["buildings","floor","Finished floor level","number","m AHD"],
  ["buildings","threshold","Entry threshold above ground","number","mm",0],
  ["roofs","condition","Roof condition","text"],
  ["roofs","downpipes","Downpipes","integer","",0],
  ["objects","panels","Solar panels","integer","",0],
  ["objects","other","Additional object","text"],
  ["trees","additional","Unmapped tree","text"],
  ["trees","trunk","Trunk diameter at breast height","number","cm",0],
  ["ground","pervious","Permeable ground","number","m²",0],
  ["ground","paving","Hard surfaces","number","m²",0],
  ["ground","surface","Surface material","text"],
  ["street","kerb","Kerb height","number","mm",0],
  ["street","condition","Path condition","text"],
  ["elevation","level","Ground level at observation","number","m AHD"],
  ["survey","benchmark","Local benchmark reference","text"],
  ["planning","permit","Permit reference","text"],
  ["flood","mark","High water mark","number","m AHD"],
  ["flood","depth","Observed water above ground","number","mm",0],
  ["runoff","entry","Surface water entered the lot","boolean"],
  ["runoff","inlet","Inlet condition","text"],
  ["runoff","pit","Pit lid level","number","m AHD"],
  ["utilities","sewer","Sewer access point","text"],
  ["utilities","stormwater","Stormwater connection","text"],
  ["utilities","water","Water connection","text"],
  ["utilities","power","Electrical connection","text"],
  ["utilities","gas","Gas connection","text"],
  ["utilities","communications","Telecommunications connection","text"],
  ["heat","temperature","Air temperature","number","°C"],
  ["heat","surface","Surface temperature","number","°C"],
  ["heat","shade","Shaded area on site","number","%",0,100],
  ["wind","speed","Wind speed","number","km/h",0],
  ["wind","from","Wind from true north","number","°",0,360],
  ["wind","shelter","Wind obstruction","text"],
  ["rain","depth","Rain gauge total","number","mm",0],
  ["rain","duration","Observation period","number","min",0],
  ["imagery","change","Visible site change","text"],
];

export type Field = {
  dimension: Dimension; key: string; subject: string; label: string; source: string;
  value?: string | number | null; kind?: Kind; unit?: string; minimum?: number; maximum?: number;
  geometry?: Geometry; release?: unknown;
};
export function sourceReadings(address: RecordAddress, context: PropertyContext, site?: Assessment, terrain?: SectionReport, references: Field[] = []) {
  const {data,planning,surfaceKey} = context;
  const {elevation,stormwater,surveyMarks,serviceAreas,surroundings,district} = data;
  const fields: Reading[] = [];
  const used = new Set<string>();
  function add({key, dimension, subject, label, value, unit="", kind = typeof value === "string" ? "text" : "number",
    geometry, minimum, maximum, source, release}: Field) {
    if (used.has(key)) return;
    used.add(key);
    const original = value == null || (typeof value === "number" && !Number.isFinite(value)) || !String(value).trim()
      ? undefined : String(value);
    const row = {key,dimension,subject,label,original,kind,unit,minimum,maximum,source,geometry};
    fields.push({...row, version:fingerprint([address.uuid,address.name,address.lon,address.lat,row,release])});
  }

  const shapes = featureCollection(data,data.items).features;
  const lot = shapes.find(f => f.properties.kind === "lot")?.geometry as Geometry | undefined;
  const primary = shapes.find(f => f.properties.kind === "primary")?.geometry as Geometry | undefined;
  for (const name of Object.keys(METRICS) as Metric[]) {
    const [label,unit,meaning] = METRICS[name];
    const dimension = metricDimension[name];
    const release = dimension === "elevation" ? elevation?.version : name === "planningOverlap" ? planning?.version : surfaceKey;
    add({dimension, key:"metric."+name, subject:"Property", label, value:data.metrics[name], unit,
      kind:unit ? "number" : "integer", minimum:name === "elevation" ? undefined : 0,
      maximum:unit === "%" && name !== "grade" ? 100 : undefined,
      source:meaning, release, geometry:["land","buildings","flood"].includes(dimension) ? lot : undefined});
  }

  // Use the same shapes and facts as the address inspector and its GeoJSON download.
  // Opaque feature keys keep internal scene names out of the public record.
  data.items.forEach((item,index) => {
    const {dimension,prefix} = featureIdentity(item);
    const geometry = shapes[index].geometry as Geometry;
    const base = {dimension, subject:item.label, source:item.source, geometry,
      release: dimension === "elevation" ? elevation?.version : undefined};
    const measures = [["area","Plan area","m²"],["length","Length","m"],["width","Width","m"],
      ["height","Height","m"],["radius","Radius","m"],["photoHeight","Height from imagery","m"]] as const;
    for (const [key,label,unit] of measures) {
      if (item[key] == null && !(key === "height" && ["tree","primary","building"].includes(item.kind))) continue;
      add({...base,key:prefix+"."+key,label,unit,minimum:0,value:item[key]});
    }
    if (item.lotShare != null && item.lotShare < 1) add({...base,key:prefix+".share",label:"Share on lot",unit:"%",
      value:item.lotShare*100,minimum:0,maximum:100});
    if (item.stripShare != null && item.stripShare>.001) add({...base,key:prefix+".strip-share",label:"Over the nature strip",
      value:item.stripShare*100,unit:"%",minimum:0,maximum:100});
    if (item.reference) add({...base,key:prefix+".reference",label:"2017–18 LiDAR height match",value:item.reference.height,
      source:"Historical tree match · "+item.reference.ufi+" · current height unknown",unit:"m",minimum:0,release:item.reference.ufi});
    for (const {name:label,value,unit} of item.facts ?? []) {
      const pitch = label === "Mean pitch";
      add({...base,key:prefix+"."+slug(label),label,value,unit,minimum:pitch || label === "Eaves" ? 0 : undefined,
        maximum:pitch ? 90 : undefined});
    }
    if (item.kind === "primary" && !item.facts?.some(f => f.name === "Material")) {
      add({...base,key:"roof.material",kind:"text",label:"Material"});
    }
    if (dimension === "trees") {
      add({...base,key:prefix+".species",label:"Species",kind:"text"});
      add({...base,key:prefix+".present",label:"Still present",kind:"boolean"});
    }
    if (["ground","objects"].includes(dimension)) add({...base,key:prefix+".class",label:"Classification",value:item.kind});
  });

  if (!primary) add({dimension:"roofs",key:"roof.material",subject:"Property",label:"Material",kind:"text",source:"Field observation"});
  if (district?.zoneCodes?.length) add({dimension:"planning",key:"planning.zone",subject:"Mapped lot",
    label:"Zone",source:"Vicmap Planning",value:district.zoneCodes.join(", "),geometry:lot,release:surfaceKey});
  if (planning?.controls.length) add({dimension:"flood",key:"flood.controls",subject:"Planning controls",label:"Codes",
    value:[...new Set(planning.controls.map(c => c.code))].join(", "),source:planning.credit,release:planning.version,geometry:lot});
  if (surroundings) {
    for (const parcel of surroundings.atPin) add({dimension:"land",key:"parcel."+parcel.ufi,subject:"Parcel at address pin",
      label:"Parcel UFI",value:String(parcel.ufi),source:"Vicmap Property",release:surroundings.version});
  }
  for (const mark of surveyMarks?.marks ?? []) {
    add({dimension:"survey",key:"mark."+mark.ufi,subject:mark.name,label:"Published height",unit:"m AHD",
      value:mark.heightAhdM,source:"Vicmap Position · "+(mark.heightDate ?? "date unknown"),release:surveyMarks?.version,
      geometry:{type:"Point",coordinates:[mark.lon,mark.lat]}});
  }
  for (const provider of serviceAreas?.areas ?? []) add({dimension:"utilities",key:`area.${provider.layer}.${provider.id}`,
    subject:"Service area",label:provider.role,source:"Service territory at address pin · connection unknown",
    value:provider.name,release:serviceAreas?.version});
  if (stormwater) {
    const base = {dimension:"runoff" as const,subject:"Mapped stormwater",unit:"m",source:stormwater.attribution,
      release:stormwater.version,minimum:0};
    add({...base,key:"drains.pit",label:"Nearest pit",value:stormwater.nearestPitM});
    add({...base,key:"drains.pipe",label:"Nearest pipe",value:stormwater.nearestPipeM});
  }
  if (elevation) {
    const base = {dimension:"elevation" as const,subject:"Lot terrain",source:"Vicmap Elevation · historical terrain estimate",
      unit:"m AHD",release:elevation.version,geometry:lot};
    add({...base,key:"levels.low",label:"Lowest ground",value:elevation.low});
    add({...base,key:"levels.high",label:"Highest ground",value:elevation.high});
    add({...base,key:"levels.bearing",label:"Downhill bearing",value:elevation.bearing,unit:"°",minimum:0,maximum:360});
  }
  if (terrain) {
    const base = {subject:"Midpoint of longest frontage",source:"addr street section · historical terrain estimate",
      unit:"m",dimension:"elevation" as const,release:terrain.version};
    if (terrain.section) {
      add({...base,key:"levels.to-front",label:"Fall to front boundary",value:terrain.section.fallToFrontM});
      add({...base,key:"levels.to-building",label:"Fall to building",value:terrain.section.fallToBuildingM});
    }
    const runoff = terrain.runoff;
    if (runoff) {
      const model = {dimension:"runoff" as const,source:`addr downhill paths · ${runoff.marginM} m window · bare terrain only`,
        release:terrain.version,unit:"m²",minimum:0};
      add({...model,key:"runoff.area",subject:"Modelled inflow",label:"Contributing ground",value:runoff.contributingM2});
      const upstream=runoff.upstream;
      if (upstream) {
        const partial=upstream.terrainGaps || upstream.reachedCellLimit || upstream.reachedDistanceLimit;
        add({...model,key:"runoff.upstream",subject:"Modelled inflow",label:"Ground including upstream paths",
          source:"addr downhill paths · bare terrain · "+(partial ? "partial search" : "connected cells"),value:upstream.contributingM2});
      }
      for (const [rank,entry] of runoff.entries.entries()) {
        const location: Geometry = {type:"Point",coordinates:[entry.entry.lon,entry.entry.lat]};
        add({...model,key:"entry."+entry.id,subject:"Modelled path "+(rank+1),label:"Contributing ground",value:entry.areaM2,
          geometry:location});
      }
    }
  }
  if (site) {
    const base = {dimension:"flood" as const,source:"District flood study · mapped intersection only",
      release:site.release.version,geometry:lot,unit:"m²",minimum:0,subject:"Study extent"};
    if (site.site.studyM2 != null) add({...base,key:"study.lot",label:"Lot overlap",value:site.site.studyM2});
    if (site.site.studyBuildingM2 != null) add({...base,key:"study.building",label:"Building overlap",value:site.site.studyBuildingM2});
    const block = site.site.heat?.block;
    if (block && site.heatIndex) add({dimension:"heat",key:"heat.block",subject:"Block "+block.code,
      source:"Urban heat study · "+site.heatIndex.year+" · block average",release:site.heatIndex.version,
      label:"Temperature excess",value:block.excessC,unit:"°C"});
  }
  const analysisDate = data.saved.find(f=>f.recordKey==="saved.analysis-date")?.value;
  for (const fact of data.saved) add({dimension:"imagery",key:fact.recordKey,subject:"Saved analysis",label:fact.name,
    source:"Matched aerial analysis",value:fact.value,unit:fact.unit,release:analysisDate});
  for (const reference of references) add(reference);
  for (const [dimension,id,label,kind,unit,minimum,maximum] of observations) {
    add({dimension,key:"observed."+dimension+"."+id,subject:"Field observation",label,kind,unit,minimum,maximum,
      source:"Recorded on site or from dated evidence",release:surfaceKey});
  }
  return fields;
}

function slug(text: string) {
  return text.toLowerCase().replace(/[^a-z0-9]+/g,"-").replace(/^-|-$/g,"") || fingerprint(text);
}
