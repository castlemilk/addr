import { readFile, stat } from "node:fs/promises";
import path from "node:path";
import { addressDetails } from "../address-details";
import { ENRICHMENT_ROOT, parseEnrichment } from "../address-enrichment";
import { savedAnalysisFacts } from "../records/saved";
import type { AddressRoofRecord } from "../address-roofs";
import type { Address } from "../geo-engine";
import { readNeighbourhood } from "../map-estimates/read";
import { DETAIL_RADIUS, type MapCapture } from "../map-estimates/types";
import { propertyMapping, type PropertyMapping } from "../property-register";
import { districtFile } from "../mooroolbark";
import { planningFor } from "../scenarios/planning";
import { hasSharedRoof, propertyRoof, type PropertyRoof } from "../property-roof";
import { buildingSurface } from "../roof-surface";
import { registeredPhoto, registeredRings, registration } from "../studio-site";
import { outlineAreas } from "../property-layers";
import { outlines, streetItems, elevationItems, surveyItems } from "./geometry";
import { indexedSite } from "./index-read";
import { scannedItems } from "./scans";
import type { Fact, Item, PropertyData } from "./types";

let cache: { key: string; records: Promise<AddressRoofRecord[]> } | undefined;
export async function sourceRoofRecords() {
  const file = path.join(process.cwd(),"public/address-roofs.json");
  const info = await stat(file);
  const key = [file,info.ino,info.ctimeMs,info.size].join("/");
  if (key !== cache?.key) {
    cache = { key, records: readFile(file,"utf8").then(source => JSON.parse(source) as AddressRoofRecord[]) };
  }
  return cache.records;
}

export function mainRoof(address: Address, roof: PropertyRoof | null): Item | null {
  if (!roof) return null;
  const { building, aerial, source } = roof;
  const { measurements: m, registered } = buildingSurface(building);
  const rings = registeredRings(building,address.lon,address.lat);
  const usePhoto = building === aerial?.building;
  const massing = usePhoto && !building.rooflineParts?.length;
  const facts: Fact[] = [];
  if (!massing) {
    facts.push({ name:"Roof surface", value:m.surface, unit:"m²" }, { name:"Mean pitch", value:m.pitch, unit:"°" },
      { name:"Eaves",value:building.eaveHeight,unit:"m" }, { name:"Form", value:building.roofType });
  }
  if (building.levels) facts.push({ name:"Levels", value:building.levels });
  if (building.roofMaterial) facts.push({ name:"Material", value:building.roofMaterial });
  const { dx, dy, scale } = registration(building.centroid,address.lon,address.lat);
  const segments: Item["segments"] = registered ? building.rooflineParts?.map(({ring}) =>
    [...ring,ring[0]].map(([x,y]) => [x*scale+dx,y*scale+dy])) : undefined;
  return { key:"primary", group:"roofs", kind:"primary", label:"Selected roof", source, rings, segments, facts,
    scene:usePhoto ? aerial?.photo.scene : undefined, object:usePhoto ? aerial?.objectId : undefined,
    area:m.plan, height:massing ? undefined : m.peak, width:building.widthMeters, length:building.depthMeters,
    notes:hasSharedRoof(roof) ? "A shared roof may serve multiple addresses."
      : massing ? "Only the footprint is supported. The 3D profile is illustrative."
      : "Plan area and roof surface come from the same geometry as 3D Studio. Heights are estimates." };
}

async function savedDetails(address: Address): Promise<PropertyData["saved"]> {
  const file = path.join(process.cwd(),ENRICHMENT_ROOT,String(address.id)+".json");
  const doc = parseEnrichment(await readFile(file,"utf8"));
  if (!doc || doc.address_id!==address.id || doc.full_address!==address.full_address || doc.allocation?.status!=="matched") return [];
  return savedAnalysisFacts(doc);
}

function registerItems(mapping: PropertyMapping, origin: Address, roof: Item | null) {
  const items: Item[] = [];
  for (const feature of mapping.outlines.features) {
    const p = feature.properties;
    if (!p) continue;
    const projected = outlines(feature.geometry,origin);
    const areas = outlineAreas(feature.geometry);
    projected.forEach((rings,i) => {
      const base = { key:p.role+"-"+(p.id ?? p.pfi ?? p.scene ?? "scan")+"-"+i, rings,
        area:areas.length===projected.length ? areas[i] : undefined };
      if (p.role==="property") items.push({ ...base, group:"lot", kind:"lot", label:"Lot boundary", source:"Property register",
        facts:[{name:"Record", value:String(p.id)}], notes:"Mapped site boundary. A site can include several units." });
      if (p.role==="building") items.push({ ...base, group:"roofs",kind:"building", label:"Mapped building",
        source:"Building register", lotShare:typeof p.share==="number" ? p.share : undefined,
        notes:p.supported ? "Building footprint. Roof overhangs can extend beyond it." : "Candidate footprint only. This address may share the building." });
      if (p.role==="aerial_roof" && (!roof || !roof.scene)) items.push({
        ...base, group:"roofs", kind:"aerial", label:"Aerial outline", source:"Registered scan", scene:p.scene, object:p.id,
        notes:"Independent aerial trace. Compare with the selected model before using its measurements." });
      if (p.role==="canopy") items.push({ ...base, group:"trees",kind:"tree",label:"Tree crown",source:"Selected tree scan",
        scene:p.scene, object:p.id, lotShare:p.share, centred:p.centred,
        notes:p.centred ? "Crown centre inside the lot. The trunk position is unknown." : "Crown centre outside the lot. Part of the crown reaches over it." });
    });
  }
  return [...items,...elevationItems(mapping.elevation,origin)];
}

function surfaceData(mapping:PropertyMapping|null) {
  const e=mapping?.elevation;
  const planning=mapping?.propertyIds[0]?.startsWith("VIC:") ? planningFor(mapping.surfaceKey) : null;
  const metrics={
    ...(e && {grade:e.grade,elevation:e.mean,relief:Number((e.high-e.low).toFixed(2))}),
    ...(planning && {planningOverlap:planning.percent}),
  };
  return {planning,metrics};
}

/** Paint the parcel and its street independently of cold scene and survey reads. */
export function registerPreview(address: Address, official=false): PropertyData {
  return registerContext(address,official).data;
}

export function registerContext(address:Address,official=false):PropertyContext {
  const mapping = propertyMapping(address,official ? districtFile : undefined);
  const street = mapping?.street ?? [];
  const items = mapping ? registerItems(mapping,address,null) : [];
  items.push(...streetItems(street,address));
  const {metrics,planning}=surfaceData(mapping);
  const data:PropertyData = { address, pinCount:mapping?.pinCount ?? 1, other:[], titles:mapping?.propertyIds ?? [],
    status:mapping?.status, pinCheck:mapping?.pinCheck, street, canopy:mapping?.canopy ?? null, items, photos:[], saved:[], warnings:[],
    elevation:mapping?.elevation, metrics, sources:mapping?.sources ?? [], study:false };
  return {data,planning,selected:null,scans:null,roofs:[],surfaceKey:mapping?.surfaceKey,
    lotGeometry:mapping?.outlines.features.find(f=>f.properties?.role==="property")?.geometry};
}

/** The API, scenarios and Explorer all use this exact roof and scan selection. */
export async function propertyContext(address: Address, signal: AbortSignal, official=false, includeStudio=false) {
  const warnings: string[] = [];
  const [details,saved,roofs] = await Promise.all([addressDetails(address,true,official), official ? [] : savedDetails(address).catch(() => []),
    official ? [] : sourceRoofRecords().catch(() => { warnings.push("Saved roof models are unavailable."); return []; })]);
  const { mapping, mappingIssue, pin } = details;
  if (mappingIssue) warnings.push(mappingIssue);
  const street = mapping?.street ?? [];
  const canopy = mapping?.canopy ?? null;
  const origin = { lon:address.lon, lat:address.lat };
  const aerial = mapping?.aerialRoof;
  const preferred = [...new Set([canopy?.scene,aerial?.photo.scene].filter((s):s is string => !!s))];
  const [extra, scans] = await Promise.all([
    indexedSite(address,mapping,official).catch(() => { warnings.push("Area comparisons and survey points are unavailable."); return null; }),
    mapping?.propertyIds.length || aerial ? readNeighbourhood(origin,preferred,signal,"property").catch(() => {
      warnings.push("The nearby photos could not be loaded."); return null;
    }) : null,
  ]);
  signal.throwIfAborted();
  const selected = propertyRoof(address,roofs,mapping?.aerialRoof,mapping?.outlines);
  const roof = mainRoof(address,selected);
  const items = mapping ? registerItems(mapping,address,roof) : [];
  if (roof) items.unshift(roof);
  items.push(...streetItems(street,address));
  const photos: MapCapture[] = scans?.captures ?? [];
  if (aerial && !photos.some(c => c.scene===aerial.photo.scene)) photos.push(registeredPhoto(aerial,address.lon,address.lat));
  if (scans) {
    scannedItems(items,address,mapping,scans,extra?.comparison ?? new Map());
    if (scans.unavailable) warnings.push("Some nearby photos were unavailable. Counts may be incomplete.");
    if (items.some(i=>(i.kind==="lot" || i.kind==="strip") && i.rings[0].some(([x,y])=>Math.hypot(x,y)>DETAIL_RADIUS))) {
      warnings.push("This site extends beyond the "+DETAIL_RADIUS+" m window used to find nearby objects. Counts may be incomplete.");
    }
  }
  if (extra) items.push(...surveyItems(extra.street,true,address),...surveyItems(extra.lot,false,address));
  const numbered = new Map<string,number>();
  for (const item of items) {
    if (!["tree","structure","building"].includes(item.kind) && item.group!=="objects" && item.group!=="ground") continue;
    const n = (numbered.get(item.kind) ?? 0) + 1;
    numbered.set(item.kind,n);
    item.label += " " + n;
  }
  const bound = new Set(items.filter(i=>i.scene && i.object).map(i=>i.scene+"/"+i.object));
  // A report can inspect the exact selected local roof as well as a district
  // outline. Never replace a named address with a nearby model.
  const studio = (official || includeStudio) && selected ? {
    site:{ ...origin, title:address.full_address, building:selected.building, source:selected.source,
      aerial:selected.building===selected.aerial?.building ? selected.aerial : undefined,
      elevation:mapping?.elevation, outlines:mapping?.outlines },
    neighbourhood:scans ? { ...scans, roofs:[], objects:scans.objects.filter(o=>bound.has(o.scene+"/"+o.id)) } : undefined,
  } : undefined;
  const {metrics,planning}=surfaceData(mapping);
  const data:PropertyData = { address, studio, district:mapping?.district, pinCount:official ? mapping?.pinCount ?? 1 : pin.count,
    other:pin.options.filter(p => p.id!==address.id).map(p => ({id:p.id, uuid:p.uuid,name:p.full_address})),
    titles:mapping?.propertyIds ?? [], status:mapping?.status, street, canopy, items, photos, saved, warnings,
    elevation:mapping?.elevation, surveyMarks:mapping?.surveyMarks, serviceAreas:details.serviceAreas,
    stormwater:details.stormwater,surroundings:details.surroundings,pinCheck:mapping?.pinCheck,
    metrics:{...extra?.metrics,...metrics}, sources:mapping?.sources ?? [], study:extra?.study ?? false };
  return { data, scans, selected, roofs, planning, surfaceKey:mapping?.surfaceKey,
    lotGeometry:mapping?.outlines.features.find(f=>f.properties?.role==="property")?.geometry };
}

export type PropertyContext = Awaited<ReturnType<typeof propertyContext>>;
