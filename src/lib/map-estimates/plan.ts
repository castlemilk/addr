import { isDistrictAddress } from "../explorer/street";
import { findAddressRoof, type AddressRoofRecord } from "../address-roofs";
import type { Deep3DBuildingData } from "../deep-3d-model";
import { corroborate, type SelectedRoof } from "../property-roof";
import { buildingSurface, planArea, overlapArea } from "../roof-surface";
import { mountOnSurface } from "../scene-roof-mount";
import { solarPlane } from "../scene-solar";
import { registeredRings, registration } from "../studio-site";
import { Footprints } from "./coverage";
import type { AddressPin, Footprint, MapObject, MapRoof, Neighbourhood, Origin } from "./types";

export type PlannedRoof = Footprint & {
  roof: number[]; wall: number[]; selected: boolean; registered: boolean;
  building: Deep3DBuildingData; source: string; scene?: string; id?: string;
  address?: number; pin?: AddressPin; peak: number; area: number;
  surface: number; uncertain?: boolean; defaultHeight?: boolean;
};
export type PlannedObject = MapObject & { support?:PlannedRoof; mounted?: number[]; elevation?: number; tilt?: number; roofPatch?: boolean };

export function placeRoof(building: Deep3DBuildingData, origin: Origin, surface = buildingSurface(building)) {
  const { scale, dx, dy } = registration(building.centroid, origin.lon, origin.lat);
  const move = (values: number[]) => values.map((coordinate, i) =>
    coordinate * scale + (i % 3 === 0 ? dx : i % 3 === 1 ? dy : 0));
  const [ring, ...holes] = registeredRings(building, origin.lon, origin.lat);
  return { ring, holes, roof: move(surface.roof), wall: move(surface.wall),
    registered: surface.registered, peak: surface.measurements.peak, area: surface.measurements.plan,
    surface: surface.measurements.surface, building };
}

function preferTrace(roof: MapRoof, saved: Deep3DBuildingData) {
  if (roof.reviewed) return true;
  const mapped = roof.match?.mapped;
  return !!mapped && !!corroborate(roof.building, saved, {
    type: "FeatureCollection", features: [{ type: "Feature", geometry: mapped,
      properties: { role: "building", supported: true } }],
  });
}

function onRoof(object: MapObject, supports: Footprints<PlannedRoof>): PlannedObject | null {
  if (object.model.placement === "absolute") {
    if (object.kind !== "solar_panel") return object;
    const solar = solarPlane(object.ring, object.model, [], object.holes);
    return { ...object, support:supports.match(object,.99) ?? undefined, mounted: solar.positions, elevation: solar.max + object.model.height_m, tilt: solar.tilt_deg };
  }
  // The correct supporting roof can come from a more complete capture or a
  // saved correction. A parent ID alone never proves that the bank still fits.
  const parent = supports.match(object, .99);
  if (!parent) return null;
  const area = planArea(object.ring, object.holes);
  const common = overlapArea(parent.ring, parent.holes)(object.ring, object.holes);
  const mounted = mountOnSurface(object, object.ring, object.holes, parent.roof, 0,
    { area_m2: area, outside_outline_m2: Math.max(0, area - common) }, parent.registered ? "roof" : "flat");
  if (!mounted.positions.length) return null;
  if (mounted.roofPatch && mounted.solar?.automatic) {
    return { ...object, support:parent, mounted: mounted.roofPatch, roofPatch: true };
  }
  return { ...object, support:parent, mounted: mounted.positions, elevation: mounted.max + object.model.height_m, tilt: mounted.solar?.tilt_deg };
}

/** Resolve the mesh once per packet or selection. Hiding buildings must not
 * lower panels to the ground, mutate the source data or require a new fetch. */
export function planModels(
  origin: Origin, data: Neighbourhood | null, selected: SelectedRoof | null,
  records: AddressRoofRecord[], experimental: boolean,
  covered: (lon: number, lat: number) => boolean = () => false,
) {
  const supports = new Footprints<PlannedRoof>();
  const roofs: PlannedRoof[] = [];
  const add = (roof: PlannedRoof) => {
    const { lon, lat } = roof.building.centroid;
    if (!roof.roof.length || covered(lon, lat) || supports.match(roof, .35)) return;
    roofs.push(roof);
    supports.add(roof);
  };
  if (selected) {
    const trace = selected.building === selected.aerial?.building ? selected.aerial : undefined;
    add({ ...placeRoof(selected.building, origin, selected.surface), selected: true, source: selected.source,
      scene: selected.aerial?.photo.scene, id: selected.aerial?.objectId, address: selected.address.id,
      uncertain: trace?.uncertain, defaultHeight: trace?.heightSource === "class-prior" });
  }
  const linked = new Map(data?.roofs.filter(r => r.match && !isDistrictAddress(r.match.uuid)).map(r => [r.match!.id, r]));
  const superseded = new Set<MapRoof>();
  const drawRecord = (record: AddressRoofRecord, saved: boolean) => {
    const { address_id: id, centroid, address_point: pin } = record;
    if ((selected?.address.id === id && !isDistrictAddress(selected.address.uuid)) || covered(centroid.lon, centroid.lat) ||
        Math.abs(centroid.lat - origin.lat) > .04 || Math.abs(centroid.lon - origin.lon) > .08) return;
    const match = findAddressRoof([record], pin.lon, pin.lat, 0, id);
    if (!match || (!saved && !match.building.rooflineParts?.length)) return;
    const trace = linked.get(id);
    if (trace?.match?.name === record.full_address) {
      if (!saved || preferTrace(trace, match.building)) return;
      superseded.add(trace);
    }
    add({ ...placeRoof(match.building, origin), selected: false, address: id, pin: { ...pin, name: record.full_address },
      source: saved ? "Saved correction" : "Extracted roof" });
  };
  for (const record of records) if (record.boundary_source === "crm") drawRecord(record, true);
  for (const roof of data?.roofs ?? []) {
    if (superseded.has(roof) || (selected && ((roof.match?.id === selected.address.id &&
        (!roof.match.uuid || roof.match.uuid === selected.address.uuid)) ||
        (roof.scene === selected.aerial?.photo.scene && roof.id === selected.aerial.objectId)))) continue;
    const pin = roof.match && { lon: roof.match.lon, lat: roof.match.lat, uuid: roof.match.uuid, name: roof.match.name };
    add({ ...placeRoof(roof.building, origin), selected: false, scene: roof.scene, id: roof.id, pin,
      address: roof.match?.id, source: roof.reviewed ? "Reviewed outline" : "Aerial outline",
      uncertain: roof.uncertain, defaultHeight: roof.defaultHeight });
  }
  if (experimental) for (const r of records) if (r.boundary_source !== "crm") drawRecord(r, false);
  return { origin, roofs, supports, objects: planObjects(data?.objects ?? [], supports) };
}

/** Studio rechecks support against the roof under preview. A change to
 * pitch or outline must not leave the old array suspended in mid-air. */
export function planObjects(candidates: MapObject[], supports: Footprints<PlannedRoof>) {
  const objects: PlannedObject[] = [];
  for (const object of candidates) {
    if (object.footprintOnly) { objects.push(object); continue; }
    if (["solar_panel", "skylight", "chimney"].includes(object.kind)) {
      const mounted = onRoof(object, supports);
      if (mounted) objects.push(mounted);
    } else objects.push(object);
  }
  return objects;
}
export type ModelPlan = ReturnType<typeof planModels>;
