import type { FeatureCollection } from "geojson";
import { findAddressRoof, type AddressRoofRecord } from "./address-roofs";
import type { AerialRoof, Deep3DBuildingData } from "./deep-3d-model";
import type { Address } from "./geo-engine";
import { overlapArea, planArea, replacementTest, type buildingSurface } from "./roof-surface";
import { projectPolygons, registeredRings, type Site } from "./studio-site";

export type PropertyRoof = {
  building: Deep3DBuildingData;
  source: string;
  record?: AddressRoofRecord;
  aerial?: AerialRoof;
  correction?: Deep3DBuildingData;
  mappedSupport?: Site["mappedSupport"];
};

export function hasSharedRoof(roof:PropertyRoof) {
  return !!roof.record?.shared_with?.length;
}

export type SelectedRoof = PropertyRoof & {
  address: Address;
  surface: ReturnType<typeof buildingSurface>;
};

export function aerialName(roof: AerialRoof) {
  if (roof.source === "reviewed") return "Reviewed outline";
  if (roof.source === "edited") return "Edited outline";
  return "Aerial outline";
}

/** A historical correction can be translated off the roof. Only prefer an
 * automatic trace over it when the two shapes strongly disagree and a single
 * independently mapped building corroborates the trace. Leave both intact. */
export function corroborate(aerial: Deep3DBuildingData, correction: Deep3DBuildingData, outlines?: FeatureCollection) {
  const candidates = outlines?.features.filter(f => f.properties?.role === "building");
  if (candidates?.length !== 1 || candidates[0].properties?.supported !== true) return;
  const { lon, lat } = aerial.centroid;
  const footprints = projectPolygons(candidates[0].geometry, lon, lat);
  if (footprints.length !== 1) return;
  const [saved, ...holes] = registeredRings(correction, lon, lat);
  if (replacementTest(aerial.ringMeters, aerial.holesMeters ?? [])(saved, holes)) return;
  const [mapped, ...gaps] = footprints[0];
  const intersection = overlapArea(mapped, gaps);
  const traceShare = intersection(aerial.ringMeters, aerial.holesMeters) / planArea(aerial.ringMeters, aerial.holesMeters);
  const savedShare = intersection(saved, holes) / planArea(saved, holes);
  if (traceShare >= .75 && savedShare <= .25) return { aerial: traceShare, correction: savedShare };
}

/** Use one source and the same local geometry in Studio and on the tilted map. */
export function propertyRoof(
  address: Pick<Address, "id" | "lon" | "lat" | "full_address"> & { uuid?: string },
  records: AddressRoofRecord[],
  evidence?: AerialRoof,
  outlines?: FeatureCollection,
): PropertyRoof | null {
  // The saved roof file is keyed exclusively by local register IDs.
  const candidate = address.uuid?.startsWith("vicmap-addr-") ? null
    : findAddressRoof(records, address.lon, address.lat, 45, address.id);
  const match = candidate?.record.full_address === address.full_address ? candidate : null;
  const aerial = evidence?.addressId === address.id && (!evidence.addressUuid || evidence.addressUuid === address.uuid)
    ? evidence : undefined;
  const correction = match?.record.boundary_source === "crm" ? match.building : undefined;
  if (aerial) {
    if (correction && aerial.source !== "reviewed") {
      const mappedSupport = corroborate(aerial.building, correction, outlines);
      if (mappedSupport) {
        return { building: aerial.building, source: aerialName(aerial), record: match!.record, aerial, correction, mappedSupport };
      }
      return { building: correction, source: "Saved correction", record: match!.record, aerial, correction };
    }
    return { building: aerial.building, source: aerialName(aerial), record: match?.record, aerial, correction };
  }
  return match && { ...match, correction, source: correction ? "Saved correction" : "Extracted roof" };
}
