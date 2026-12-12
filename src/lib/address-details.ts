import { addressesAtPin, getAddressById, type Address } from "./geo-engine";
import type { AddressDetails } from "./location-lookup";
import { propertyMapping } from "./property-register";
import { districtFile, districtPin, mooroolbarkForLocal, officialAddress } from "./mooroolbark";
import { isDistrictAddress } from "./explorer/street";
import { readAddressSceneRoof } from "./address-scene-roof";

/** The address panel, 3D map and explorer share exactly the same capture selection. */
export async function addressDetails(address: Address, allUnits = false, official = false): Promise<AddressDetails> {
  const pin = official ? districtPin(address, allUnits) : addressesAtPin(address, allUnits);
  let mapping;
  try {
    mapping = propertyMapping(address,official ? districtFile : undefined);
  } catch {
    return { address, pin, mapping: null, mappingIssue: "The property outlines are temporarily unavailable." };
  }
  if (!mapping) return { address, pin, mapping };
  try {
    const district = mooroolbarkForLocal(address,official);
    if (district) {
      mapping.district = {
        pfi: district.pfi, result: district.result, hasAerialOutline: Boolean(district.roof), zoneCodes:district.zoneCodes,
      };
    }
    // A missing scene cannot hide the register's independent 2D evidence.
    // Never fetch a graph from a different capture.
    const eligible = district?.capture || (!official && (!district || ["mapped_only", "aerial_only", "several"].includes(district.result)));
    const scene = eligible ? await readAddressSceneRoof(address, district?.capture).catch(() => null) : null;
    const outline = scene?.outline ?? district?.roof;
    if (scene) mapping.aerialRoof = { ...scene.roof, addressUuid:address.uuid };
    if (outline) {
      mapping.outlines.features.push({
        type: "Feature", geometry: outline,
        properties: {
          role: "aerial_roof", pfi: district?.pfi, scene: scene?.roof.photo.scene ?? district?.scene,
          id: scene?.roof.objectId, model: !!scene,
        },
      });
    }
    return { address, pin, mapping };
  } catch {
    return { address, pin, mapping, mappingIssue: "The aerial comparison is temporarily unavailable." };
  }
}

export function addressQuery(params: URLSearchParams) {
  const raw = params.get("address") ?? "";
  const uuid = params.get("addressUuid");
  if (!/^[1-9]\d{0,14}$/.test(raw)) return { error: "Choose a valid address identifier." };
  if (uuid !== null && !/^[a-zA-Z0-9_-]{1,128}$/.test(uuid)) return { error: "Choose a valid source address identifier." };
  return { id: uuid ?? Number(raw) };
}

/** UUIDs can locate reindexed local addresses. A district UUID encodes its PFI
 * and must agree with the supplied number before any evidence is returned. */
export function resolveAddress(params: URLSearchParams):
  { address:Address; district:boolean } | { error:string; status:number } {
  const query = addressQuery(params);
  if (query.id === undefined) return { error:query.error, status:400 };
  const district = typeof query.id === "string" && isDistrictAddress(query.id);
  const address = district ? officialAddress(Number(params.get("address"))) : getAddressById(query.id);
  if (district && address?.uuid !== query.id) return { error:"This district record is unavailable.", status:404 };
  if (!address) return { error:"That address is absent from the local register.", status:404 };
  if (params.has("addressName") && params.get("addressName") !== address.full_address) {
    return { error:"The search result differs from the local register. Choose another address.", status:409 };
  }
  return { address,district };
}
