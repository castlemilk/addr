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

type AddressResult = { address:Address; district:boolean } | { error:string; status:number };

/** Local row IDs and Vicmap PFIs are separate namespaces. An exact UUID never
 * needs a fallback local ID, including after a register is reindexed. */
export function addressByKey(key: number | string): AddressResult {
  if (typeof key === "string" && isDistrictAddress(key)) {
    const id = Number(key.slice("vicmap-addr-".length));
    const address = Number.isSafeInteger(id) && id > 0 ? officialAddress(id) : null;
    return address?.uuid === key ? { address, district:true }
      : { error:"This district record is unavailable.", status:404 };
  }
  const address = getAddressById(key);
  return address ? { address, district:false }
    : { error:"That address is absent from the local register.", status:404 };
}

/** A district UUID must also agree with the address number supplied by the map. */
export function resolveAddress(params: URLSearchParams): AddressResult {
  const query = addressQuery(params);
  if (query.id === undefined) return { error:query.error, status:400 };
  const result = addressByKey(query.id);
  if ("error" in result) return result;
  if (result.district && Number(params.get("address")) !== result.address.id) {
    return { error:"This district record is unavailable.", status:404 };
  }
  if (params.has("addressName") && params.get("addressName") !== result.address.full_address) {
    return { error:"The search result differs from the local register. Choose another address.", status:409 };
  }
  return result;
}
