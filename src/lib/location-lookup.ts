import type { Address as WireAddress, Place as WirePlace } from "@/gen/geo/v1/geo_pb";
import type { Address, Place, ReverseGeocodeResult } from "./geo-engine";
import type { PropertyMapping } from "./property-register";
import { geoClient } from "./connect-client";
import { closestAddresses, includeDistrict } from "./address-matches";

/** Some source unit numbers include their own prefix. Keep the raw value
 * for identity checks, links and saved-analysis matching. */
export function addressLabel(value: string) {
  return value.replace(/^Unit\s+Unit\s+/i, "Unit ");
}

export interface AddressDetails {
  address: Address;
  /** The suburb it is filed under, when the suburb snapshot is installed. */
  locality?: Pick<import("./suburbs/types").Suburb, "salCode" | "state" | "slug" | "name">;
  pin: { count: number; options: Pick<Address, "id" | "uuid" | "full_address">[] };
  mapping: PropertyMapping | null;
  mappingIssue?: string;
  serviceAreas?: import("./service-areas").AreaSummary;
  stormwater?: import("./stormwater").CityDrains;
  surroundings?: import("./surroundings").ContextSummary;
}

export async function readAddress(id: number, uuid: string | undefined, signal: AbortSignal, options?: { allUnits: boolean }): Promise<AddressDetails> {
  const params = new URLSearchParams({ address: String(id) });
  if (uuid) params.set("addressUuid", uuid);
  if (options?.allUnits) params.set("units", "all");
  const response = await fetch(`/api/address?${params}`, { cache: "no-store", signal });
  if (!response.ok) throw new Error("The selected address could not be loaded.");
  const data: AddressDetails = await response.json();
  if (uuid ? data.address.uuid !== uuid : data.address.id !== id) throw new Error("The address identifier changed.");
  return data;
}

function toPlace(p: WirePlace): Place {
  return {
    id: Number(p.id), uuid: p.uuid, name: p.name, category: p.category ?? null,
    brand: p.brand ?? null, address_text: p.addressText ?? null,
    suburb: p.suburb ?? null, state: p.state ?? null, postcode: p.postcode ?? null,
    lat: p.latitude, lon: p.longitude, phone: p.phone ?? null, website: p.website ?? null,
    confidence: p.confidence ?? null, distance_meters: p.distanceMeters,
  };
}

function toAddress(a: WireAddress): Address {
  return {
    id: Number(a.id), uuid: a.uuid, full_address: a.fullAddress,
    unit: a.unit ?? null, number: a.number ?? null, street: a.street ?? null,
    suburb: a.suburb ?? null, state: a.state ?? null, postcode: a.postcode ?? null,
    lat: a.latitude, lon: a.longitude, distance_meters: a.distanceMeters,
  };
}

async function districtPoints(lat:number, lon:number, signal:AbortSignal): Promise<Address[]> {
  try {
    const params = new URLSearchParams({lat:String(lat),lon:String(lon),source:"district",radius:"500",limit:"60"});
    const response=await fetch("/api/nearby?"+params,{signal});
    return response.ok ? (await response.json()).addresses : [];
  } catch { return []; }
}

export async function reverseLookup(lat: number, lon: number, signal: AbortSignal) {
  const points=districtPoints(lat,lon,signal);
  try {
    const response = await geoClient.reverseGeocode({
      latitude: lat, longitude: lon, maxRadiusMeters: 300,
    }, { signal, timeoutMs: 4500 });
    const result: ReverseGeocodeResult = {
      query: { lat: response.query?.latitude ?? lat, lon: response.query?.longitude ?? lon },
      match_type: response.matchType as ReverseGeocodeResult["match_type"],
      place: response.place ? toPlace(response.place) : null,
      address: response.address ? toAddress(response.address) : null,
      formatted_title: response.formattedTitle, formatted_subtitle: response.formattedSubtitle,
      nearby_places: response.nearbyPlaces.map(toPlace), nearby_addresses: response.nearbyAddresses.map(toAddress),
      execution_time_ms: response.executionTimeMs,
    };
    const district=await points;
    return { result:includeDistrict(result,district), fallback:false,district };
  } catch (error) {
    if (signal.aborted) throw error;
    const response = await fetch(`/api/reverse?lat=${lat}&lon=${lon}&radius=300`, { signal });
    if (!response.ok) throw new Error("No address service available");
    return { result:await response.json() as ReverseGeocodeResult, fallback:true,district:await points };
  }
}

export async function nearbyLookup(lat: number, lon: number, signal: AbortSignal, district?:Address[]): Promise<{ places: Place[]; addresses: Address[] }> {
  const points=district ?? districtPoints(lat,lon,signal);
  try {
    const data = await geoClient.getNearby({
      latitude: lat, longitude: lon, radiusMeters: 500, limit: 60,
    }, { signal, timeoutMs: 4500 });
    return { places:data.places.map(toPlace),addresses:closestAddresses(data.addresses.map(toAddress),await points,60) };
  } catch (error) {
    if (signal.aborted) throw error;
    const response = await fetch(`/api/nearby?lat=${lat}&lon=${lon}&radius=500&limit=60`, { signal });
    if (!response.ok) throw new Error("Nearby results unavailable");
    return response.json();
  }
}
