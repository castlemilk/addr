import { similarTerm } from "./address-terms";
import type { SitePinCheck } from "./pin-check";
import type { Address, ReverseGeocodeResult, SearchResultItem } from "./geo-engine";

export type Location = { lat: number; lon: number };
export type PropertyPreview = {
  parcel: string;
  buildings: string;
  plotArea?: number;
  pinCheck?: SitePinCheck;
  grade?: number;
  stripWidth?: number;
  trees?: number;
};
export type Match = SearchResultItem & {
  stateArea?: string;
  locality?: {sal:string; state:string; slug:string; street?:string};
  /** Where a council's own page is. */
  council?: string;
  uuid?: string;
  preview?: PropertyPreview;
  /** The same street label belongs to more than one official record. */
  ambiguous?: boolean;
  /** Same full geographic geometry as another matching label, before SVG scaling. */
  sharedBoundary?: boolean;
  /** Less certain results require an explicit choice. */
  suggestion?: boolean;
};

/** A district entry and a local row can spell the same address differently.
 * Source IDs are never interchangeable, even if the display label agrees. */
export function sameAddressLabel(a: Address, b: Address) {
  const label = (r: Address) => {
    // "Unit UNIT 18 66-74" and "18/66-74" can denote distinct pins for
    // the same unit. Compare the full unit, house range and street.
    const number=addressMapLabel(r);
    const street=number && r.street ? number+" "+r.street : addressPartsForLookup(r.full_address).street;
    return [street,r.suburb,r.state,r.postcode].join(" ").toLowerCase().replace(/\s+/g," ").trim();
  };
  return label(a) === label(b);
}

export function pinDistance(metres:number) {
  return metres<.1 ? "under 0.1 m" : metres.toFixed(metres<10 ? 2 : 1)+" m";
}

export function pinPosition(check:SitePinCheck) {
  return check.relation==="boundary" ? "Pin on boundary" : "Pin "+pinDistance(check.edgeDistanceM)+" "+check.relation;
}

/** Only decimal latitude followed by longitude. Don't feed invalid coordinates to fuzzy text search. */
export function coordinateQuery(value: string): Location | "invalid" | null {
  const text = value.trim();
  const pair = text.match(/^\(?([+-]?\d{1,3}(?:\.\d+)?)\s*[,;]\s*([+-]?\d{1,3}(?:\.\d+)?)\)?$/);
  if (!pair) return null;
  if (text.startsWith("(") !== text.endsWith(")")) return "invalid";
  const lat = Number(pair[1]), lon = Number(pair[2]);
  return Math.abs(lat)<=85 && Math.abs(lon)<=180 ? { lat,lon } : "invalid";
}

/** A nearby unit must not be displayed as its entire parent site. Omit
 * unrecognised labels instead of losing the distinguishing part. */
export function addressMapLabel(address: Pick<Address,"unit"|"number">) {
  const number = address.number?.trim();
  if (!number || !/^\d+[a-z]?(?:-\d+[a-z]?)?$/i.test(number)) return;
  const unit = address.unit?.trim().replace(/^(?:unit|flat|apt|suite)\s+/i, "");
  if (unit && !/^[a-z]?\d+[a-z]?$/i.test(unit)) return;
  return unit ? unit + "/" + number : number;
}

/** Keep the original address string for identity verification and the source spelling for units. */
export function addressPartsForLookup(title: string) {
  const text = title.replace(/^Unit\s+Unit\s+/i,"Unit ").replace(/ MOOROOLBARK 3138$/,", Mooroolbark VIC 3138");
  const [street,...rest] = text.split(", ");
  return { street, locality:rest.join(", ") };
}

export function numberedAddress(query:string) {
  return /^(?:(?:unit|suite|lot|apt)\s*)?\d/i.test(query.trim());
}

export function combineMatches(query: string, register: Match[], other: Match[]): Match[] {
  const exact = new Set(register.map(row=>row.id+"\n"+row.title));
  const tokens: string[] = query.toLowerCase().match(/[a-z0-9]+/g) ?? [];
  if (!tokens.length) return register;
  const numbered = numberedAddress(query);
  const places: Match[] = [], alternatives: Match[] = [];
  for (const item of other) {
    if (item.type==="address" && exact.has(item.id+"\n"+item.title)) continue;
    const title = item.title.toLowerCase();
    if (item.type==="place" && tokens.every(token=>title.includes(token))) {
      places.push(item);
      continue;
    }
    // Fuzzy services can propose an unrelated street with the same number.
    // Once a complete register match exists it should own the numbered search.
    if (numbered && register.length) continue;
    const words=title.split(/[^a-z0-9]+/);
    if (tokens.some(t=>!words.some(w=>similarTerm(t,w)))) continue;
    alternatives.push({ ...item,suggestion:true });
  }
  const direct = !register[0]?.locality && !register[0]?.stateArea && !register[0]?.council && !numbered && places.some(p=>p.title.toLowerCase()===query.trim().toLowerCase())
    ? [...places,...register] : [...register,...places];
  return (direct.length ? direct : alternatives).slice(0,15);
}

/** Do not deduplicate by coordinates. Units at the same point have distinct identities. */
export function closestAddresses(local: Address[], district: Address[], limit: number) {
  const rows = new Map<string,Address>();
  for (const a of [...local,...district]) rows.set(a.uuid,a);
  return [...rows.values()].sort((a,b)=>(a.distance_meters ?? Infinity)-(b.distance_meters ?? Infinity)).slice(0,limit);
}

/** Keep POI matching independent from the address. The nearest dwelling can
 * be a Vicmap-only point that the G-NAF service has never seen. */
export function includeDistrict(result: ReverseGeocodeResult, district:Address[], radius=300): ReverseGeocodeResult {
  const extra = district.filter(row=>(row.distance_meters ?? Infinity)<=radius);
  if (!extra.length) return result;
  const candidates = result.address ? [result.address,...result.nearby_addresses] : result.nearby_addresses;
  const nearby = closestAddresses(candidates,extra,8);
  const address = nearby[0];
  return {
    ...result,address,nearby_addresses:nearby, match_type:result.place ? "poi_and_address" : "address_only",
    formatted_title:result.place?.name ?? address.full_address,
    formatted_subtitle:result.place ? address.full_address : [address.suburb,address.state,address.postcode].filter(Boolean).join(" "),
  };
}
