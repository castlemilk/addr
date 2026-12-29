import type { PlainMessage } from "@bufbuild/protobuf";
import type { MultiPolygon, Polygon } from "geojson";
import type * as API from "../../gen/property/v1/suburbs_pb";
import type { Page } from "../../gen/property/v1/evidence_pb";
import type { Json } from "../sites/types";

export type Suburb = Json<PlainMessage<API.SuburbSummary>>;
export type Release = PlainMessage<API.SuburbRelease>;
export type Address = Json<PlainMessage<API.SuburbAddress>>;
export type Shape = MultiPolygon | Polygon;
export type Boundary = {release:Release; salCode:string; geometry:Shape; bounds:number[]; preview:boolean; note:string};
export type Results = {release:Release; results:Suburb[]; page:Json<PlainMessage<Page>>; measure:string; measured:number};
export type CouncilMatch = {name:string; state:string; suburbs:number; path:string; code:string; exact:boolean};
/** Suburbs spelt almost like a search, and councils with that name. */
export type Near = {suburbs:Suburb[]; councils:CouncilMatch[]};
export type Properties = Omit<Results,"results"|"measure"|"measured"> & {
  suburb:Suburb; results:Address[]; streets:{name:string; addresses:number}[];
  nearby?:{radiusM:number;sites:number;metrics:Profile['benchmarks']}|null;
  selected?:Address|null; selectedLot?:Shape|null; note:string;
};
export type Comparison = {release:Release; results:Suburb[]; samePeriod:boolean; notes:string[]};
type Counts = Record<string,number|null>;
export type Profile = {
  release:Release; suburb:Suburb; notes:string[]; similar:Suburb[]; neighbours:Suburb[];
  market:Json<PlainMessage<API.SuburbMarketObservation>>[];
  amenities:Counts; connectivity:{score?:number; tech?:string}|null;
  census:Counts & {fetched_at:string};
  council:{displayName:string; website?:string; share:number; lga:string; kind?:string; stateCode?:string}|null;
  elevation:Counts; hazards:{floodSource?:string; bushfireSource?:string; waterObservedSharePct?:number; permanentWaterSharePct?:number};
  planning:{nswFsrMedian?:number; nswHeightMedianM?:number; nswMinLotMedianM2?:number;
    heritageItemCount?:number; zoneSharesPct?:Counts; heritageSharePct?:number; planningInstruments?:string[]; zoningSource?:string; heritageSource?:string}|null;
  heat:Counts|null; listings:{snapshot_date:string; observed_listings:number}|null;
  benchmarks:Record<string,{median:number|null; count:number}>|null;
};
export type Sale = PlainMessage<API.ComparableSale>;
export type Comparables = {release:Release; uuid:string; suburb:Suburb; results:Sale[]; method:string; reasons:string[]};
export type Valuation = {available:boolean; lowAud?:number|null; highAud?:number|null; evidence:Comparables;
  validation?:{asOf:string; heldOut:number; tested:number; coverage:number; medianError:number|null; intervalCoverage:number|null}|null;
  confidence:string; note:string};
export type Search = PlainMessage<API.SearchSuburbsRequest>;
export type PropertySearch = PlainMessage<API.ListSuburbPropertiesRequest>;
export const states = ["NSW","VIC","QLD","SA","WA","TAS","NT","ACT"] as const;
export const stateNames:Record<(typeof states)[number],string>={
  NSW:"New South Wales",VIC:"Victoria",QLD:"Queensland",SA:"South Australia",WA:"Western Australia",
  TAS:"Tasmania",NT:"Northern Territory",ACT:"Australian Capital Territory",
};
export function stateCode(query:string) {
  const key=query.trim().toLowerCase();
  return states.find(s=>s.toLowerCase()===key || stateNames[s].toLowerCase()===key);
}

const regions:Record<string,number[]>={
  AU:[112,-44,154,-10], NSW:[140.9,-37.6,153.7,-28.1],VIC:[140.9,-39.2,150.1,-34],
  QLD:[138,-29.2,153.8,-10],NT:[129,-26,138,-10.9],SA:[129,-38.2,141,-26],
  WA:[112.8,-35.3,129,-13.5],TAS:[143.5,-43.8,148.6,-39.4],ACT:[148.7,-35.95,149.45,-35.1],
};
export function regionBounds(state:string) {
  return Object.hasOwn(regions,state) ? regions[state] : regions.AU;
}
export const measures = {
  population:"Population", income:"Household income", rent:"Weekly rent", price:"House median",
  growth:"Annual price change", amenities:"Amenity score", elevation:"Median elevation",
  flood:"Flood planning area", bushfire:"Bushfire-prone area", planning:"Zoning coverage", properties:"Installed addresses",
} as const;
/** What the public map can colour by. The rest is confirmed for Victoria alone, or counts private records. */
export const publicMeasures = ["population","income","rent","price","growth","amenities","elevation"] as const;
export type Measure = keyof typeof measures;
export const field = {
  population:"population", income:"medianIncome", rent:"medianRent", price:"price", growth:"growth",
  amenities:"amenityScore", elevation:"elevationM", flood:"floodPercent", bushfire:"bushfirePercent",
  planning:"planningCoverage", properties:"addresses",
} as const;
export const isSal = (sal:string)=>/^[1-8]\d{4}$/.test(sal);
export const isVersion = (version:string)=>/^[a-f0-9]{64}$/.test(version);
/** A suburb's page by its ABS code, for a saved place or a picture that knows no more than that. It leads to the page's own address. */
export const codePath = (sal:string)=>"/suburbs/"+states[Number(sal[0])-1].toLowerCase()+"/"+sal;
export const locationPath = (s:Pick<Suburb,"state"|"slug">)=>"/suburbs/"+s.state.toLowerCase()+"/"+s.slug;
export type MapRow = [sal:string,name:string,slug:string,value:number|null,lon:number,lat:number];
export type MapPart = [sal:string, rings:number[][]][];
export type Point = [uuid:string,lon:number,lat:number,count:number,label:string];
export type ParcelOutline = {key:string;uuid:string;label:string;count:number;geometry:Shape};
export type ParcelLayer = {outlines:ParcelOutline[];limited:boolean};
export type PinLayer = {pins:Point[]; total:number; limited:boolean};
