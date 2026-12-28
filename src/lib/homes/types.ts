import type { ClaimCheck } from "./claims";

export type Source={name:string;licence:string;link?:string;asOf:string;showUntil:string};
export type Photo={file:string;alt:string};
export type Opening={date:string;from:string;to:string};
/** One home as the listings file gives it, after checking. */
export type Listing={
  id:string;street:string;suburb:string;state:string;postcode:string;property?:string;
  kind:string;price:string;low?:number;high?:number;beds?:number;baths?:number;cars?:number;landM2?:number;
  status:"for-sale"|"under-offer";text:string;photos:Photo[];opens:Opening[];agent:{name:string;link?:string};until?:string;
};
export type Place={name:string;state:string;sal:string;path:string};
/** What addr itself measured. A missing reading is null, never zero. `sharedBy` is how many addresses the lot serves, when that's more than one. */
export type Reading={lotM2:number|null;slope:number|null;floodPercent:number|null;sharedBy?:number};
export type Season="summer"|"winter";
export const sunHours=[6,7,8,9,10,11,12,13,14,15,16,17,18,19,20];
/** The share of open ground in direct sun at each of `sunHours`, trees counted. */
export type SunHours=Record<Season,number[]>;

export type Home=Omit<Listing,"until"> & {at?:{lat:number;lon:number};place?:Place;reading?:Reading};
export type HomeDetail={home:Home;sun?:SunHours;canopy:number|null;sunIssue?:string;checks:ClaimCheck[];source:Source};
export type HomeList={homes:Home[];source?:Source;reason?:string};
