import type { DatabaseSync } from "node:sqlite";
import { isSal, type Suburb } from "../suburbs/types";
import crops from "./landscape-crops.json";
import native from "./landscape-native.json";
import artwork from "./artwork.json";

// Illustrations follow the ABS locality, never a display name, street or parcel.
// The original Mooroolbark print doubles as a missing-image fallback.
export const originalLandscape="21755";
type PrintNote={text:string;publisher:string;url:string};
export const printNotes:Readonly<Record<string,PrintNote|undefined>>=crops.notes;

// Only contiguous, published 3:1 prints share a range. A missing ID stays a gap.
const ranges:readonly number[][]=native;
export function hasOriginalLandscape(sal:string) {
  if (sal===originalLandscape || Object.hasOwn(crops.banners,sal)) return true;
  if (!isSal(sal)) return false;
  const code=Number(sal);
  let lo=0,hi=ranges.length;
  while (lo<hi) {
    const mid=(lo+hi)>>>1;
    const [first,last]=ranges[mid];
    if (code<first) hi=mid;
    else if (code>last) lo=mid+1;
    else return true;
  }
  return false;
}
export const landscapePath=(scene:string)=>scene===originalLandscape
  ? "/addr/community/neighbourhood.webp" : "/addr/community/landscapes/"+scene+".webp";

// File paths stay stable for import and restore. Only the national batch lives
// off-site. The first prints and the outage fallback ship with every checkout.
export function landscapeSrc(scene:string) {
  const path=landscapePath(scene);
  if (process.env.NEXT_PUBLIC_ADDR_LOCAL_ART==="1" || !isSal(scene)
    || scene===originalLandscape || Object.hasOwn(crops.banners,scene)) return path;
  return hasOriginalLandscape(scene) ? artwork.origin+path : landscapePath(originalLandscape);
}

// A few editorial choices for landmarks and city centres.
const localScenes:Readonly<Record<string,string>>={
  "13730":"NSW", // Sydney
  "22104":"VIC", // Port Campbell
  "33066":"QLD", // Whitsundays
  "50522":"harbour", // Fremantle
  "51344":"WA",  // Shark Bay
  "60133":"TAS", // Cradle Mountain
  "70140":"NT",  // Kakadu
  "80108":"ACT", // Parkes
};

// The coast measure includes tidal rivers and sheltered harbours. These
// approximate windows steer the illustration only, never a location match.
function waterfront({lat,lon}:Suburb) {
  if (lat>-33.90 && lat<-33.78 && lon>151 && lon<151.263) return lon>151.165 ? "10166" : "riverfront"; // Sydney
  if (lat>-27.57 && lat<-27.37 && lon>152.90 && lon<153.13) return "riverfront"; // Brisbane
  if (lat>-32.06 && lat<-31.89 && lon>115.77 && lon<116) return "riverfront"; // Perth
  if (lat>-42.93 && lat<-42.78 && lon>147.24 && lon<147.42) return "harbour"; // Hobart
}

// The imported character is mostly based on amenities. It can describe even
// a low-rise suburb as "urban-skyline". Read the physical signals only for
// places sharing a print. They stay on the server, out of the post's trail.
const signals=
  "SELECT json_extract(evidence,'$.amenities.distToCoastKm') AS coast,"+
  " json_extract(evidence,'$.amenities.nearestTrainKm') AS rail,"+
  " json_extract(evidence,'$.hazards.permanentWaterSharePct') AS water,"+
  " json_extract(evidence,'$.census.pct_flat_apartment') AS flats,"+
  " json_extract(evidence,'$.elevation.elevationMaxM')-json_extract(evidence,'$.elevation.elevationMinM') AS relief"+
  " FROM profile WHERE sal=? AND json_valid(evidence)";

export function suburbLandscape(db:DatabaseSync,s:Suburb):string {
  const {salCode,character,zone}=s;
  if (hasOriginalLandscape(salCode)) return salCode;
  if (Object.hasOwn(localScenes,salCode)) return localScenes[salCode];
  const row=db.prepare(signals).get(salCode);
  const coast=row?.coast==null ? undefined : Number(row.coast);
  const flats=Number(row?.flats??0);
  const relief=Number(row?.relief??0);
  const water=Number(row?.water??0);
  const residents=s.population??0;
  const density=s.areaKm2>0 ? residents/s.areaKm2 : 0;
  const elevation=s.elevationM??0;
  const tropical=s.lat>-24;
  const pick=(...scenes:string[])=>scenes[Number(salCode)%scenes.length];

  if (coast!=null && coast>280 && s.lat>-33) return "inland";
  if (zone==="water") return "wetlands";
  if (character==="coastal-beach" || (coast!=null && coast<1.5)) {
    const sheltered=waterfront(s);
    if (sheltered) {
      if (water>=1 || flats>=60 || (coast!=null && coast<0.6)) return sheltered;
      // Away from the water, use the streetscape rules below.
    } else {
      if (zone==="centre_mixed" || (character==="urban-skyline" && flats>=75 && !zone)) {
        return tropical ? "jetty" : "harbour";
      }
      return tropical || s.state==="WA" ? "sand" : "surf";
    }
  }

  const town=residents>=1000 && (density>=500 || residents>=8000);
  if (town) {
    if (zone==="industrial") return "22757";
    if (flats>=70) return pick("skyline","22757");
    if (density>=4000 || character==="inner-terraces" && flats>=30) return "10906";
    if (water>=1) return pick("reserve","22174","22685");
    if (zone==="centre_mixed") return "20682";
    if (relief>200) return pick("21354","20774",originalLandscape);
    if (character==="parkland" || zone==="open_space") return pick("22174","22176","21706");
    if (row?.rail!=null && Number(row.rail)<1) return pick("21165","20682","21706");
    if (relief>90) return pick("22627",originalLandscape,"20774","canopy");
    return pick(originalLandscape,"21706","22176","22627","21354","22174");
  }

  if (tropical && elevation<130) return pick("wetlands","river","reserve");
  if (elevation>850 || relief>=500) return pick("highlands","20774","creek");
  if (zone==="conservation" || (character==="bushland" && relief>200)) return pick("creek","gums","20774");
  if (zone==="rural" || character==="bushland" || (s.areaKm2>80 && density<10)) {
    if (s.lat>-32 || s.lon<134) return pick("inland","river","gums");
    return pick("20774","river","SA","orchard");
  }
  return pick(originalLandscape,"22174","22176","21706","22685");
}
