import { measures,ZONE } from "./lenses";

/** What was used, who made it, and the licence. The same maker is named once in a list. */
export type Credit={who:string;what?:string;licence?:string;url?:string};
/** Which publisher's map a council's suburbs were read from, for the kinds that differ by state. */
export type Found=Partial<Record<Kind,string[]>>;
export type Kind="zoning"|"heritage"|"flood"|"bushfire"|"price";

const by4="CC BY 4.0",by3="CC BY 3.0 AU";
export const licences:Record<string,string>={"CC BY 4.0":"https://creativecommons.org/licenses/by/4.0/","CC BY 3.0 AU":"https://creativecommons.org/licenses/by/3.0/au/","ODbL":"https://opendatacommons.org/licenses/odbl/1-0/"};

const abs={who:"Australian Bureau of Statistics",licence:by4,url:"https://www.abs.gov.au/census/find-census-data/datapacks"},ga={who:"© Commonwealth of Australia (Geoscience Australia)",licence:by4,url:"https://www.ga.gov.au/"};
const vic={who:"© State of Victoria (Department of Transport and Planning)",licence:by4,url:"https://discover.data.vic.gov.au/"},nsw={who:"NSW Department of Planning, Environmental Planning Instruments",licence:"CC BY"};
const sa={who:"Government of South Australia (PlanSA), Planning and Design Code",licence:by3},tas={who:"theLIST © State of Tasmania",licence:by3},act={who:"ACT Government",licence:by4};
/** Every source in the words its licence asks for. After the first block, the keys are how the suburb release names a map. */
const known:Record<string,Credit>={
  census:{...abs,what:"2021 Census"},seifa:{...abs,what:"SEIFA 2021"},areas:{...abs,what:"suburb and council boundaries"},
  osm:{who:"© OpenStreetMap contributors",licence:"ODbL",url:"https://www.openstreetmap.org/copyright"},
  acara:{who:"Source: ACARA, © Australian Curriculum, Assessment and Reporting Authority",url:"https://www.acara.edu.au/"},
  health:{...ga,what:"National HealthDirect Health Facilities"},ground:{...ga,what:"1 second smoothed elevation model"},

  vic_plan_zone:{...vic,what:"Vicmap Planning zones"},nsw_epi_land_zoning:{...nsw,what:"Land Zoning"},sa_pd_code_zones:{...sa,what:"zones"},tas_tps_zones:{...tas,what:"Tasmanian Planning Scheme Zones"},
  tas_kingborough_ips_2015:{...tas,what:"Kingborough Interim Planning Scheme 2015 Zones"},act_territory_plan_zones:{...act,what:"Territory Plan Land Use Zones"},

  vic_plan_overlay_ho:{...vic,what:"Vicmap Planning Heritage Overlay"},nsw_epi_heritage:{...nsw,what:"Heritage"},sa_pd_code_heritage_overlays:{...sa,what:"heritage and character overlays"},
  tas_tps_local_historic_heritage_code:{...tas,what:"Local Historic Heritage Code"},act_heritage_register:{...act,what:"ACT Heritage Register"},
  qld_heritage_register:{who:"Queensland Government",what:"Queensland Heritage Register boundaries",licence:by4},

  "Vicmap Planning LSIO, FO and SBO":{...vic,what:"Vicmap Planning flood overlays"},"NSW EPI Flood · lodged maps only":{...nsw,what:"Flood",licence:by4},"PlanSA Code flood overlays":{...sa,what:"flooding overlays"},
  "Tasmanian Planning Scheme flood-prone areas":{...tas,what:"Tasmanian Planning Commission’s flood-prone areas"},"ACT modelled 1% AEP extent":{...act,what:"ACT Flood Extent Model (1% AEP)"},

  "Victorian Designated Bushfire Prone Area":{...vic,what:"Designated Bushfire Prone Area"},"NSW RFS Bush Fire Prone Land":{who:"NSW Rural Fire Service",what:"Bush Fire Prone Land",licence:by4},
  "Queensland Fire Department Bushfire Prone Area":{who:"Queensland Fire Department",what:"Bushfire Prone Area",licence:by4},"PlanSA Code bushfire overlays":{...sa,what:"bushfire overlays"},
  "WA DFES OBRM-026":{who:"Office of Bushfire Risk Management WA",what:"Bush Fire Prone Areas (OBRM-026)",licence:by4},
  "Tasmanian Planning Scheme bushfire-prone areas":{...tas,what:"Tasmanian Planning Commission’s bushfire-prone areas"},"ACT Bush Fire Prone Area 2026":{...act,what:"Bushfire Prone Area 2026"},

  vg_vic:{who:"© State of Victoria (Valuer-General Victoria)",what:"annual house medians",licence:by4,url:"https://www.land.vic.gov.au/valuations/resources-and-reports/property-sales-data"},
  vg_sa:{who:"South Australian Valuer-General",what:"metropolitan quarterly house medians",licence:"CC BY",url:"https://data.sa.gov.au/data/dataset/metro-median-house-sales"},
};

const fixed:Record<string,string[]>={decile:["seifa"],density:["census","areas"],supermarkets:["osm"],pubs:["osm"],parks:["osm"],shop_km:["osm"],train_km:["osm"],gps:["health"],hospital_km:["health"],school_km:["acara"],low:["ground"],elevation:["ground"]};
export const kindOf=(id:string):Kind|undefined=>id===ZONE || id.startsWith("land_") ? "zoning" : id==="price" || id==="growth" ? "price" : id==="flood" || id==="bushfire" || id==="heritage" ? id : undefined;

/** Who published the figures in one part of the page: `ids` are its measures, or `people` for the counts and `areas` for the outlines. */
export function creditsFor(ids:string[],found:Found[]):Credit[] {
  const keys=ids.flatMap(id=>{
    const kind=kindOf(id);
    if (kind) return found.flatMap(f=>f[kind] ?? []);
    return id==="people" ? ["census"] : id==="areas" ? ["areas"] : fixed[id] ?? (measures.has(id) ? ["census"] : []);
  });
  const list=new Map<string,Credit>();
  for (const key of new Set(keys)) {
    // A map this list doesn't know yet is still named, as the release names it.
    const credit=known[key] ?? {who:key},same=list.get(credit.who+credit.licence);
    list.set(credit.who+credit.licence,same ? {...same,what:same.what+", "+credit.what} : credit);
  }
  return [...list.values()].map(credit=>({...credit,what:credit.what?.replace(/, ([^,]*)$/," and $1")}));
}
export const inWords=({who,what,licence}:Credit)=>who+(what ? ": "+what : "")+(licence ? ", "+licence : "");
/** What a council reads as when nobody has a figure for any of its suburbs. */
export const nothing=(id:string)=>({zoning:"addr doesn’t have planning zones for this council yet.",heritage:"addr doesn’t have a heritage map for this council yet.",
  flood:"addr doesn’t have a flood map for this council yet. That doesn’t mean it can’t flood.",bushfire:"addr doesn’t have a bushfire map for this council yet. That doesn’t mean there’s no risk.",
  price:"addr doesn’t have house prices for this council yet."})[kindOf(id) as Kind] ?? "The source doesn’t publish this for places this small.";
