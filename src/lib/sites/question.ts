import { STREET_ABBREVS } from "../address-terms";
import { propertyOperation } from "../property-links";
import type { SiteQuery, SiteResults } from "./types";

const words=(text:string)=>text.trim().toLowerCase().replace(/\s+/g," ");

/** Only the street type can be abbreviated. Never use a fuzzy address match
 * or search a wider area just because a name failed to resolve. */
export function registeredStreet(text:string,names:string[]) {
  const parts=words(text).replace(/\.$/,"").split(" ");
  const type=parts.pop()!;
  const forms=STREET_ABBREVS[type]??[type];
  const candidates=forms.map(t=>[...parts,t].join(" ").toUpperCase()).filter(n=>names.includes(n));
  return candidates.length===1 ? candidates[0] : undefined;
}

const parameters=propertyOperation("sites").parameters;
function permitted(name:string,n:number) {
  const schema=parameters.find(p=>p.name===name)?.schema;
  return !!schema && Number.isFinite(n) &&
    (!("minimum" in schema) || n>=Number(schema.minimum)) &&
    (!("maximum" in schema) || n<=Number(schema.maximum)) &&
    (!("exclusiveMinimum" in schema) || n>Number(schema.exclusiveMinimum));
}

type Context={streetNames:string[];heatAvailable?:boolean;planning:SiteResults["planning"];study:boolean;sewerAvailable?:boolean;utilityIndex?:SiteResults["utilityIndex"];drainageIndex?:SiteResults["drainageIndex"];hydroIndex?:SiteResults["hydroIndex"]};
type ParseResult={query:SiteQuery;error?:never}|{error:string;query?:never};

const quantity=String.raw`(\d+(?:\.\d+)?|\.\d+)`;
const minimum="(?:at least|min(?:imum)?(?: of)?|>=|≥)";
const maximum="(?:at most|max(?:imum)?(?: of)?|<=|≤)";
const below="(?:under|less than|below|<)";
// Land and slope are measured to a fraction, so "over 600" and "at least 600" ask for the same lots. The form shows the value as "from" or "to".
const from="(?:"+minimum+"|over|above|(?:more|greater|bigger|larger|steeper) than|>)";
const upTo="(?:"+maximum+"|"+below+"|up to|(?:smaller|flatter) than)";
const land="(?:lot area|land area|lot size|land size|block size|area|land)",squareMetres="m(?:²|2)";
function threshold(subject:string,comparison:string,unit:string) {
  const measure=comparison+String.raw`\s*`+quantity+String.raw`\s*`+unit;
  const after=new RegExp("^"+subject+" (?:(?:is|of) )?"+measure+"$");
  const before=new RegExp("^"+measure+" (?:of )?"+subject+"$");
  return (clause:string)=>after.exec(clause)?.[1]??before.exec(clause)?.[1];
}
const waterDistance=new RegExp("^within "+quantity+" *m of (?:a |an )?(.+)$");
const waterNames:Record<string,string>={
  "water feature":"any","waterway":"mw_waterways","retarding basin":"mw_retarding_basins",
  "wetland/lake":"mw_wetlands_lakes","waterway structure":"mw_waterway_structures",
};
// "Waterway" keeps its Melbourne Water meaning. Don't turn a request for
// a specific feature into a broader, mixed group (e.g. a lake into all wet areas).
const hydroNames:Record<string,string>={
  "hydrant":"hydrants","fire hydrant":"hydrants","water tank":"tanks","mapped water area":"waterbodies",
  "vicmap water area":"waterbodies","vicmap stream":"streams","vicmap drain":"drains",
  "vicmap dam point":"dams","vicmap water pipeline":"pipelines","vicmap connector":"connectors",
  "vicmap hydrant":"hydrants","vicmap water tank":"tanks",
};
const thresholds=[
  ["minLotM2",threshold(land,from,squareMetres)],
  ["maxLotM2",threshold(land,upTo,squareMetres)],
  ["minFrontageM",threshold("frontage",minimum,"m")],
  ["minDepthM",threshold("(?:equivalent )?depth",minimum,"m")],
  ["maxGrade",threshold("(?:slope|grade)",upTo,"%")],
  ["maxCoveragePercent",threshold("(?:building coverage|built)",maximum,"%")],
  ["minRemainingM2",threshold("(?:remaining land|remaining area)",minimum,"m(?:²|2)")],
  ["minCombinedM2",threshold("(?:combined area|adjoining pair)",minimum,"m(?:²|2)")],
  ["minPhotoPercent",threshold("(?:photo overlap|both photos cover)",minimum,"%")],
  ["minGrade",threshold("(?:slope|grade)",from,"%")],
  ["canopyBelow",threshold("(?:lot )?(?:(?:tree )?canopy(?: cover)?)",below,"%")],
  ["blockTreesBelow",threshold("block (?:tree cover|trees|canopy)",below,"%")],
  ["minHeatC",threshold("(?:block heat|surface excess|heat excess)",minimum,"°? *c")],
  ["minStripWidth",threshold("(?:nature )?strip(?: width)?",minimum,"m(?: wide)?")],
] as const;
// "Lots over 600 m²" means their land, but only where the size stands alone. "Sites with 20 m² of remaining land" doesn't.
const sized=new RegExp("^(?:all )?(?:lots|sites|properties|blocks)(?: in mooroolbark)? (?:(?:of|with|that are) )?(?=(?:"+from+"|"+upTo+")"+String.raw`\s*`+quantity+String.raw`\s*`+squareMetres+"(?:,| (?:and|with|where|on|having|have|along) |$))");
const codePattern=new RegExp("^(?:zone |overlay |code )?([a-z][a-z0-9]*)(?: (?:covers? |covering )?"+minimum+String.raw`\s*`+quantity+String.raw`\s*%(?: of (?:the )?(?:site|lot))?)?$`);
const conditions:Record<string,SiteQuery>={
  "corner blocks":{corner:"candidate"},"corner candidate":{corner:"candidate"},"mapped heritage":{heritage:"mapped"},
  "adjoining sites":{minCombinedM2:0},
  "unmapped heat pins":{heatScope:"unmapped"},"multiple heat blocks":{heatScope:"multiple"},
  "partial heat coverage":{heatScope:"partial"},
  "flood planning controls":{flood:"planning"},"flood planning control":{flood:"planning"},
  "flood study overlap":{flood:"study"},"both flood layers":{flood:"both"},
  "lot terrain":{ground:"lot"},"surrounding terrain":{ground:"buffered"},"buffered terrain":{ground:"buffered"},
  "no elevation":{ground:"missing"},"missing elevation":{ground:"missing"},
  "mapped building footprint":{building:"supported"},"unknown building footprint":{building:"unknown"},
  "estimated nature strip":{strip:"estimated"},"no strip estimate":{strip:"missing"},
  "retained after inset":{utilityInset:"retained"},"below inset threshold":{utilityInset:"below"},
  "inset unavailable":{utilityInset:"unavailable"},"power lines":{utilityLayer:"ga_power_lines"},
  "flagged sewer records":{sewerReview:"flagged"},"sewer flags inside":{sewerReview:"inside"},
  "sewer flags outside only":{sewerReview:"outside"},"incomplete sewer records":{sewerReview:"incomplete"},
  "flagged photos":{photoReview:"flagged"},"photo differences":{photoReview:"flagged"},
  "roof photo differences":{photoReview:"roof"},"canopy photo differences":{photoReview:"canopy"},
  "paving photo differences":{photoReview:"paving"},
  "two photo dates":{minPhotoPercent:0},"full photo overlap":{minPhotoPercent:100},
  "multiple catchments":{catchmentSplit:"multiple"},"split catchments":{catchmentSplit:"multiple"},
  "two catchments above 1%":{catchmentSplit:"aboveOne"},
  "multiple addresses":{review:"shared"},"overlapping outlines":{review:"nested"},
};

/** Recognise a conjunction of complete, explicit filters. The text never
 * leaves the browser. Every clause must resolve before the form changes. */
export function parseSiteQuestion(input:string,context:Context):ParseResult {
  const text=words(input).replace(/[?.]$/,"").replace(/\bper ?cent\b/g,"%").replace(/\b(?:sq(?:uare)?\.? ?met(?:re|er)s?|sqm)\b/g,"m²").replace(/\bmet(?:re|er)s?\b/g,"m").replace(/(\d),(?=\d{3}\b)/g,"$1")
    .replace(/^(?:find|show(?: me)?|list|give me|which|what|how many) /,"")
    .replace(sized,"lot size ").replace(/^(?:all )?(?:lots|sites|properties|blocks)(?: in mooroolbark)?(?: |$)/,"")
    .replace(/^(?:on|in|along|with|where|having|have|are) /,"");
  if (!text) return {error:"Add a street, mapped code or measurement with its units."};
  if (/\bor\b/.test(text)) return {error:"All filters must match. Run separate searches for alternatives."};
  const query:SiteQuery={};
  const clauses=text.split(/\s*,\s*(?:and )?| (?:and|with|where|on|having|have|along) /);
  for (const part of clauses) {
    const clause=part.replace(/^(?:a|an|the|in) /,"");
    let filter:SiteQuery|undefined;
    const street=registeredStreet(part,context.streetNames);
    const region=clause.match(/^catchment (\d{4})$/);
    const block=clause.match(/^(?:mesh|heat) block (\d{11})$/);
    const near=clause.match(waterDistance);
    const utility=context.utilityIndex?.options.find(option=>{
      const name=words(option.label.split(" · ")[0]);
      return clause===name || clause===name+(name.endsWith("ch") ? "es" : "s");
    });
    if (street) filter={streetName:street};
    else if (block) filter={heatBlock:block[1]};
    else if (region) filter={catchmentCode:region[1]};
    else if (near && Object.hasOwn(hydroNames,near[2])) {
      const group=hydroNames[near[2]];
      if (!context.hydroIndex?.sources.some(s=>s.layer===group && s.available)) {
        return {error:"This search needs the Vicmap Hydro layer for “"+near[2]+"”."};
      }
      filter={hydroLayer:group,maxHydroDistanceM:Number(near[1])};
    }
    else if (near && Object.hasOwn(waterNames,near[2])) filter={waterLayer:waterNames[near[2]],maxWaterDistanceM:Number(near[1])};
    else if (utility) filter={utilityLayer:utility.layer};
    else if (Object.hasOwn(conditions,clause)) filter=conditions[clause];
    else {
      const code=clause.match(codePattern);
      if (code && context.planning?.options.some(c=>c.code===code[1].toUpperCase())) {
        filter={planningCode:code[1].toUpperCase()};
        if (code[2]!=null) filter.minControlPercent=Number(code[2]);
      } else {
        for (const [name,read] of thresholds) {
          const value=read(clause);
          if (value!=null) { filter={[name]:Number(value)}; break; }
        }
      }
    }
    if (!filter) return {error:"Couldn’t match “"+part+"”. Use a full street, a listed code, land over 600 m², slope under 5%, canopy < 15%, strip ≥ 5 m or photo overlap ≥ 80%."};
    if ((filter.heatScope || filter.heatBlock || filter.minHeatC!=null || filter.blockTreesBelow!=null) && !context.heatAvailable) {
      return {error:"Heat filters need the local neighbourhood heat layer."};
    }
    if (filter.waterLayer || filter.catchmentCode || filter.catchmentSplit) {
      const index=context.drainageIndex;
      if (!index) return {error:"Drainage filters need the local drainage map."};
      if (filter.catchmentCode && !index.catchments.some(c=>c.code===filter?.catchmentCode)) {
        return {error:"Choose a listed drainage catchment code."};
      }
      const layers=index.sources.filter(s=>s.layer!=="mw_drain_catchments");
      if (filter.waterLayer && !(filter.waterLayer==="any" ? layers.every(s=>s.available) :
          layers.some(s=>s.layer===filter?.waterLayer && s.available))) {
        return {error:"Choose an available water layer."};
      }
    }
    if (filter.utilityLayer && !context.utilityIndex?.options.some(o=>o.layer===filter?.utilityLayer)) {
      return {error:"This crossing requires the optional local utility snapshot."};
    }
    if (filter.sewerReview && !context.sewerAvailable) {
      return {error:"Sewer checks require the optional local utility snapshot."};
    }
    if (filter.flood && filter.flood!=="planning" && !context.study) {
      return {error:"This release has no flood study. Flood planning controls are available separately."};
    }
    for (const [name,value] of Object.entries(filter)) {
      if (Object.hasOwn(query,name)) return {error:"Use one condition per filter. Check “"+part+"”."};
      if (typeof value==="number" && !permitted(name,value)) return {error:"Outside the measurement range for “"+part+"”."};
    }
    Object.assign(query,filter);
  }
  if (query.heatScope==="unmapped" && (query.minHeatC!=null || query.blockTreesBelow!=null || query.heatBlock)) {
    return {error:"Unmapped pins have no block readings. Remove the block filters."};
  }
  if ((query.minLotM2!=null && query.maxLotM2!=null && query.minLotM2>query.maxLotM2) ||
      (query.minGrade!=null && query.maxGrade!=null && query.minGrade>query.maxGrade)) {
    return {error:"The minimum must not exceed the maximum."};
  }
  if (query.utilityInset && !query.utilityLayer) return {error:"Choose a line layer, for example “approved easements and retained after inset”."};
  return {query};
}
