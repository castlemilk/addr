import { readFile } from "node:fs/promises";
import path from "node:path";
import { verifiedLayer } from "../design/local-layer";
import { EvidenceError } from "../explorer/evidence-error";
import { districtFile } from "../mooroolbark";
import type { HeatBlock, HeatIndex, HeatReading, SiteHeat, SiteRecordJson } from "./types";

type Area = string | null;
type Archive = {
  schema:number;
  inputs:Record<string,string>;
  blockSource:NonNullable<HeatIndex["blockSource"]>;
  suburbSource:NonNullable<HeatIndex["suburbSource"]>;
  blocks:HeatBlock[];
  suburbs:HeatReading[];
  pins:Record<string,[Area,Area]>;
  shares:Record<string,[string,number][]>;
};

const folder=path.join(process.cwd(),"data/observations/mooroolbark/heat");
const note="Urban land surface difference from a native vegetation baseline. The block and suburb describe the address pin’s surroundings. Lot shares are separate. The layer cannot give air temperature, current conditions or cooling at a house.";
const study="https://www.planning.vic.gov.au";
function metadata(data:Archive,version:string):HeatIndex {
  return {
    version,year:2018,blockSource:data.blockSource,suburbSource:data.suburbSource,
    url:study+"/guides-and-resources/Data-spatial-and-insights/cooling-and-greening-melbourne-map",
    credit:"Cooling and Greening Melbourne © State of Victoria, Department of Transport and Planning. District extract and site joins by addr.",
    blockLicence:"https://creativecommons.org/licenses/by/4.0/",note,
    timing:"The published layer is labelled 2018. The research report identifies summer 2017–18 and the field dictionary lists 2015–16. Exact capture dates are unresolved.",
    studyUrl:study+"/__data/assets/pdf_file/0032/655826/UHI-and-HVI2018_Report_v1.pdf",
    dictionaryUrl:study+"/__data/assets/pdf_file/0016/630124/data-dictionary-vegetation-and-heat-mapping-metro-melbourne.pdf",
  };
}

const status=(key:Area)=>key===null ? "outside" : key==="boundary" ? "boundary" : "mapped";
function index(rows:HeatReading[],count:number) {
  const byCode=new Map(rows.map(v=>[v.code,v]));
  if (!count || byCode.size!==count || rows.length!==count) throw Error("Invalid heat records");
  for (const row of rows) {
    if (!row.code || !Number.isFinite(row.excessC) || [row.vegetationPercent,row.treePercent,row.grassPercent,
        row.shrubPercent,row.smallTreePercent,row.mediumTreePercent,row.largeTreePercent]
        .some(x=>!Number.isFinite(x) || x<0 || x>100)) throw Error("Invalid heat reading");
  }
  return byCode;
}

const archive=verifiedLayer(raw=>{
  const data:Archive=JSON.parse(raw.toString());
  if (data.schema!==1 || data.blockSource.layer!==55 || data.suburbSource.layer!==54 ||
      !data.blocks.every(b=>b.rings.length && b.values)) throw Error("Unexpected heat archive");
  const blocks=index(data.blocks.map(b=>b.values!),data.blockSource.count);
  const suburbs=index(data.suburbs,data.suburbSource.count);
  for (const [a,b] of Object.values(data.pins)) {
    if ((status(a)==="mapped" && !blocks.has(a!)) || (status(b)==="mapped" && !suburbs.has(b!))) {
      throw Error("Unlinked heat address");
    }
  }
  const footprints=new Map<string,Pick<SiteHeat,"shares"|"coveragePercent">>();
  for (const [key,parts] of Object.entries(data.shares)) {
    let coveragePercent=0;
    const shares=parts.map(([code,percent])=>{
      const block=blocks.get(code);
      if (!block || !Number.isFinite(percent) || percent<=0) throw Error("Invalid heat overlap");
      coveragePercent+=percent;
      return {block,percent};
    });
    if (coveragePercent>100.000001) throw Error("Overlapping heat blocks");
    // Remove only floating point noise near full coverage. Even a very
    // small positive share of a second block counts as an intersection.
    if (Math.abs(coveragePercent-100)<1e-8) coveragePercent=100;
    footprints.set(key,{coveragePercent,shares});
  }
  function at(site:SiteRecordJson,addressId:number):SiteHeat {
    const pair=data.pins[addressId],lot=footprints.get(site.key);
    if (!pair || !lot) throw new EvidenceError(422,"The heat layer and registered sites no longer match.");
    const [block,suburb]=pair;
    return {...lot,addressId,pinStatus:status(block),block:block ? blocks.get(block) : undefined,
      suburbStatus:status(suburb),suburb:suburb ? suburbs.get(suburb) : undefined};
  }
  return {at,data,blocks};
});

// Both site releases use the same address and outline inputs. A changed
// register or a missing optional layer must never supply a stale reading.
export async function readHeat(files:Record<string,string>,required:boolean,version?:string) {
  try {
    const sha=(await readFile(path.join(folder,"heat.sha256"),"utf8")).trim();
    const loaded=/^[a-f0-9]{64}$/.test(sha) && await archive(path.join(folder,"heat.json"),sha);
    if (loaded && [districtFile,path.join(path.dirname(districtFile),"explore.sqlite")].every(file=>{
      const key=path.relative(process.cwd(),file);
      return !!files[key] && loaded.data.inputs[key]===files[key];
    })) {
      const info=metadata(loaded.data,sha.slice(0,24));
      if (!version || version===info.version) return {...loaded,info};
    }
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code!=="ENOENT") console.error("Cannot read the neighbourhood heat layer",error);
  }
  if (version) throw new EvidenceError(422,"The neighbourhood heat layer changed or is unavailable. Reload the district.");
  if (required) throw new EvidenceError(422,"The neighbourhood heat layer is unavailable. Clear the heat filters to see other sites.");
}
