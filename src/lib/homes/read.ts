import { readFileSync,statSync } from "node:fs";
import path from "node:path";
import { addressByKey } from "../address-details";
import { propertyContext,registerContext } from "../explorer/property";
import { districtFile } from "../mooroolbark";
import { effectiveContext } from "../records/effective";
import { localRegisterFile } from "../register-files";
import { evaluate } from "../scenarios/packet";
import { sunPosition } from "../scenarios/simulate";
import { prepare } from "../scenarios/study";
import { suburbBySlug,suburbForAddress,words } from "../suburbs/database";
import { locationPath } from "../suburbs/types";
import { checkClaims } from "./claims";
import { coming,photoName,readFeed,sameAddress,todayInAustralia,type Feed } from "./listing";
import { sunHours,type Home,type HomeDetail,type HomeList,type Listing,type Place,type Season,type SunHours } from "./types";

/** Listings live beside addr's other local data and never in the repository. */
export function listingsFile() {
  return path.resolve(/*turbopackIgnore: true*/ process.env.ADDR_LISTINGS_FILE || "data/listings/homes.json");
}

let kept:{key:string;feed:Feed;list?:HomeList;details:Map<string,{at:number;work:Promise<HomeDetail|null>}>}|undefined;
/** A correction accepted in Fieldwork changes no file here, so a home is worked out again after this long. */
const KEEP=10*60_000;
/** Readings come from these, so a register that was replaced, or missing for a moment, has its homes read again. */
const registers=()=>[localRegisterFile(),districtFile].map(file=>statSync(file,{throwIfNoEntry:false})?.mtimeMs).join("/");
const absent:Feed={homes:[],problems:[],reason:"None have been added."};

function current() {
  const file=listingsFile(),today=todayInAustralia();
  try {
    const {mtimeMs,size}=statSync(file),key=[file,mtimeMs,size,today,registers()].join("/");
    if (kept?.key!==key) kept={key,feed:size>20_000_000 ? {...absent,reason:"The listings file is too large."} : readFeed(readFileSync(file,"utf8"),today),details:new Map()};
  } catch {
    kept={key:"",feed:absent,details:new Map()};
  }
  return kept;
}

/** The address a listing names, but only when it's plainly the same one. */
function linked(home:Listing) {
  if (!home.property) return;
  try {
    const found=addressByKey(home.property);
    if (!("error" in found) && sameAddress(home,found.address.full_address)) return found;
  } catch {
    // addr can run without its property register. The listing still shows.
  }
}

function place(home:Listing,uuid?:string):Place|undefined {
  try {
    const s=(uuid && suburbForAddress(uuid)) || suburbBySlug(home.state,words(home.suburb).replaceAll(" ","-"));
    return {name:s.name,state:s.state,sal:s.salCode,path:locationPath(s)};
  } catch {
    // The suburb records are a separate install.
  }
}

function open(listing:Listing):Home {
  const home={...listing},found=linked(listing);
  delete home.until;
  if (!found) return {...home,property:undefined,place:place(listing)};
  const {address,district}=found;
  let reading:Home["reading"];
  try {
    const {data:{metrics,items,pinCount},planning}=registerContext(address,district);
    const lots=items.filter(i=>i.kind==="lot");
    reading={lotM2:metrics.lot ?? (lots.length===1 ? lots[0].area : undefined) ?? null,slope:metrics.grade??null,floodPercent:planning ? planning.percent : null,...(pinCount>1 && {sharedBy:pinCount})};
  } catch {
    // The register is being replaced. Every reading stays unknown until it's back.
  }
  return {...home,at:{lat:address.lat,lon:address.lon},place:place(listing,address.uuid),reading};
}

export function homeCount() { return current().feed.homes.length; }

export function homesForSale():HomeList {
  const now=current(),{homes,source,reason}=now.feed;
  const list=now.list??={homes:homes.map(open),source,reason};
  // The readings are kept, and an open time leaves as soon as it ends.
  const left=list.homes.map(home=>{const opens=coming(home);return opens.length===home.opens.length ? home : {...home,opens};});
  return left.every((home,i)=>home===list.homes[i]) ? list : {...list,homes:left};
}

async function sunFor(home:Home,signal:AbortSignal):Promise<Pick<HomeDetail,"sun"|"sunIssue"|"canopy">> {
  const none=(sunIssue:string)=>({sunIssue,canopy:null});
  if (!home.property) return none("This home isn’t linked to an address that addr has measured.");
  const found=addressByKey(home.property);
  if ("error" in found) return none("addr has no record of this address.");
  // The report and Sun and shade read a home with its accepted corrections, so the same home here has to as well.
  const context=await effectiveContext(await propertyContext(found.address,signal,found.district),signal),canopy=context.data.metrics.canopy??null;
  const source=prepare(context),issue=source.unavailable??source.screenIssue;
  if (issue) return {canopy,sunIssue:issue};
  const sun:SunHours={summer:[],winter:[]};
  for (const season of ["summer","winter"] as Season[]) for (const hour of sunHours) {
    if (sunPosition(found.address,season,hour).altitude<=0) { sun[season].push(0);continue; }
    const {result,unavailable}=evaluate(source,{scenario:"heat",season,hour,trees:true});
    if (result?.scenario!=="heat") return {canopy,sunIssue:unavailable??"The sun couldn’t be worked out here."};
    sun[season].push(Math.round(100-result.shadePercent));
  }
  return {sun,canopy};
}

/** One home with everything addr can say about it. The sun takes a moment, so each answer is kept for a while. */
export async function homeDetail(id:string):Promise<HomeDetail|null> {
  const {homes,source}=homesForSale(),{details}=kept!,home=homes.find(h=>h.id===id);
  if (!home || !source) return null;
  const had=details.get(id);
  let work=had && Date.now()-had.at<KEEP ? had.work : undefined;
  if (!work) {
    work=sunFor(home,AbortSignal.timeout(60_000)).catch(()=>{
      details.delete(id);
      return {sunIssue:"The sun couldn’t be worked out just now.",canopy:null};
    }).then(light=>({home,source,...light,checks:checkClaims(home,{...(home.reading??{lotM2:null,slope:null,floodPercent:null}),...light})}));
    details.set(id,{at:Date.now(),work});
  }
  const detail=await work;
  return detail && {...detail,home};
}

const kinds:Record<string,string>={webp:"image/webp",jpg:"image/jpeg",jpeg:"image/jpeg",png:"image/png",avif:"image/avif"};
/** Only a photo that a home on show names, from the folder beside the listings file. */
export function homePhoto(file:string) {
  if (!photoName.test(file) || !current().feed.homes.some(h=>h.photos.some(p=>p.file===file))) return null;
  try { return {type:kinds[file.split(".").pop()!],bytes:readFileSync(path.join(path.dirname(listingsFile()),"photos",file))}; }
  catch { return null; }
}
