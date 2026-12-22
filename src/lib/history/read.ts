import { createHash } from "node:crypto";
import { readFile, readdir } from "node:fs/promises";
import path from "node:path";
import type { SceneModelSnapshot } from "../scene-types";
import { registration } from "../studio-site";
import { lotFrame, measure, type compare, type Subject, type View } from "./measure";
import { unavailable, type HistoryPacket, type SiteFrame } from "./types";

const digest=(bytes:Uint8Array|string)=>createHash("sha256").update(bytes).digest("hex");
const sha=/^[0-9a-f]{64}$/;
const text=(value:unknown)=>typeof value==="string" && value.trim().length>0;
const measurement=(value?:number)=>value==null || (Number.isFinite(value) && value>0);
const stackId=/^[0-9a-f]{16}$/;
const supported="local-phase-correlation-v1";

type Entry={
  status:string;index:number;date:string;acquisition_id:string;pixel_sha256:string;
  attribution:string;resolution_m?:number;accuracy_m?:number;
  registration?:{method:string;accepted:boolean;holdout_residual_px:number;windows_accepted:number;coverage:number};
};
type Report={
  stack_id:string;status:string;scene_id:string;source_image_sha256:string;image_width:number;image_height:number;
  method:string;captures:Entry[];assets:Record<string,{path:string;sha256:string}>;
};

function eligible(c:Entry) {
  const quality=c?.registration;
  return c?.status==="accepted" && Number.isInteger(c.index) && c.index>=0 && c.index<100 &&
    /^\d{4}-\d{2}-\d{2}$/.test(c.date) && Number.isFinite(Date.parse(c.date)) &&
    new Date(c.date).toISOString().slice(0,10)===c.date && text(c.attribution) && text(c.acquisition_id) &&
    measurement(c.resolution_m) && measurement(c.accuracy_m) && sha.test(c.pixel_sha256) &&
    quality?.accepted===true && quality.method===supported && Number.isInteger(quality.windows_accepted) &&
    quality.windows_accepted>=6 && Number.isFinite(quality.coverage) && quality.coverage>=.35 && quality.coverage<=1 &&
    Number.isFinite(quality.holdout_residual_px) && quality.holdout_residual_px>=0 && quality.holdout_residual_px<=2;
}

// Use the widest supported interval within one report. Never combine
// unrelated grids, undated saved photos, or repeated archive publications.
export function selectDates(entries:Entry[]) {
  const accepted=entries.filter(eligible).sort((a,b)=>a.date.localeCompare(b.date));
  const first=accepted[0];
  const last=accepted.findLast(c=>c.date!==first.date && c.acquisition_id!==first.acquisition_id &&
    c.pixel_sha256!==first.pixel_sha256 && c.index!==first.index);
  return first && last ? [first,last] as const : undefined;
}

function place(photo:SceneModelSnapshot,report:Report):SiteFrame|undefined {
  if (photo.id!==report.scene_id || photo.image_sha256!==report.source_image_sha256 ||
    photo.image_width!==report.image_width || photo.image_height!==report.image_height ||
    ![report.image_width,report.image_height].every(d=>Number.isInteger(d) && d>0 && d<=4096)) return;
  const {lat,lon}=photo.centroid;
  const [[x,a],[b,y],[west,north]]=photo.pixel_to_meters;
  if (![lat,lon,x,y,west,north].every(Number.isFinite) || Math.abs(lat)>=90 || Math.abs(lon)>180 ||
      a!==0 || b!==0 || x<.02 || Math.abs(x+y)>1e-6) return;
  return {width:photo.image_width,height:photo.image_height,west,north,step:x,scale:1};
}

async function verified(folder:string,r:Report,name:string) {
  const asset=r.assets[name];
  if (asset?.path!==name || !sha.test(asset.sha256)) return;
  const bytes=await readFile(path.join(folder,name));
  if (digest(bytes)!==asset.sha256) return;
  return {bytes,hash:asset.sha256};
}

async function decode(bytes:Buffer,r:Report,mask:boolean) {
  const sharp=(await import("sharp")).default;
  const png=sharp(bytes,{limitInputPixels:4096**2});
  const metadata=await png.metadata();
  if (metadata.format!=="png" || metadata.hasAlpha || metadata.depth!=="uchar" ||
    metadata.width!==r.image_width || metadata.height!==r.image_height) return;
  const {info,data}=await (mask ? png.greyscale() : png.toColourspace("srgb")).raw().toBuffer({resolveWithObject:true});
  if (info.channels!==(mask ? 1 : 3)) return;
  if (mask && (data.some(v=>v!==0 && v!==255) || !data.includes(255))) return;
  return data;
}

async function capture(folder:string,r:Report,c:Entry) {
  const [photo,coverage]=await Promise.all([
    verified(folder,r,"aligned-"+c.index+".png"),verified(folder,r,"valid-"+c.index+".png")]);
  if (!photo || !coverage) return;
  const [rgb,valid]=await Promise.all([decode(photo.bytes,r,false),decode(coverage.bytes,r,true)]);
  if (!rgb || !valid) return;
  const data:View={rgb,valid,info:{acquired:c.date,credit:c.attribution,residualPx:c.registration!.holdout_residual_px,
    resolutionM:c.resolution_m,reportedAccuracyM:c.accuracy_m}};
  const params=new URLSearchParams({id:r.scene_id,version:r.source_image_sha256,view:"multidate-aligned",
    stack:r.stack_id,index:String(c.index),digest:photo.hash});
  return {data,image:{href:"/api/scenes/image?"+params,digest:photo.hash},mask:coverage.hash};
}

export type Pair={
  frame:SiteFrame;
  origin:SceneModelSnapshot["centroid"];
  views:[View,View];
  images:NonNullable<HistoryPacket["panel"]>["images"];
  version:string;
};

function relative(frame:SiteFrame,origin:Pair["origin"],{address}:Subject):SiteFrame {
  const {scale,dx,dy}=registration(origin,address.lon,address.lat);
  return {...frame,west:dx+frame.west*scale,north:dy+frame.north*scale,scale};
}

// Registration and comparison identity must agree for district points and
// single-property links. The same pixels can serve several lots in one read.
export function inspectPair(subject:Subject,pair:Pair,prepared?:ReturnType<typeof compare>):HistoryPacket|undefined {
  const lots=subject.items.filter(item=>item.group==="lot");
  if (lots.length!==1) return;
  const {frame,origin,views,images,version}=pair;
  const result=measure(subject,relative(frame,origin,subject),lots[0].rings,views,prepared);
  if (!result) return;
  const {history,panel}=result;
  history.version=digest(JSON.stringify([subject.address.uuid,version,history,panel]));
  return {history,panel:{...panel,images}};
}

/** Visit one verified pair at a time so a district lookup doesn't retain
 * full-size photos. Only the viewer needs the asset URLs. */
export async function visitPairs(signal:AbortSignal,consume:(pair:Pair)=>void|Promise<void>,
  site?:{subject:Subject;outline:Subject["items"][number]["rings"]}) {
  const root=path.join(process.cwd(),"data/roof-review-loop/multidate/stacks");
  const names=await readdir(root).catch((error:NodeJS.ErrnoException)=>{
    if (error.code==="ENOENT") return [];
    throw error;
  });
  let installed=false;
  let issue=false;
  for (const name of names.filter(id=>stackId.test(id)).sort()) {
    signal.throwIfAborted();
    const folder=path.join(root,name);
    let pair:Pair;
    try {
      const r:Report=JSON.parse(await readFile(path.join(folder,"report.json"),"utf8"));
      if (r.stack_id!==name || r.status!=="available" || r.method!==supported ||
          !/^[a-zA-Z0-9_-]{1,100}$/.test(r.scene_id) || !sha.test(r.source_image_sha256)) continue;
      const dates=selectDates(r.captures);
      if (!dates) continue;
      const scene=path.join(process.cwd(),"data/scenes",r.scene_id);
      const photo:SceneModelSnapshot=JSON.parse(await readFile(path.join(scene,"latest.json"),"utf8"));
      const frame=place(photo,r);
      if (!frame) { issue=true;continue; }
      installed=true;
      if (site && !lotFrame(relative(frame,photo.centroid,site.subject),site.outline)) continue;
      const source=await readFile(path.join(scene,photo.image_sha256+".png"));
      if (digest(source)!==photo.image_sha256 || source.length<24 || source.toString("ascii",1,4)!=="PNG" ||
          source.readUInt32BE(16)!==frame.width || source.readUInt32BE(20)!==frame.height) {
        issue=true;
        continue;
      }
      const [first,last]=await Promise.all(dates.map(d=>capture(folder,r,d)));
      if (!first || !last || first.image.digest===last.image.digest ||
          first.data.rgb.every((value,i)=>value===last.data.rgb[i])) { issue=true;continue; }
      const images=[first.image,last.image];
      const version=digest(JSON.stringify([photo.image_sha256,photo.centroid,photo.pixel_to_meters,images,
        first.mask,last.mask,first.data.info,last.data.info]));
      pair={frame,origin:photo.centroid,views:[first.data,last.data],images,version};
    } catch {
      // One damaged report must not invalidate a separately verified pair.
      issue=true;
      continue;
    }
    signal.throwIfAborted();
    await consume(pair);
  }
  signal.throwIfAborted();
  return {installed,issue};
}

/** The optional property response includes the findings, never photo links. */
export async function readHistory(subject:Subject,signal:AbortSignal):Promise<HistoryPacket> {
  const lots=subject.items.filter(item=>item.group==="lot");
  if (lots.length!==1) return unavailable("Select a site with a single mapped lot to compare dates.");
  const outline=lots[0].rings;
  let best:HistoryPacket|undefined;
  const {installed,issue}=await visitPairs(signal,pair=>{
    const current=inspectPair(subject,pair);
    if (current && (!best || best.history.areas[0].sharedM2<current.history.areas[0].sharedM2)) best=current;
  },{subject,outline});
  return {installed,...(best ?? unavailable(issue ? "The dated evidence could not be verified. The saved model is unchanged." :
    "No two verified photo dates overlap this lot in the installed archive."))};
}
