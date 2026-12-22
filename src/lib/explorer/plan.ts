import { localMercator } from "../local-mercator";
import { insidePhoto } from "../map-estimates/photo";
import type { MapCapture } from "../map-estimates/types";
import type { ScenePoint } from "../scene-types";
import type { Item, Layer } from "./types";

const colours: Record<string,string> = {
  contour:"#247674", profile:"#a74518", lot:"#17657f", primary:"#14546b", aerial:"#b74486", structure:"#8c5c32", building:"#b97b27",
  strip:"#00786a", frontage:"#00786a", path:"#7c59b5", trail:"#5d408c", crossing:"#b65830",
  tree:"#17704b", vegetation:"#629137", streetPoint:"#b34a22", lotPoint:"#175d7a",
  road:"#5e6b79", driveway:"#836d57", footpath:"#755489", car:"#ad4d36",
  solar_panel:"#2e5884", pool:"#0878af", water:"#0878af",
};

export function colour(item: Item) { return colours[item.kind] ?? "#62767c"; }

export function focusPoints(items: Item[], layer: Layer) {
  const lot = items.filter(i => i.group==="lot");
  const street = items.filter(i => ["frontage","strip"].includes(i.kind));
  const roofs = items.filter(i => i.kind==="primary" || i.kind==="aerial");
  const trees = items.filter(i=>i.kind==="tree");
  const main = layer==="elevation" && lot.length ? lot : layer==="trees" && trees.length ? [...lot,...trees,...street] :
    layer==="roofs" && roofs.length ? roofs :
    layer==="street" && street.length ? [...lot,...street] :
    [...lot,...roofs,...(layer==="objects" ? [] : street)];
  return (main.length ? main : items).flatMap(i => i.rings[0] ?? []);
}

export function rankedPhotos(photos: MapCapture[], points: ScenePoint[], preferred?: string) {
  if (!points.length) return [];
  const box = bounds(points);
  // Include the centre and the full parcel. A sharp crop of the house often clips the kerb.
  const anchors: ScenePoint[] = [...points,[box.x,box.y]];
  return photos.map(photo => {
    const hits = anchors.filter(([x,y]) => insidePhoto(x,y,photo,0)).length;
    const context = anchors.filter(([x,y]) => insidePhoto(x,y,photo,5)).length;
    const pitch = Math.hypot(...photo.pixelToMeters[0]);
    const score = 100*hits/anchors.length+context/anchors.length*4+(photo.scene===preferred ? 3:0)-pitch;
    return { photo,score,hits };
  }).filter(p => p.hits > 0).sort((a,b)=>b.score-a.score).map(p=>p.photo);
}

export function bounds(points: ScenePoint[]) {
  let left=Infinity,right=-Infinity,bottom=Infinity,top=-Infinity;
  for (const [x,y] of points) {
    left=Math.min(left,x);right=Math.max(right,x);bottom=Math.min(bottom,y);top=Math.max(top,y);
  }
  return points.length ? { x:(left+right)/2,y:(bottom+top)/2,width:right-left,height:top-bottom }
    : { x:0,y:0,width:52,height:52 };
}

/** Fit both labelled endpoints, leaving the controls and north arrow clear. */
export function surveyFrame({w,h}:{w:number;h:number}, [x,y]:ScenePoint) {
  const left=70,right=106,vertical=108;
  const span=Math.max(1,Math.hypot(x,y));
  const scale=Math.min(Math.max(64,w-left-right)/Math.max(1,Math.abs(x)),
    Math.max(64,h-2*vertical)/Math.max(1,Math.abs(y)), 340/span);
  return {scale,shift:(left-right)/2};
}

/** Keep the street request fixed while panning or selecting another nearby mark. */
export function streetBounds(origin:{lon:number;lat:number},radius:number,site?:ReturnType<typeof bounds>) {
  const {unproject}=localMercator(origin);
  const {x,y,width,height}=site ?? {x:0,y:0,width:0,height:0};
  const padding=Math.max(180,Math.max(width,height)*.3);
  const sw=unproject(Math.min(-radius,x-width/2)-padding,Math.min(-radius,y-height/2)-padding);
  const ne=unproject(Math.max(radius,x+width/2)+padding,Math.max(radius,y+height/2)+padding);
  return [...sw,...ne].join(",");
}

export function coversPlan(photo:MapCapture,points:ScenePoint[]) {
  return points.every(([x,y])=>insidePhoto(x,y,photo,0));
}

export function mainOutlines(items: Item[], layer: Layer) {
  return items.filter(i => {
    if (i.group==="lot") return true;
    if (layer==="elevation") return i.group==="elevation" || i.kind==="primary";
    if (layer==="overview") return !["survey","elevation"].includes(i.group) && !["aerial","building","trail","road"].includes(i.kind);
    if (layer==="street") return i.group==="street" || i.kind==="streetPoint";
    if (layer==="survey") return i.group==="survey" || i.kind==="strip";
    if (i.kind==="primary" || i.kind==="strip" && layer!=="roofs") return true;
    return i.group===layer;
  });
}

/** Fill only context beyond the main capture. Do not warp a photo to fit the lot,
 * mix providers or substitute a crop for the capture the user explicitly chose. */
export function contextPhotos(photos:MapCapture[], primary:MapCapture, width:number,height:number,ox:number,oy:number,scale:number) {
  if (primary.provider==="unknown") return [];
  let gaps:ScenePoint[]=[];
  for (let x=0;x<=10;x++) for (let y=0;y<=8;y++) {
    const point:ScenePoint=[(width*x/10-ox)/scale,(oy-height*y/8)/scale];
    if (!insidePhoto(...point,primary,0)) gaps.push(point);
  }
  const result:MapCapture[]=[];
  const candidates=photos.filter(p=>p.provider===primary.provider && p.sha!==primary.sha);
  while (gaps.length && result.length<3) {
    const best=rankedPhotos(candidates,gaps)[0];
    if (!best) break;
    const rest=gaps.filter(p=>!insidePhoto(...p,best,0));
    if (rest.length===gaps.length) break;
    result.push(best);
    gaps=rest;
  }
  return result.reverse();
}
