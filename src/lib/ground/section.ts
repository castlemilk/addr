import type { LineString } from "geojson";
import { groundPixel } from "../elevation";
import { lerp } from "../segment";
import type { Frontage } from "../explorer/street";
import type { PinContext } from "../surroundings";
import { intervals, lineCuts, round, type GroundFrame, type XY } from "./frame";
import type { GroundFeature, Profile } from "./types";

type Marker = {kind:string; at:number; end?:number; ufi?:string};
const reachM=38; // Same road search band as scripts/ml/street_frontage.py.

// The frontage is stored in order along the lot. Recheck which side is inside
// against the exact ring. Stop at the first gap even on a concave or holed lot.
function axis(frame:GroundFrame,side:Frontage,percent:number) {
  const [a,b]=side.front.map(frame.local);
  const origin=lerp(a,b,percent/100);
  const length=Math.hypot(b[0]-a[0],b[1]-a[1]);
  if(!length)return;
  const dx=(a[1]-b[1])/length, dy=(b[0]-a[0])/length;
  const at=(t:number):XY=>[origin[0]+dx*t,origin[1]+dy*t];
  const {west,east,south,north}=frame.bounds;
  const reach=Math.hypot(east-west,north-south)+1;
  const runs=intervals(frame.lots,at(-reach),at(reach))
    .map(([lo,hi])=>[(2*lo-1)*reach,(2*hi-1)*reach])
    .filter(([lo,hi])=>hi-lo>=5 && Math.min(Math.abs(lo),Math.abs(hi))<=1);
  if(runs.length!==1)return;
  const [lo,hi]=runs[0],forward=Math.abs(lo)<Math.abs(hi);
  return {lotLength:hi-lo,position:(t:number)=>at(forward ? lo+t : hi-t)};
}

function heights(frame:GroundFrame,position:(d:number)=>XY,lo:number,hi:number,markers:Marker[]) {
  const distances=new Set<number>();
  // Keep the old profile's sample spacing, plus exact intersections and a
  // separate exterior interval. Do not round the line before sampling.
  const uniform=(start:number,end:number)=>{
    const n=Math.max(10,Math.ceil((end-start)/groundPixel(frame.origin).step));
    for(let i=0;i<=n;i++)distances.add(start+i*(end-start)/n);
  };
  if(lo<0)uniform(lo,0);
  uniform(0,hi);
  for(const m of markers) {
    distances.add(m.at);
    if(m.end!=null)distances.add(m.end);
  }
  const times=[...distances].sort((a,b)=>a-b).filter((t,i,all)=>!i || round(t-lo)!==round(all[i-1]-lo));
  const samples=times.map(t=>{
    const [x,y]=position(t);
    const z=frame.sample?.(x,y);
    const [lon,lat]=frame.world([x,y]);
    return {distanceM:round(t-lo),lon,lat,groundAhd:z!=null && Number.isFinite(z) ? round(z) : undefined};
  });
  const index=(at:number)=>samples.findIndex(p=>p.distanceM===round(at-lo));
  const marks=markers.map(m=>({kind:m.kind,ufi:m.ufi,sample:index(m.at),endSample:m.end!=null ? index(m.end) : undefined}))
    .sort((m,n)=>m.sample-n.sample);
  const fall=(from:number,to:number)=>{
    if(from>=to || samples.slice(from,to+1).some(s=>s.groundAhd==null))return;
    return round(samples[from].groundAhd!-samples[to].groundAhd!);
  };
  const front=index(0);
  const building=marks.find(m=>m.kind==="building");
  return {samples,marks,fallToFrontM:fall(0,front),fallOnLotM:fall(front,samples.length-1),
    fallToBuildingM:building ? fall(0,building.sample) : undefined};
}

export function streetSection(frame:GroundFrame,side:Frontage,percent:number,nearby:PinContext,features:GroundFeature[]):Profile|undefined {
  const line=axis(frame,side,percent);
  if(!line)return;
  const {lotLength,position}=line;
  const front=position(0),opposite=position(lotLength),outside=position(-reachM);
  const markers:Marker[]=[{kind:"front",at:0},{kind:"opposite",at:lotLength}];
  features.push({kind:"front",geometry:{type:"LineString",coordinates:side.front}});
  for(const [lo,hi] of intervals(frame.footprints,front,opposite)) {
    markers.push({kind:"building",at:lo*lotLength,end:hi*lotLength});
  }

  // A nearby pin can be closer to a different street or an identically named
  // trail. Only use the road PFI recorded against this frontage.
  const records=nearby?.rows.filter(({record})=>record.layer==="tr_road") ?? [];
  const matches=records.filter(({record:r})=>r.featureType==="road" && r.pfi===String(side.roadId) &&
    r.name?.toUpperCase()===side.name.toUpperCase());
  const road=matches.length===1 && matches[0].geometry.type==="LineString" ? matches[0] : undefined;
  const cuts=road ? lineCuts(frame,road.geometry as LineString,front,outside) : [];
  let start=0,roadUfi:string|undefined;
  if(road && cuts.length===1 && cuts[0]*reachM>=4.5) {
    const t=-cuts[0]*reachM;
    if(!intervals(frame.lots,position(t),front).length) {
      start=t;
      roadUfi=road.record.ufi;
      markers.push({kind:"road",at:t,ufi:roadUfi});
      features.push({kind:"road",geometry:road.geometry,ufi:roadUfi});
    }
  }
  const addBand=(kind:string,ring:XY[])=>{
    const geometry={type:"Polygon" as const,coordinates:[ring]};
    features.push({kind,geometry});
    const ranges=intervals([frame.polygon([ring])],outside,front);
    for(const [lo,hi] of ranges) {
      const at=(lo-1)*reachM,end=(hi-1)*reachM;
      if(kind==="strip" && !roadUfi && Math.abs(end)<.01)start=Math.min(start,at);
      if(end-Math.max(start,at)>.001)markers.push({kind,at:Math.max(start,at),end});
    }
  };
  if(side.strip) {
    addBand("strip",side.strip.outline);
    if(side.strip.pathOutline)addBand("path",side.strip.pathOutline);
    for(const outline of side.strip.crossingOutlines)addBand("crossing",outline);
  }
  if(start<0)for(const {geometry,record} of records) {
    if(record.featureType!=="trail" || geometry.type!=="LineString")continue;
    const hits=lineCuts(frame,geometry,front,position(start));
    for(const t of hits)markers.push({kind:"trail",at:t*start,ufi:record.ufi});
    if(hits.length)features.push({kind:"trail",geometry,ufi:record.ufi});
  }
  return {start:roadUfi ? "road" : start<0 ? "strip" : "front",roadUfi,
    roadUnavailable:roadUfi ? undefined : !nearby ? "No verified Vicmap road layer at this address." :
      "The frontage road has no unique crossing here in the Vicmap search.",
    ...heights(frame,position,start,lotLength,markers)};
}
