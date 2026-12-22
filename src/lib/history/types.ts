import type { PlainMessage } from "@bufbuild/protobuf";
import type { HistoryArea, HistoryCapture, HistorySpot, PropertyHistory } from "../../gen/property/v1/evidence_pb";
import type { Shape } from "../explorer/types";

export type History=PlainMessage<PropertyHistory>;
export type Capture=PlainMessage<HistoryCapture>;
export type Zone=PlainMessage<HistoryArea>;
export type Spot=PlainMessage<HistorySpot>;
export const kinds=["roof","canopy","paving","other"] as const;
export type Kind=typeof kinds[number];
export const names:Record<Kind|"lot",string>={lot:"Whole lot",roof:"Roof outlines",canopy:"Tree crowns",
  paving:"Paths & paving",other:"Other areas"};
export const historyNote="Colours can change with weather, season, shadow, viewpoint and processing. Check each flag on both dates. No automatic edits to saved models.";
export type SiteFrame={width:number;height:number;step:number;scale:number;west:number;north:number};
export type Crop={left:number;top:number;width:number;height:number};
export type Panel={
  frame:SiteFrame;
  bounds:Crop;
  overlap:Crop;
  lot:Shape;
  // Horizontal runs of full source pixels in image coordinates. No photo
  // bytes are included. Draw a mask only with the two matching assets.
  mask:string;
  excluded:string;
  differences:string[];
  centres:[number,number][];
  context:Record<Kind,Shape[]>;
};
export type HistoryPacket={
  installed?:boolean;
  history:History;
  panel?:Panel & {images:{href:string;digest:string}[]};
};

export function reviewPoint({lon,lat,kind,areaM2}:Spot,index:number) {
  return {type:"Feature",geometry:{type:"Point",coordinates:[lon,lat]},properties:{kind:"review_point",
    review:index+1,context:kind,difference_m2:areaM2,scope:"Appearance only. Check both dates at this pixel."}};
}

export function pointQuery(version?:string,index?:number) {
  return version && index!=null && index>=0 ? {photoSpot:String(index+1),photoComparison:version}
    : {photoSpot:null,photoComparison:null};
}

export function dateLabel(date:string) {
  return new Date(date).toLocaleDateString("en-AU",{day:"numeric",month:"short",year:"numeric",timeZone:"UTC"});
}

export function unavailable(reason:string):HistoryPacket {
  return {history:{captures:[],unavailable:reason,areas:[],spots:[],warnings:[],method:"",note:historyNote}};
}
