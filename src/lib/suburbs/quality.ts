import type { FieldCheck } from "../records/types";
import type { Measure,Release,Suburb } from "./types";

export const queues={
  coverage:"All localities",missing:"Missing readings",unmatched:"Unmatched parcels",identity:"Register links",
  boundary:"Outside boundary",price:"Price movements",planning:"Planning changes",attributes:"Property attributes",
  comparable:"Comparable sales",
};
export type Queue=keyof typeof queues;
export const indicators={
  population:["census","people"],income:["census","AUD/week"],rent:["census","AUD/week"],price:["market","AUD"],
  elevation:["elevation","m"],flood:["hazards","%"],bushfire:["hazards","%"],planning:["planning","%"],
} as const satisfies Partial<Record<Measure,readonly [string,string]>>;
export type Indicator=keyof typeof indicators;
export const isEstimated=(key:Indicator)=>["elevation","flood","bushfire","planning"].includes(key);
export type CheckSource=FieldCheck["source"] & {release:string};
export type ReviewRow={source:CheckSource;sal:string;link:string;property?:string};
export type Monitor={at:string;success:boolean;action:string;durationSeconds:number};
export type Dashboard={
  release:Release; checkedAt:string; issues:Record<string,number>; refresh:Monitor|null; rows:ReviewRow[]; total:number;
  nextOffset:number|null; selected?:Suburb;
};
