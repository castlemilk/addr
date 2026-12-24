import type { Rung } from "@/components/views/Rungs";
import { SAMPLE_ADDRESS } from "../explorer/street";

/** Mooroolbark's ABS locality code. It is the only suburb with a full aerial scan. */
export const SCANNED="21755";
export const ABOVE="/suburbs/vic/mooroolbark/above";
export const SCAN="/suburbs/vic/mooroolbark/scan";
/** The way in from the whole country to one line on one roof, for the home that addr has measured most fully. */
export const ladder:Rung[]=[
  ["/suburbs","Australia","Every suburb"],
  ["/suburbs/vic/mooroolbark","Mooroolbark","One suburb"],
  [ABOVE,"From above","257 squares"],
  ["/reports/"+SAMPLE_ADDRESS.uuid,"27 Cambridge Road","One home"],
];
export const rung=(href:string)=>ladder.findIndex(([url])=>url===href);
