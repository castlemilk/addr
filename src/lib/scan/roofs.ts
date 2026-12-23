import type { Fold,FoldKind,Spot } from "@/components/views/RoofLines";
import source from "./roofs.json";

export type RoofFace={ring:Spot[];area:number;pitch:number;faces:number};
export type Drawn={faces:RoofFace[];folds:Fold[]};
const drawn=({faces,lines}:{faces:RoofFace[];lines:{kind:string;a:number[];b:number[];length:number;seen?:number|null}[]}):Drawn=>
  ({faces,folds:lines.map(line=>({...line,kind:line.kind as FoldKind}))});

/** The two Cambridge Road roofs whose measurement is recorded in this repo, step by step. */
export const roofs={"27":drawn(source["27"]),"24":drawn(source["24"])};
export const seenLines=source["24"].seen;
export const ring24=source["24"].ring as Spot[];
export const fix=source.fix;
export const outline=source.outline;

const folding=new Set<FoldKind>(["ridge","hip","valley"]);
export const isFold=(fold:Fold)=>folding.has(fold.kind);
export const along=(folds:Fold[],kind:FoldKind)=>folds.reduce((sum,f)=>sum+(f.kind===kind ? f.length : 0),0);

/** The outside edge of the plan: the sides only one face owns, joined end to end. */
export function edgeOf({folds}:Drawn):Spot[] {
  const left=folds.filter(f=>!isFold(f)).map(f=>[f.a,f.b]);
  const first=left.shift();
  if (!first) return [];
  const same=(p:Spot,q:Spot)=>Math.hypot(p[0]-q[0],p[1]-q[1])<.12;
  const path=[...first];
  while (left.length) {
    const end=path[path.length-1],i=left.findIndex(([a,b])=>same(a,end) || same(b,end));
    if (i<0) break;
    const [[a,b]]=left.splice(i,1);
    path.push(same(a,end) ? b : a);
  }
  return path;
}
