import source from "./squares.json";

/** One square of the September 2026 scan, about 240 m across. Counts are the model's, mostly unchecked. */
export type Square={x:number;y:number;roofs:number;trees:number;solar:number;opened:boolean;decided:number};
export const squares:Square[]=source.rows.map(([x,y,roofs,trees,solar,opened,decided])=>({x,y,roofs,trees,solar,opened:!!opened,decided}));
export const squareName=(s:Square)=>"Square "+s.x+", "+s.y;

export type Measure="trees"|"roofs"|"solar";
/** A square with few roofs can swing wildly, so rates leave it out. */
export const ENOUGH=20;
export const measures:Record<Measure,{name:string;label:string;top:number;format:(v:number)=>string;read:(s:Square)=>number|null}>={
  trees:{name:"Trees",label:"Trees for each roof",top:1.6,format:v=>v.toFixed(2),read:s=>s.roofs>=ENOUGH ? s.trees/s.roofs : null},
  roofs:{name:"Roofs",label:"Roofs in the square",top:110,format:v=>String(Math.round(v)),read:s=>s.roofs>0 ? s.roofs : null},
  solar:{name:"Solar marks",label:"Solar marks for every 100 roofs",top:60,format:v=>String(Math.round(v)),read:s=>s.roofs>=ENOUGH ? s.solar/s.roofs*100 : null},
};
export const full=squares.filter(s=>s.roofs>=ENOUGH);
export const total=(list:Square[],key:Measure)=>list.reduce((sum,s)=>sum+s[key],0);
export const rate=(list:Square[],key:"trees"|"solar")=>total(list,key)/Math.max(1,total(list,"roofs"));

export const parts={
  all:{name:"Whole suburb",has:()=>true},
  west:{name:"West",has:(s:Square)=>s.x<7},
  middle:{name:"Middle",has:(s:Square)=>s.x>=7 && s.x<=13},
  east:{name:"East",has:(s:Square)=>s.x>13},
};
export type Part=keyof typeof parts;

/** The squares sit on the zoom 17 web map grid, so a pin falls in exactly one. */
export function squareAt(lat:number,lon:number) {
  const size=2**source.zoom,y=Math.asinh(Math.tan(lat*Math.PI/180));
  const column=Math.floor((lon+180)/360*size)-source.west,row=Math.floor((1-y/Math.PI)/2*size)-source.north;
  return squares.findIndex(s=>s.x===column && s.y===row);
}

/** Four equal groups, from the fewest roofs to the most. */
export function quarters() {
  const ordered=[...full].sort((a,b)=>a.roofs-b.roofs),size=Math.ceil(ordered.length/4);
  return [0,1,2,3].map(i=>ordered.slice(i*size,(i+1)*size)).filter(q=>q.length);
}

/** North to south strips, from west to east. Only those with enough roofs to compare. */
export function strips() {
  const columns=[...new Set(squares.map(s=>s.x))].sort((a,b)=>a-b);
  return columns.map(x=>squares.filter(s=>s.x===x)).filter(list=>total(list,"roofs")>=100);
}
