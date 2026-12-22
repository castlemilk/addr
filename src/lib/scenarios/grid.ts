import type { Centre, Ground } from "../elevation";
import type { Shape } from "../explorer/types";
import { pointInRoof } from "../roof-annotations";
import type { Canopy, Grid } from "./types";

export const reach=40;
export type Field = {
  frame:Omit<Grid,"unit"|"values">; stride:number; margin:number; indices:number[];
  ground:Float64Array; roofs:Float64Array; foliage:Map<number,number[]>;
  lot:Shape;
  proposed?:{col:number;row:number;mid:number;radius:number;halfHeight:number}[];
  matches:(Canopy["matches"][number] & {base:number;spans:number[]})[];
};

export function gridFrame(origin:Centre, [outer]:Shape) {
  const x=outer.map(p=>p[0]), y=outer.map(p=>p[1]);
  const west=Math.floor(Math.min(...x)), north=Math.ceil(Math.max(...y));
  const width=Math.ceil(Math.max(...x))-west, height=north-Math.floor(Math.min(...y));
  const step=Math.max(1,Math.ceil(Math.max(width,height)/64));
  const cols=Math.ceil(width/step), rows=Math.ceil(height/step);
  if (!(cols>0 && rows>0) || step>3) return null;
  return {origin,west,north,cols,rows,step};
}

/** Export only centres covered by the polygon. The centimetre snap used for
 * roof picking and the neighbourhood required by scenarios do not apply. */
export function lotTerrain(origin:Centre, lot:Shape, sample:Ground) {
  const frame=gridFrame(origin,lot);
  if (!frame) return null;
  const [outer,...holes]=lot;
  const {cols,rows,west,north,step}=frame;
  const values=new Array<number|null>(cols*rows).fill(null);
  let count=0;
  for (let i=0;i<values.length;i++) {
    const east=west+(i%cols+.5)*step, up=north-(Math.floor(i/cols)+.5)*step;
    if (!pointInRoof([east,up],outer,holes,1e-9)) continue;
    const z=sample(east,up);
    if (z===null || !Number.isFinite(z)) return null;
    values[i]=Number(z.toFixed(2));
    count++;
  }
  return count<4 ? null : {...frame,values};
}

/** Cell centres are in the same east/north metre frame as the map. Keep a
 * full neighbourhood around the output to avoid treating a fence as a horizon. */
export function groundField(origin:Centre, lot:Shape, sample:Ground):Field|null {
  const frame=gridFrame(origin,lot);
  if (!frame) return null;
  const [outer,...holes]=lot;
  const {cols,rows,west,north,step}=frame;
  const margin=Math.ceil(reach/step)+1, stride=cols+2*margin;
  const ground=new Float64Array(stride*(rows+2*margin));
  const indices=new Array<number>(rows*cols).fill(-1);
  let count=0;
  for (let i=0;i<ground.length;i++) {
    const col=i%stride-margin, row=Math.floor(i/stride)-margin;
    const east=west+(col+.5)*step, up=north-(row+.5)*step;
    const z=sample(east,up);
    if (z===null || !Number.isFinite(z)) return null;
    ground[i]=z;
    if (col>=0 && col<cols && row>=0 && row<rows && pointInRoof([east,up],outer,holes)) {
      indices[row*cols+col]=i;
      count++;
    }
  }
  return count<4 ? null : {frame,indices,ground,stride,margin,lot,matches:[],
    roofs:new Float64Array(ground.length).fill(-Infinity),foliage:new Map()};
}

export function touches({frame,margin}:Field,ring:Shape[number]) {
  const {west,north,cols,rows,step}=frame;
  return !(ring.every(([x])=>x<west-margin*step) || ring.every(([x])=>x>west+(cols+margin)*step) ||
    ring.every(([,y])=>y>north+margin*step) || ring.every(([,y])=>y<north-(rows+margin)*step));
}

/** Rasterise real 3D faces with barycentric heights. Roof columns are solid.
 * For each crown keep its own lower and upper skin, preserving a gap below
 * branches and between overlapping crowns at different heights. */
export function paint(field:Field, triangles:number[], base:number, tree=false, spans?:number[]) {
  const {frame:{west,north,step},margin,stride,roofs,foliage}=field;
  const column=(x:number)=>margin+(x-west)/step-.5;
  const row=(y:number)=>margin+(north-y)/step-.5;
  const crown=new Map<number,[number,number]>();
  let painted=false;
  for (let i=0;i<triangles.length;i+=9) {
    const ax=column(triangles[i]), ay=row(triangles[i+1]);
    const bx=column(triangles[i+3]), by=row(triangles[i+4]);
    const cx=column(triangles[i+6]), cy=row(triangles[i+7]);
    const det=(by-cy)*(ax-cx)+(cx-bx)*(ay-cy);
    if (Math.abs(det)<1e-10) continue;
    const left=Math.max(0,Math.ceil(Math.min(ax,bx,cx)));
    const right=Math.min(stride-1,Math.max(ax,bx,cx));
    const bottom=Math.min(roofs.length/stride-1,Math.max(ay,by,cy));
    for (let y=Math.max(0,Math.ceil(Math.min(ay,by,cy)));y<=bottom;y++) {
      for (let x=left;x<=right;x++) {
        const a=((by-cy)*(x-cx)+(cx-bx)*(y-cy))/det;
        const b=((cy-ay)*(x-cx)+(ax-cx)*(y-cy))/det;
        const c=1-a-b;
        if (Math.min(a,b,c)<-1e-8) continue;
        const z=base+a*triangles[i+2]+b*triangles[i+5]+c*triangles[i+8];
        const j=y*stride+x;
        if (tree) {
          const span=crown.get(j);
          if (span) { span[0]=Math.min(z,span[0]); span[1]=Math.max(z,span[1]); }
          else crown.set(j,[z,z]);
        } else roofs[j]=Math.max(roofs[j],z);
        painted=true;
      }
    }
  }
  for (const [i,[lo,hi]] of crown) {
    if (hi<=lo) continue;
    const previous=foliage.get(i)??[];
    // Preserve the owning crown. Scaling an entire cell would also move
    // branches from overlapping trees, including verified heights.
    spans?.push(i,previous.length);
    foliage.set(i,[...previous,lo,hi]);
  }
  return painted;
}
