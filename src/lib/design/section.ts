import { contains, intersections, lerp, type XY } from "./geometry";
import { at, type Landscape } from "./scene";
import type { RecordLine } from "./types";

export type Section = ReturnType<typeof groundSection>;

/** Slice parallel to the site's long axis. Keep disjoint intervals separate
 * and report line crossings as horizontal chainage only. */
export function groundSection(scene: Landscape, percent:number, records: RecordLine[]) {
  const { axis,points,frame,grid } = scene;
  const c = Math.cos(axis), s = Math.sin(axis);
  const across = points.map(([x,y]) => y*c-x*s);
  const along = points.map(([x,y]) => x*c+y*s);
  const low = Math.min(...across);
  const offset = low+(Math.max(...across)-low)*percent/100;
  const point = (u:number):XY => [u*c-offset*s,u*s+offset*c];
  const a = point(Math.min(...along)-1), b = point(Math.max(...along)+1);
  const cuts = frame.lots.flat().flatMap(ring=>ring.flatMap((p,i)=>intersections(a,b,p,ring[(i+1)%ring.length])));
  cuts.sort((a,b)=>a-b);
  const spans = cuts.slice(1).flatMap((t,i)=>{
    const prev = cuts[i];
    return t-prev>1e-9 && contains(frame.lots,lerp(a,b,(prev+t)/2)) ? [[prev,t]] : [];
  });
  if (!spans.length) return;
  const start = spans[0][0], end = spans[spans.length-1][1];
  const line:[XY,XY] = [lerp(a,b,start),lerp(a,b,end)];
  const distance = Math.hypot(a[0]-b[0],a[1]-b[1]);
  const length = distance*(end-start);
  const pieces:XY[][] = [];
  for (const [lo,hi] of spans) {
    const n = Math.max(1,Math.ceil((hi-lo)*distance*2));
    const samples:XY[] = [];
    for (let i=0;i<=n;i++) {
      const t = lo+(hi-lo)*i/n;
      const z = at(grid,lerp(a,b,t));
      if (z==null) return;
      samples.push([(t-start)*distance,z]);
    }
    pieces.push(samples);
  }
  const heights = pieces.flat().map(p=>p[1]);
  const hits = records.flatMap(record=>{
    const positions = new Set<number>();
    for (const path of frame.paths(record)) for (let i=1;i<path.length;i++) {
      for (const t of intersections(a,b,path[i-1],path[i])) {
        if (spans.some(([lo,hi])=>t>=lo && t<=hi)) positions.add(Math.round((t-start)*distance*1000)/1000);
      }
    }
    return [...positions].map(position=>({position,record}));
  }).sort((a,b)=>a.position-b.position);
  return { line,length,pieces,hits,min:Math.min(...heights),max:Math.max(...heights) };
}
