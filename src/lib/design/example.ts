import { overlapArea } from "../roof-surface";
import { contains, footprint, relation, type Frame, type XY } from "./geometry";
import type { Utilities } from "./types";

/** A repeatable sketch for demonstrations. Prefer a visible crossing for the
 * first example, then an alternative with fewer recorded intersections.
 * These are editing starting points, never recommended building locations. */
export function exampleSketch(frame: Frame, utilities: Utilities, alternate = false, keepOpen?: XY[]) {
  const routes = utilities.records.filter(r => r.relation==="inside").map(record =>
    ({ group:record.group, paths:frame.paths(record) }));
  let best: XY[] | undefined, score = -Infinity;
  const edges = frame.lots.flatMap(([outer]) => outer.map((a,i) => {
    const b = outer[(i+1)%outer.length];
    return {a,b,len:Math.hypot(a[0]-b[0],a[1]-b[1])};
  })).filter(e => e.len>=6).sort((a,b) => b.len-a.len);
  for (const {a,b,len} of edges.slice(0,24)) {
    const u = (b[0]-a[0])/len, v = (b[1]-a[1])/len;
    const at = (s:number,d:number): XY => [a[0]+s*u-d*v,a[1]+s*v+d*u];
    for (const offset of [0.4,5,10,15]) for (const sign of [-1,1]) {
      for (const ratio of [.5,.25,.75,.12,.88]) {
        const s = ratio*(len-6), d = offset*sign;
        const p = [at(s,d),at(s+6,d),at(s+6,d+4*sign),at(s,d+4*sign)];
        if (!p.every(point => contains(frame.lots,point))) continue;
        const common = overlapArea(p,[]);
        if (frame.buildings.some(([outer,...holes]) => common(outer,holes)>.000001)) continue;
        if (keepOpen?.length && common(keepOpen,[])>.000001) continue;
        const hits = new Set<string>();
        for (const {paths,group} of routes) if (relation(paths,[[p]]).relation!=="nearby") hits.add(group);
        const rank = (alternate ? -1 : 1)*(hits.size+(hits.has("drain") ? 1 : 0)) + Math.min(offset,5)/100;
        if (rank<=score) continue;
        const polygon = JSON.stringify(p.map(frame.world));
        try {
          const valid = footprint(frame,polygon);
          if (valid) { best = valid; score = rank; }
        } catch { /* All four corners can fit while an edge crosses a gap. */ }
      }
    }
  }
  return best;
}
