import type { Deep3DBuildingData } from "./deep-3d-model";
import { triangulateFootprint } from "./roof-geometry";
import { buildingSurface, type roofMeasurements } from "./roof-surface";

type Point = [number, number, number];
type Groups = { roof: number[]; walls: number[]; base: number[] };
type Metrics = ReturnType<typeof roofMeasurements>;
const subtract = (a: Point, b: Point): Point => [a[0]-b[0], a[1]-b[1], a[2]-b[2]];
const dot = (a: Point, b: Point) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
const length = (p: Point) => Math.sqrt(dot(p,p));
const cross = (a: Point, b: Point): Point => [
  a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0],
];

/** Split each edge at every existing vertex on it, including a ridge that
 * terminates partway along a wall. Splitting with an interior fan keeps the
 * original plane and all the new boundary segments, even on opposite sides. */
function stitch(source: Groups, tolerance: number) {
  const points: Point[] = [];
  function index(p: Point) {
    const i = points.findIndex(q => Math.abs(q[0]-p[0]) < tolerance &&
      Math.abs(q[1]-p[1]) < tolerance && Math.abs(q[2]-p[2]) < tolerance);
    if (i >= 0) return i;
    points.push(p);
    return points.length - 1;
  }
  const groups: Groups = { roof: [], walls: [], base: [] };
  const faces: { out: number[]; ids: Point }[] = [];
  for (const name of Object.keys(source) as (keyof Groups)[]) {
    const xyz = source[name];
    const at = (i: number) => index([xyz[i], xyz[i+1], xyz[i+2]]);
    for (let i = 0; i < xyz.length; i += 9) {
      faces.push({ out: groups[name], ids: [at(i), at(i+3), at(i+6)] });
    }
  }
  const original = points.length;
  for (const { out, ids } of faces) {
    const [p,q,r] = ids.map(i => points[i]);
    const pq = subtract(q,p), pr = subtract(r,p);
    // A nearly collinear triangle along a cut can double a shared edge.
    if (length(cross(pq,pr)) <= tolerance * Math.max(length(pq), length(pr), length(subtract(q,r)))) continue;
    const rim: number[] = [];
    for (let k = 0; k < 3; k++) {
      const i = ids[k], j = ids[(k+1)%3];
      const a = points[i], edge = subtract(points[j],a), size = length(edge);
      const breaks = [];
      for (let n = 0; n < original; n++) {
        if (n === i || n === j) continue;
        const offset = subtract(points[n],a);
        const t = dot(offset,edge) / size;
        if (t > tolerance && t < size - tolerance && length(cross(edge,offset)) < size * tolerance) {
          breaks.push({ t, n });
        }
      }
      rim.push(i, ...breaks.sort((a,b) => a.t - b.t).map(v => v.n));
    }
    if (rim.length === 3) out.push(...rim);
    else {
      const centre = index([(p[0]+q[0]+r[0])/3, (p[1]+q[1]+r[1])/3, (p[2]+q[2]+r[2])/3]);
      rim.forEach((i,k) => out.push(i, rim[(k+1)%rim.length], centre));
    }
  }
  // Check the actual Float32 coordinates that will be written to glTF.
  return { groups, points: points.map(p => p.map(Math.fround) as Point) };
}

function closed({ groups, points }: ReturnType<typeof stitch>, expected: Metrics) {
  const edges = new Set<number>(), used = new Map<string, number>();
  let plan = 0, surface = 0, volume = 0;
  for (const indices of Object.values(groups)) {
    if (!indices.length) return false;
    for (let i = 0; i < indices.length; i += 3) {
      for (let k = 0; k < 3; k++) {
        const u = indices[i+k], v = indices[i+(k+1)%3];
        const key = points[u].join(",");
        if (used.has(key) && used.get(key) !== u) return false;
        used.set(key,u);
        const edge = u * points.length + v;
        if (u === v || edges.has(edge)) return false;
        edges.add(edge);
      }
      const p = points[indices[i]], q = points[indices[i+1]], r = points[indices[i+2]];
      const normal = cross(subtract(q,p), subtract(r,p));
      const size = length(normal);
      if (!(size > 1e-10)) return false;
      volume += dot(p,cross(q,r)) / 6;
      if (indices === groups.roof && normal[2] > size * 1e-5) {
        plan += normal[2] / 2;
        surface += size / 2;
      }
    }
  }
  for (const edge of edges) {
    const u = Math.floor(edge/points.length), v = edge%points.length;
    if (!edges.has(v * points.length + u)) return false;
  }
  return Math.abs(plan - expected.plan) < .01 && Math.abs(surface - expected.surface) < .01 &&
    Math.abs(volume - expected.volume) < .05;
}

/** Export the selected geometry at true metre scale. Close the underside at
 * zero, independent of any terrain skirt, photo, lighting or vertical exaggeration. */
export function roofSolid(building: Deep3DBuildingData) {
  const { roof, wall, measurements, registered } = buildingSurface(building);
  const { triangles, points } = triangulateFootprint(building.ringMeters, building.holesMeters);
  const base = triangles.flatMap(([a,b,c]) => [c,b,a].flatMap(i => [...points[i], 0]));
  // Prefer exact joins. A few older fits have sub-millimetre differences at
  // shared corners. Never bridge a visible gap to force a successful download.
  for (const tolerance of [1e-6, 1e-5, 1e-4, .0005]) {
    const shell = stitch({ roof, walls: wall, base }, tolerance);
    if (closed(shell, measurements)) return { ...shell, measurements, registered, tolerance };
  }
  return null;
}

export type Solid = NonNullable<ReturnType<typeof roofSolid>>;

/** Rain and sunlight use exactly the same adjacent, coplanar triangles.
 * A flat face has no downhill bearing. */
export function roofFacets({points,groups}:Solid) {
  const faces=new Map<number,{normal:Point;surface:number;neighbours:number[]}>();
  const edges=new Map<number,number>();
  for (let i=0;i<groups.roof.length;i+=3) {
    const face=groups.roof.slice(i,i+3),index=i/3;
    const [a,b,c]=face.map(k=>points[k]);
    const n=cross(subtract(b,a),subtract(c,a)),size=length(n);
    if (n[2]<=size*1e-5) continue;
    const normal:Point=[n[0]/size,n[1]/size,n[2]/size];
    const neighbours:number[]=[];
    faces.set(index,{normal,surface:size/2,neighbours});
    face.forEach((u,j)=>{
      const v=face[(j+1)%3],across=edges.get(v*points.length+u);
      if (across!=null) {
        neighbours.push(across);
        faces.get(across)!.neighbours.push(index);
      }
      edges.set(u*points.length+v,index);
    });
  }
  const facets=[];
  for (const [seed,{normal}] of faces) {
    const triangles:number[]=[],todo=[seed];
    let surfaceM2=0,planM2=0;
    while (todo.length) {
      const i=todo.pop()!,face=faces.get(i);
      if (!face || dot(normal,face.normal)<1-1e-8) continue;
      faces.delete(i);
      triangles.push(i);
      todo.push(...face.neighbours);
      surfaceM2+=face.surface;
      planM2+=face.surface*face.normal[2];
    }
    const [x,y,z]=normal;
    facets.push({triangles,planM2,surfaceM2,
      pitchDegrees:Math.atan2(Math.hypot(x,y),z)*180/Math.PI,
      bearing:Math.hypot(x,y)<1e-5 ? null : (Math.atan2(x,y)*180/Math.PI+360)%360});
  }
  return facets.sort((a,b)=>b.planM2-a.planM2);
}

export function roofCatchment(solid:Solid,rainMm:number,facets=roofFacets(solid)) {
  return {rainMm,grossLitres:solid.measurements.plan*rainMm,
    facets:facets.map(f=>({...f,grossLitres:rainMm*f.planM2})),
    note:"Vertical rainfall over the horizontal roof plan before losses. Drainage connections and storage are unknown. Triangle numbers index groups.roof in triples from zero."};
}
