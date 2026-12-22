import type { Feature, Polygon } from "geojson";
import { treeSurfaces } from "../scene-tree";
import { roofLonLat, type RoofModel } from "../sites/roof";
import { centre } from "./runoff";
import { contains, lerp, nearestOnSegment, relation, type Frame, type XY } from "./geometry";
import type { RecordLine, Terrain } from "./types";

export type View = "plan" | "model" | "cut";
export type Camera = { view: View; yaw: number; elevation: number; zoom: number; x: number; y: number; fitLine?:boolean };
export type Size = { width:number; height:number };
export type Model = Pick<RoofModel,"origin"|"points"|"source"|"profile"|"measurements"|"sharedRoof"> & {
  baseAhd?: number | null; groups: {roof:number[];walls:number[]};
};
export type XYZ = [number,number,number];
export type Face = { corners: XYZ[]; colour:string };
export type Landscape = ReturnType<typeof landscape>;
export type Projection = ReturnType<typeof projection>;
export const rad = Math.PI/180;

export function at(grid: Terrain | undefined, [x,y]: XY) {
  if (!grid) return null;
  const u = (x-grid.west)/grid.step-.5, v = (grid.north-y)/grid.step-.5;
  const col = Math.floor(u), row = Math.floor(v);
  if (col<0 || row<0 || col>=grid.cols-1 || row>=grid.rows-1) return null;
  const k = row*grid.cols+col, tx = u-col, ty = v-row;
  const [a,b,c,d] = [grid.values[k],grid.values[k+1],grid.values[k+grid.cols],grid.values[k+grid.cols+1]];
  if (a==null || b==null || c==null || d==null) return null;
  return (1-ty)*((1-tx)*a+tx*b)+ty*((1-tx)*c+tx*d);
}

export function spaced(points: XY[], step = 1, closed = true) {
  return points.flatMap((a,i) => {
    if (!closed && i===points.length-1) return [a];
    const b = points[(i+1)%points.length];
    const count = Math.max(1,Math.ceil(Math.hypot(a[0]-b[0],a[1]-b[1])/step));
    return Array.from({length:count},(_,j) => lerp(a,b,j/count));
  });
}

export function landscape(frame: Frame, grid?: Terrain) {
  const {west,east,south,north} = frame.bounds;
  const mid: XY = [(east+west)/2,(south+north)/2];
  const rings = frame.lots.flat().map(ring => spaced(ring));
  const points = rings.flat();
  let min = Infinity, max = -Infinity, low = mid, high = mid;
  const add = (p:XY,z:number) => {
    if (z<min) { min = z; low = p; }
    if (z>max) { max = z; high = p; }
  };
  if (grid) for (const [i,z] of grid.values.entries()) {
    const p = centre(grid,i);
    if (z!=null && contains(frame.lots,p)) add(p,z);
  }
  let complete = Number.isFinite(min);
  for (const p of points) {
    const z = at(grid,p);
    if (z==null) complete = false;
    else add(p,z);
  }
  if (!complete) { min = max = 0; grid = undefined; }
  const height = (p: XY) => at(grid,p)??min;
  // Principal direction is based on uniformly spaced edge samples, so
  // digitising one side in more detail does not change the initial camera.
  let a = 0, b = 0;
  for (const [x,y] of points) {
    a += (x-mid[0])**2 - (y-mid[1])**2;
    b += 2*(x-mid[0])*(y-mid[1]);
  }
  const axis = Math.atan2(b,a)/2;
  const relief = max-min;
  const span = Math.max(east-west,north-south);
  const interval = relief>10 ? 2 : relief>4 ? 1 : relief>1.5 ? .5 : .25;
  return { frame, rings, points, mid, grid, height, min, max, low, high, span, interval, axis };
}

export function scaleBarMetres(pixelsPerMetre:number) {
  return [100,50,25,10,5,2,1,.5].find(m=>m*pixelsPerMetre<=85)??.25;
}

export function home(scene: Landscape, view: View): Camera {
  return { view, yaw:view==="plan" ? 0 : 24-scene.axis/rad, elevation:view==="cut" ? 38 : 47, zoom:1, x:0, y:0 };
}

// Include the closest visible part of a nearby line, without fitting its
// entire district clipping window and shrinking the lot out of view.
export function recordAnchor({frame,mid}: Landscape, record: RecordLine) {
  let closest: XY | undefined, best = Infinity;
  for (const line of frame.paths(record)) for (let i=0;i<line.length;i++) {
    const point = i ? nearestOnSegment(mid,line[i-1],line[i]) : line[0];
    const distance = Math.hypot(point[0]-mid[0],point[1]-mid[1]);
    if (distance<best) { closest=point; best=distance; }
  }
  return closest;
}

export function crossingPaths({frame}:Landscape,record:RecordLine) {
  const parts:XY[][]=[];
  relation(frame.paths(record),frame.lots,(a,b)=>{
    const previous=parts.at(-1),end=previous?.at(-1);
    if (previous && end && Math.hypot(a[0]-end[0],a[1]-end[1])<1e-7) previous.push(b);
    else parts.push([a,b]);
  });
  return parts;
}

/** An orthographic camera in east, north, AHD metres. Only Cutaway adds
 * screen-space separation, so a graphic gap can never be read as a depth. */
export function projection(scene: Landscape, size: Size, camera: Camera, context: XYZ[] = [], anchors: XY[] = [], parts:XY[][] = []) {
  const {view,zoom,x,y} = camera;
  const angle = view==="plan" ? 0 : camera.yaw*rad;
  const elevation = view==="plan" ? Math.PI/2 : camera.elevation*rad;
  const cos = Math.cos(angle), sin = Math.sin(angle), up = Math.cos(elevation), far = Math.sin(elevation);
  const {width,height} = size;
  const gap = view==="cut" ? Math.min(height*.265,130)*zoom : 0;
  const transform = ([x,y]:XY,z:number):XY => [
    x*cos-y*sin,-(x*sin+y*cos)*far-(z-scene.min)*up,
  ];
  // Fit the measured portion in plan coordinates. At least 18 m of
  // context keeps a few centimetres of edge overlap in perspective.
  const crossing=view==="plan" && camera.fitLine && parts.length ? parts : undefined;
  const extent = (crossing ? crossing.flat() : scene.points.concat(anchors)).map(p=>transform(p,scene.height(p)));
  const xs = extent.map(p=>p[0]), ys = extent.map(p=>p[1]);
  let l = Math.min(...xs), r = Math.max(...xs), t = Math.min(...ys), b = Math.max(...ys);
  if (crossing) {
    const dx=Math.max(2,(18-r+l)/2),dy=Math.max(2,(18-b+t)/2);
    l-=dx; r+=dx; t-=dy; b+=dy;
  }
  if (view!=="plan") {
    t -= Math.min(5,scene.span*.12)*up;
    for (const [x,y,z] of context) {
      const [u,v] = transform([x,y],z);
      l = Math.min(l,u); r = Math.max(r,u);
      t = Math.min(t,v); b = Math.max(b,v);
    }
  }
  const scale = Math.max(.001,Math.min((width-(width<520?64:114))/Math.max(1,r-l),
    (height-(height<390?84:110)-gap/zoom)/Math.max(1,b-t)))*zoom;
  const cx = width/2+x-(l+r)*scale/2;
  const cy = height/2+y-(t+b)*scale/2-gap/2+6;
  const point = (p:XY,z = scene.height(p)):XY => {
    const [u,v] = transform(p,z);
    return [cx+u*scale,cy+v*scale];
  };
  const deck = (p:XY):XY => {
    const [u,v] = point(p,scene.min);
    return [u,v+gap];
  };
  const depth = ([x,y,z]:XYZ) => -(x*sin+y*cos)*up+(z-scene.min)*far;
  const flat = ([x,y]:XY):XY => [(x-cx)/scale,(cy-y)/scale];
  return { point,deck,depth,flat,scale,gap,angle,size,view,up,crossing };
}

/** Centre an editable proposal in the north-up view with room for handles.
 * Recompute from home so repeated clicks never multiply the magnification. */
export function fitSketch(scene: Landscape, size: Size, ring: XY[]): Camera {
  const camera = home(scene,"plan");
  if (!ring.length || !size.width || !size.height) return camera;
  const lens = projection(scene,size,camera);
  const points = ring.map(p=>lens.point(p));
  const x = points.map(p=>p[0]), y = points.map(p=>p[1]);
  const left = Math.min(...x), right = Math.max(...x), top = Math.min(...y), bottom = Math.max(...y);
  const zoom = Math.max(1,Math.min(6,size.width*.58/(right-left),size.height*.5/(bottom-top)));
  return {...camera,zoom,x:zoom*(size.width-left-right)/2,y:zoom*((size.height-top-bottom)/2+6)};
}

function lit(corners: XYZ[], kind: "tree" | "wall" | "roof") {
  const [p,q,r] = corners;
  const [a,b,c] = q.map((v,i) => v-p[i]), [d,e,f] = r.map((v,i) => v-p[i]);
  const x = b*f-c*e, y = c*d-a*f, z = a*e-b*d;
  const dot = (-.46*x+.51*y+.72*z)/(Math.hypot(x,y,z)||1);
  if (kind==="tree") return `hsl(${148-dot*12} 31% ${42+dot*17}%)`;
  if (kind==="roof") return `hsl(199 20% ${37+(z<0 ? -dot : dot)*24}%)`;
  return `hsl(43 22% ${81+dot*14}%)`;
}

export function roofFaces(scene: Landscape, model?: Model): Face[] {
  if (!model || model.baseAhd==null || !scene.grid) return [];
  const lonLat = roofLonLat(model.origin);
  const base = model.baseAhd;
  const vertices: XYZ[] = model.points.map(([x,y,z]) => [...scene.frame.local(lonLat([x,y])),base+z]);
  const faces: Face[] = [];
  for (const kind of ["walls","roof"] as const) {
    const indices = model.groups[kind];
    for (let i=0;i+2<indices.length;i+=3) {
      const corners = indices.slice(i,i+3).map(j => vertices[j]);
      faces.push({corners,colour:lit(corners,kind==="walls"?"wall":"roof")});
    }
  }
  return faces;
}

export function crownModels(scene: Landscape, features: Feature<Polygon>[]) {
  return features.filter(f => f.properties?.kind==="tree").map(f => {
    const [ring,...holes] = f.geometry.coordinates.map(r => r.slice(0,-1).map(scene.frame.local));
    const p = f.properties;
    const mesh = p?.height && scene.grid ? treeSurfaces(ring,{
      base_m:0, height_m:p.height, height_source:p.source, height_verified:false, width_m:p.width,
      length_m:p.length, area_m2:p.area, rotation_deg:0, color:"#558963",
    },holes,"map") : null;
    const base = mesh && at(scene.grid,mesh.anchor);
    const faces: Face[] = [];
    if (mesh && base!=null) {
      const {positions} = mesh;
      for (let i=0;i<positions.length;i+=9) {
        const corners:XYZ[] = [];
        for (let j=i;j<i+9;j+=3) corners.push([positions[j],positions[j+1],positions[j+2]+base]);
        faces.push({corners,colour:lit(corners,"tree")});
      }
    }
    const stem = mesh && base!=null ? { centre:mesh.anchor, base, top:base+mesh.trunk_height, radius:mesh.trunk_radius } : null;
    return { ring,holes,faces,stem };
  });
}
