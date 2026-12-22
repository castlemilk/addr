import { Ray, Triangle, Vector3 } from "three";
import type { Solid, roofFacets } from "../roof-solid";
import { reach, type Field } from "./grid";
import { sunPosition } from "./simulate";
import type { ScreenMesh } from "./study";

type Facets = ReturnType<typeof roofFacets>;
type Placement = {dx:number;dy:number;scale:number};
const rad = Math.PI/180;

// Project the bounds first so distant meshes rarely require a triangle test.
function bounded(mesh:ScreenMesh) {
  const {positions:p,base}=mesh;
  let x0=Infinity,x1=-Infinity,y0=Infinity,y1=-Infinity,z0=Infinity,z1=-Infinity;
  for (let i=0;i<p.length;i+=3) {
    x0=Math.min(x0,p[i]); x1=Math.max(x1,p[i]);
    y0=Math.min(y0,p[i+1]); y1=Math.max(y1,p[i+1]);
    z0=Math.min(z0,p[i+2]); z1=Math.max(z1,p[i+2]);
  }
  return {...mesh,x:(x0+x1)/2,y:(y0+y1)/2,z:base+(z0+z1)/2,dx:(x1-x0)/2,dy:(y1-y0)/2,dz:(z1-z0)/2};
}

type Receiver = {point:Vector3;normal:Vector3;weight:number;facet:number};
export const sunStepMinutes = 1;
const intervals = 9*60/sunStepMinutes;
const bins = 19;

// Project sample points into the plane facing the sun. A ray intersects an
// occluder exactly when its projection is inside that triangle and the triangle
// is closer to the sun. The grid narrows the candidate list only. It does not
// pixelate a roof, join neighbouring crowns or round the point coordinates.
class Projection {
  private first = new Int32Array();
  private next:Int32Array;
  private u:Float64Array;
  private v:Float64Array;
  private scale=1;
  private cols=0;
  private rows=0;
  private left=0;
  private bottom=0;
  private right=0;
  private top=0;
  private high=0;
  private east=0;
  private north=0;
  private up=0;
  private horizontal=0;
  private low=0;
  // 0 shaded even without trees, 1 shaded only by a tree, 2 sunlit.
  readonly clear:Uint8Array;

  constructor(private points:Receiver[]) {
    const n=points.length;
    this.next=new Int32Array(n);
    this.u=new Float64Array(n);
    this.v=new Float64Array(n);
    this.clear=new Uint8Array(n);
  }
  project(field:Field,high:number,azimuth:number,altitude:number) {
    const {u,v,next,points,clear}=this;
    const east=this.east=Math.sin(azimuth),north=this.north=Math.cos(azimuth);
    const up=this.up=Math.sin(altitude),horizontal=this.horizontal=Math.cos(altitude);
    const ray=new Ray(new Vector3(),new Vector3(east*horizontal,north*horizontal,up));
    const limit=reach/horizontal;
    let left=Infinity,right=-Infinity,bottom=Infinity,top=-Infinity,low=Infinity,highest=-Infinity;
    for (let i=0;i<points.length;i++) {
      const {point,normal}=points[i];
      clear[i]=0;
      if (normal.dot(ray.direction)<=0) continue;
      if (point.z<=high) {
        ray.origin.copy(point);
        if (terrainBlocks(field,ray,limit,high)) continue;
      }
      clear[i]=2;
      const x=u[i]=point.x*north-point.y*east;
      const y=v[i]=(point.x*east+point.y*north)*up-point.z*horizontal;
      low=Math.min(low,point.z); highest=Math.max(highest,point.z);
      left=Math.min(left,x); right=Math.max(right,x);
      bottom=Math.min(bottom,y); top=Math.max(top,y);
    }
    if (low===Infinity) return false;
    this.right=right; this.top=top; this.high=highest;
    this.left=left; this.bottom=bottom; this.low=low;
    const scale=this.scale=Math.min(2.5,512/Math.max(right-left,top-bottom));
    const cols=this.cols=Math.floor((right-left)*scale)+1;
    const rows=this.rows=Math.floor((top-bottom)*scale)+1;
    if (this.first.length<cols*rows) this.first=new Int32Array(cols*rows*2);
    // Each cell holds the head of a list of sample indices. This reuses
    // two buffers over a full day instead of allocating one list per cell.
    this.first.fill(-1,0,cols*rows);
    for (let i=0;i<points.length;i++) {
      if (!clear[i]) continue;
      const bin=Math.floor((u[i]-left)*scale)+cols*Math.floor((v[i]-bottom)*scale);
      next[i]=this.first[bin];
      this.first[bin]=i;
    }
    return true;
  }

  mask(mesh:ReturnType<typeof bounded>) {
    const {u,v,first,next,clear,points,north,east,up,horizontal,scale,cols,rows,left,bottom,low}=this;
    const {kind,positions:p,base}=mesh;
    const state=kind==="tree" ? 1 : 0;
    const limit=reach*up/horizontal, epsilon=.001*up;
    if (mesh.z+mesh.dz<low || mesh.z-mesh.dz>this.high+limit) return;
    const midU=mesh.x*north-mesh.y*east, rU=mesh.dx*Math.abs(north)+mesh.dy*Math.abs(east);
    if (midU+rU<left || midU-rU>this.right) return;
    const midV=(mesh.x*east+mesh.y*north)*up-mesh.z*horizontal;
    const rV=(mesh.dx*Math.abs(east)+mesh.dy*Math.abs(north))*up+mesh.dz*horizontal;
    if (midV+rV<bottom || midV-rV>this.top) return;
    for (let i=0;i<p.length;i+=9) {
      const az=p[i+2]+base,bz=p[i+5]+base,cz=p[i+8]+base;
      if (Math.max(az,bz,cz)<=low) continue;
      const ax=p[i]*north-p[i+1]*east,bx=p[i+3]*north-p[i+4]*east,cx=p[i+6]*north-p[i+7]*east;
      const x0=Math.max(0,Math.floor((Math.min(ax,bx,cx)-left)*scale));
      if (x0>=cols) continue;
      const x1=Math.min(cols-1,Math.floor((Math.max(ax,bx,cx)-left)*scale));
      if (x1<0) continue;
      const ay=(p[i]*east+p[i+1]*north)*up-az*horizontal;
      const by=(p[i+3]*east+p[i+4]*north)*up-bz*horizontal;
      const cy=(p[i+6]*east+p[i+7]*north)*up-cz*horizontal;
      const y0=Math.max(0,Math.floor((Math.min(ay,by,cy)-bottom)*scale));
      if (y0>=rows) continue;
      const y1=Math.min(rows-1,Math.floor((Math.max(ay,by,cy)-bottom)*scale));
      if (y1<0) continue;
      const det=(by-cy)*(ax-cx)+(cx-bx)*(ay-cy);
      if (Math.abs(det)<1e-12) continue;
      for (let y=y0;y<=y1;y++) for (let x=x0;x<=x1;x++) {
        for (let j=first[x+y*cols];j>=0;j=next[j]) {
          if (clear[j]<=state) continue;
          const du=u[j]-cx,dv=v[j]-cy;
          const a=((by-cy)*du+(cx-bx)*dv)/det;
          if (a<0 || a>1) continue;
          const b=((cy-ay)*du+(ax-cx)*dv)/det;
          if (b<0 || a+b>1) continue;
          // Depth measured vertically along the ray. The 1 mm near plane
          // excludes surface contact including sub-mm joins in the mesh.
          const dz=cz+a*(az-cz)+b*(bz-cz)-points[j].point.z;
          if (dz>epsilon && dz<=limit) clear[j]=state;
        }
      }
    }
  }
}

// Traverse the ground cells from the sample's actual x,y rather than moving
// the roof sample to a grid centre. The caller first checks full ray coverage.
function terrainBlocks(field:Field,{origin,direction}:Ray,limit:number,high:number) {
  const {frame:{west,north,step},stride,margin,ground} = field;
  const x = (origin.x-west)/step+margin, y = (north-origin.y)/step+margin;
  const dx = direction.x, dy = -direction.y;
  let col = Math.floor(x), row = Math.floor(y), t = 0;
  const sx = step/Math.abs(dx), sy = step/Math.abs(dy);
  let tx = dx===0 ? Infinity : (dx>0 ? col+1-x : x-col)*sx;
  let ty = dy===0 ? Infinity : (dy>0 ? row+1-y : y-row)*sy;
  while (t<limit) {
    const z=origin.z+t*direction.z;
    if (z>high) break;
    if (ground[row*stride+col]>=z) return true;
    t = Math.min(tx,ty);
    if (tx<=t) { tx+=sx; col+=Math.sign(dx); }
    if (ty<=t) { ty+=sy; row+=Math.sign(dy); }
  }
  return false;
}

function period() {
  return {hours:0,withoutTreesHours:0,areaM2:Array<number>(bins).fill(0),withoutTreesM2:Array<number>(bins).fill(0)};
}

// Bisect the longest edge so thin triangles along eaves are sampled along
// their length too. Each centroid carries the exact area of its piece.
function quadrature(a:Vector3,b:Vector3,c:Vector3,area:number,maxArea:number,visit:(p:Vector3,m2:number)=>void) {
  const ab = a.distanceToSquared(b), bc = b.distanceToSquared(c), ca = c.distanceToSquared(a);
  const longest = Math.max(ab,bc,ca);
  if (area<=maxArea && longest<=maxArea*9) {
    visit(new Vector3().add(a).add(b).add(c).multiplyScalar(1/3),area);
    return;
  }
  const [p,q,r] = longest===ab ? [a,b,c] : longest===bc ? [b,c,a] : [c,a,b];
  const mid = p.clone().lerp(q,.5);
  quadrature(p,mid,r,area/2,maxArea,visit);
  quadrature(mid,q,r,area/2,maxArea,visit);
}

export function roofLight(field:Field,meshes:ScreenMesh[],solid:Solid,facets:Facets,
  {dx,dy,scale}:Placement) {
  const building = meshes.find(m=>m.kind==="selected");
  if (!building || !facets.length) return;
  const {west,north,cols,rows,step} = field.frame;
  const points = solid.points.map(([x,y,z])=>new Vector3(dx+x*scale,dy+y*scale,building.base+z*scale));
  const buffer = field.margin*step-reach;
  if (points.some(p=>p.x<west-buffer || p.x>west+cols*step+buffer ||
    p.y>north+buffer || p.y<north-rows*step-buffer)) return;

  const sites:Receiver[]=[];
  const outputs=facets.map(({triangles,surfaceM2,pitchDegrees,bearing},facet)=>{
    const begin=sites.length;
    // Refine small hips without oversampling large roof planes. A uniform
    // 0.25 m² target missed partially shaded areas on the shorter faces.
    const maxArea=Math.max(.02,Math.min(.25,surfaceM2/480));
    for (const triangle of triangles) {
      const at=(i:number)=>points[solid.groups.roof[triangle*3+i]];
      const face=new Triangle(at(0),at(1),at(2));
      const normal=face.getNormal(new Vector3());
      quadrature(face.a,face.b,face.c,face.getArea()/(scale*scale),maxArea,(point,weight)=>{
        sites.push({point,weight,facet,normal});
      });
    }
    return {triangles,surfaceM2,pitchDegrees,bearing,samples:sites.length-begin,summer:period(),winter:period()};
  });

  const screens=meshes.map(bounded);
  const map=new Projection(sites);
  const high=field.ground.reduce((a,b)=>Math.max(a,b),-Infinity);
  for (const season of ["summer","winter"] as const) {
    const on=new Uint16Array(sites.length),off=new Uint16Array(sites.length);
    for (let step=0;step<=intervals;step++) {
      const {azimuth,altitude}=sunPosition(field.frame.origin,season,8+step*sunStepMinutes/60);
      if (altitude<=0 || !map.project(field,high,azimuth*rad,altitude*rad)) continue;
      for (const screen of screens) map.mask(screen);
      // A tick is half a sample interval. Integrate the endpoints once.
      const ticks=step===0 || step===intervals ? 1 : 2;
      for (let j=0;j<sites.length;j++) {
        if (map.clear[j]===2) on[j]+=ticks;
        if (map.clear[j]) off[j]+=ticks;
      }
    }
    for (let i=0;i<sites.length;i++) {
      const {facet,weight}=sites[i];
      const result=outputs[facet][season];
      // Keep exact means before grouping by half-hour thresholds. The API
      // stays small and every threshold in the UI falls on a bin boundary.
      const withTrees=on[i]*sunStepMinutes/120;
      const withoutTrees=off[i]*sunStepMinutes/120;
      result.hours+=weight*withTrees;
      result.withoutTreesHours+=weight*withoutTrees;
      result.areaM2[Math.floor(withTrees*2)]+=weight;
      result.withoutTreesM2[Math.floor(withoutTrees*2)]+=weight;
    }
    for (const output of outputs) {
      const value=output[season];
      value.hours=Math.min(9,value.hours/output.surfaceM2);
      value.withoutTreesHours=Math.min(9,value.withoutTreesHours/output.surfaceM2);
    }
  }
  return outputs;
}
