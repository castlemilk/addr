import type { Geometry } from "geojson";
import type { Shape } from "../explorer/types";
import type { XY } from "./geometry";
import type { Setbacks } from "./types";

type WaterMeasure = {
  coverage?: boolean;
  distance?: (a: XY, b: XY) => number;
};

const closeRings = (poly:Shape) => poly.map(r=>[...r,r[0]]);
// GEOS operates in the register's local metres. Use a common micron grid for
// overlays so a point on a shared boundary cannot turn into a spurious island.
const grid = 1e-6;

function polygons(g:Geometry):Shape[] {
  if (g.type==="GeometryCollection") return g.geometries.flatMap(polygons);
  // A control can leave only a point or a line. Neither contributes land area.
  if (g.type!=="MultiPolygon" && g.type!=="Polygon") return [];
  const components = g.type==="Polygon" ? [g.coordinates] : g.coordinates;
  return components.map(poly=>poly.map((ring,index)=>{
    const points = ring.slice(0,-1) as XY[];
    // GeoJSON shells are counterclockwise, holes clockwise.
    const area = points.reduce((sum,[x,y],i)=>{
      const q = points[(i+1)%points.length];
      return sum+x*q[1]-y*q[0];
    },0);
    return (area>0)===(index===0) ? points : points.reverse();
  }));
}

async function initialise() {
  const [{default:init},{geojsonToGeosGeom,geosGeomToGeojson}] = await Promise.all([
    import("geos-wasm"), import("geos-wasm/helpers"),
  ]);
  const engine = await init();
  function workspace() {
    const owned:number[] = [];
    function track(pointer:number) {
      if (!pointer) throw Error("Could not calculate this sketch area.");
      owned.push(pointer);
      return pointer;
    }
    const read = (g:Geometry) => track(geojsonToGeosGeom(g,engine));
    const buffer = (g:number,distance:number)=>track(engine.GEOSBuffer(g,distance,192));
    const subtract = (a:number,b:number)=>track(engine.GEOSDifferencePrec(a,b,grid));
    function shapes(pointer:number) {
      if (engine.GEOSisEmpty(pointer)===1) return [];
      if (engine.GEOSisValid(pointer)!==1) throw Error("The remaining outline failed its geometry check.");
      return polygons(geosGeomToGeojson(pointer,engine) as Geometry);
    }
    return {read,buffer,subtract,shapes,track,dispose:()=>owned.forEach(p=>engine.GEOSGeom_destroy(p))};
  }

  function calculate(lot:Shape[], streets:XY[][], avoid:Shape[], {setbackM,streetSetbackM}:Setbacks) {
    const {read,buffer,subtract,shapes,track,dispose} = workspace();
    try {
      let land = read({type:"MultiPolygon",coordinates:lot.map(closeRings)});
      if (setbackM) land = buffer(land,-setbackM);
      if (streetSetbackM>setbackM) {
        const edges = read({type:"MultiLineString",coordinates:streets});
        land = subtract(land,buffer(edges,streetSetbackM));
      }
      const interior = shapes(land);
      if (!avoid.length || !interior.length) return {interior,remaining:interior};
      const exclusions = read({type:"GeometryCollection",geometries:avoid.map(poly=>({
        type:"Polygon",coordinates:closeRings(poly),
      }))});
      // Avoid snapping a completely clear outline to the overlay grid.
      // Otherwise a rotated rectangle can lose area even with no exclusions.
      if (engine.GEOSDisjoint(land,exclusions)===1) return {interior,remaining:interior};
      const union = track(engine.GEOSUnaryUnionPrec(exclusions,grid));
      return {interior,remaining:shapes(subtract(land,union))};
    } finally { dispose(); }
  }

  // Always use the full polygon, including disjoint parts and courtyard
  // boundaries. A supplied metric measures the closest pair before clipping.
  function measureSite(lot:Shape[],regions:Shape[][],features:Geometry[],window:Shape,radius:number,
    detail:boolean,{coverage,distance}:WaterMeasure={}) {
    const {read,track,shapes,dispose}=workspace();
    try {
      const site=read({type:"MultiPolygon",coordinates:lot.map(closeRings)});
      const clip=read({type:"Polygon",coordinates:closeRings(window)});
      const portions=regions.map(region=>{
        const source=read({type:"MultiPolygon",coordinates:region.map(closeRings)});
        return shapes(track(engine.GEOSIntersection(site,source)));
      });
      let union=0;
      const assets=features.map(feature=>{
        const target=read(feature);
        const pair=nearest(site,target);
        const [a,b]=pair;
        const distanceM=distance ? distance(a,b) : Math.hypot(a[0]-b[0],a[1]-b[1]);
        if (!Number.isFinite(distanceM) || distanceM<0) throw Error("Invalid site distance.");
        if (distanceM>radius) return;
        const area=feature.type==="Polygon" || feature.type==="MultiPolygon";
        const outline=detail && area ? shapes(track(engine.GEOSIntersection(clip,target))) : [];
        let overlap:Shape[]|undefined;
        if (coverage && area) {
          const hit=distanceM===0 ? track(engine.GEOSIntersection(site,target)) : 0;
          overlap=hit ? shapes(hit) : [];
          if (overlap.length) union=union ? track(engine.GEOSUnion(union,hit)) : hit;
        }
        return {distanceM,outline,overlap,endpoints:detail && distanceM>0 ? pair : undefined};
      });
      return {portions,assets,combined:union ? shapes(union) : []};
    } finally {
      dispose();
    }
  }

  function nearest(origin:number, options:number):[XY,XY] {
    const pair = engine.GEOSNearestPoints(origin,options);
    if (!pair) throw Error("No candidate position.");
    const memory = engine.Module._malloc(16);
    try {
      const point=(i:number):XY=>{
        if (!memory || !engine.GEOSCoordSeq_getXY(pair,i,memory,memory+8)) throw Error("Could not read a position.");
        return [engine.Module.getValue(memory,"double"),engine.Module.getValue(memory+8,"double")];
      };
      return [point(0),point(1)];
    } finally {
      engine.Module._free(memory);
      engine.GEOSCoordSeq_destroy(pair);
    }
  }

  // A point p in the sketch allows translations t where p+t is in the
  // remaining area. Intersect those translated areas, then test the entire
  // polygon. A courtyard or concave edge can invalidate a vertex-only fit.
  function fit(remaining:Shape[], sketch:XY[]) {
    if (!remaining.length || sketch.length<3) return;
    const {read,buffer,subtract,shapes,track,dispose} = workspace();
    try {
      const allowed = read({type:"MultiPolygon",coordinates:remaining.map(closeRings)});
      const origin = track(engine.GEOSGeom_createPointFromXY(0,0));
      // A tenth of a millimetre guards against rounding across an edge on WGS84 export.
      const inset = shapes(buffer(allowed,-.0001));
      if (!inset.length) return;
      let options = 0;
      function constrain([x,y]:XY) {
        const coords = inset.map(poly=>closeRings(poly).map(ring=>ring.map(([a,b])=>[a-x,b-y])));
        const possible = read({type:"MultiPolygon",coordinates:coords});
        options = options ? track(engine.GEOSIntersectionPrec(options,possible,grid)) : possible;
        return engine.GEOSisEmpty(options)===0;
      }
      for (const p of sketch) if (!constrain(p)) return;
      // Only return a checked placement. A failed or exhausted search makes
      // no claim that the user could not find a fit by moving or rotating.
      for (let step=0;step<32;step++) {
        const [dx,dy] = nearest(origin,options)[1];
        const points = sketch.map(([x,y]):XY=>[x+dx,y+dy]);
        const candidate = read({type:"Polygon",coordinates:closeRings([points])});
        if (engine.GEOSCovers(allowed,candidate)===1) return points;
        const outside = subtract(candidate,allowed);
        if (engine.GEOSisEmpty(outside)) return;
        const witness = track(engine.GEOSPointOnSurface(outside));
        const point = geosGeomToGeojson(witness,engine);
        if (point.type!=="Point" || !constrain([point.coordinates[0]-dx,point.coordinates[1]-dy])) return;
      }
    } finally { dispose(); }
  }

  return {calculate,fit,measureSite};
}

export type OffsetTools = Awaited<ReturnType<typeof initialise>>;
export type Calculate = OffsetTools["calculate"];
let loading:Promise<OffsetTools> | undefined;
// Leave ordinary address lookups and unmodified designs free of the WASM download.
export function loadOffsets() {
  return loading ??= initialise().catch(error=>{ loading=undefined; throw error; });
}
