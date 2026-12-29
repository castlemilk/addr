/** Ground, independent of camera depth, eaves, tree height and crown relief. */
export type GroundPoint = [number,number];
export type Transect = {
  ends:[GroundPoint, GroundPoint];
  length:number;
  samples:number[];
  street:string | null;
};
export type SiteElevation = {
  version:string;
  low:number;
  high:number;
  mean:number;
  grade:number;
  bearing:number | null;
  profiles:Transect[];
  contours:{ z:number; lines:GroundPoint[][] }[];
};

export const ELEVATION_SOURCE = "https://discover.data.vic.gov.au/dataset/vicmap-elevation-1-5-contours-relief";
export const ELEVATION_CREDIT = "Vicmap Elevation © State of Victoria, Department of Transport and Planning, CC BY 4.0";
export const ELEVATION_NOTE = "Estimated from 1970s–80s contours and spot heights. Earthworks since then may have changed the ground.";
export const ELEVATION_ZOOM = 16;
export const GROUND_WORLD = 256 * 2 ** ELEVATION_ZOOM;

export function downhill(bearing:number | null) {
  if (bearing == null) return undefined;
  return ["N","NNE","NE","ENE","E","ESE","SE","SSE","S","SSW","SW","WSW","W","WNW","NW","NNW"][Math.round(bearing / 22.5) % 16];
}

/** The same way in words, for a sentence. Eight of them are as fine as anyone says aloud. */
export function towards(bearing:number | null) {
  if (bearing == null) return undefined;
  return ["north","north-east","east","south-east","south","south-west","west","north-west"][Math.round(bearing / 45) % 8];
}

export function activeProfile(site:SiteElevation | undefined, selected?:string) {
  return site?.profiles.find((_,i)=>selected==="profile-"+i) ?? site?.profiles[0];
}

export function profileDrop(profile: Transect) {
  return profile.samples[0] - profile.samples[profile.samples.length - 1];
}

export type Centre = { lat:number; lon:number };
export type GroundGrid = {
  /** Global Web Mercator pixel indices of the first sample, north-west corner. */
  x:number; y:number; size:number; values:Int16Array;
};
export type Ground = (east:number,north:number) => number | null;
export const NO_GROUND = -32768;

export function groundPixel({lon,lat}:Centre) {
  return {
    x: (lon+180) * GROUND_WORLD / 360,
    y: (1-Math.asinh(Math.tan(lat*Math.PI/180))/Math.PI) * GROUND_WORLD / 2,
    step: 40075016.686 * Math.cos(lat * Math.PI/180) / GROUND_WORLD,
  };
}

/** Centimetre samples may straddle tile edges. All four must be observed. */
export function interpolateGround(a:number,b:number,c:number,d:number,x:number,y:number):number|null {
  if (Math.min(a,b,c,d)===NO_GROUND) return null;
  const top=a+(b-a)*x, bottom=c+(d-c)*x;
  return (top+(bottom-top)*y)/100;
}

/** One interpolation rule for a corrected roof, its neighbours and the Studio photo.
 * Pixels are centred at half-integers. Rows increase south, scene Y increases north. */
export function localGround(grid: GroundGrid, origin:Centre): Ground {
  const {x,y,step}=groundPixel(origin);
  const cx=x-grid.x-.5, cy=y-grid.y-.5;
  const {size,values}=grid;
  return (east,north) => {
    const u=cx+east/step, v=cy-north/step;
    if (!(u>=0 && v>=0 && u<size-1 && v<size-1)) return null;
    const i=Math.floor(u), j=Math.floor(v), k=j*size+i;
    const a=values[k], b=values[k+1], c=values[k+size], d=values[k+size+1];
    return interpolateGround(a,b,c,d,u-i,v-j);
  };
}

/** Use a single datum for every roof plane and its fixtures. Extend the walls
 * to meet the low side. The ground under a roof never tilts its ridges. */
export function foundation(ground:Ground, ring:GroundPoint[], eave:number) {
  let max=-Infinity, min=Infinity, total=0, count=0;
  for (let i=0;i<ring.length;i++) {
    const [x,y]=ring[i], [nx,ny]=ring[(i+1)%ring.length];
    const steps=Math.max(1,Math.ceil(Math.hypot(nx-x,ny-y)/2));
    for (let j=0;j<steps;j++) {
      const z=ground(x+(nx-x)*j/steps,y+(ny-y)*j/steps);
      if (z==null) return null;
      total+=z; count++;
      min=Math.min(min,z); max=Math.max(max,z);
    }
  }
  if (!count) return null;
  return { base:Math.max(total/count,max-eave+.3), min, max };
}

export async function loadGround(origin: Centre, width:number, version:string, signal:AbortSignal): Promise<GroundGrid | null> {
  if (width>1100) return null;
  const params=new URLSearchParams({ v:version, lon:String(origin.lon),lat:String(origin.lat),width:String(Math.ceil(width)) });
  const response=await fetch("/api/map/elevation?"+params,{signal});
  if (!response.ok) return null;
  return decodeGround(await response.arrayBuffer());
}

export function decodeGround(buffer:ArrayBuffer):GroundGrid | null {
  if (buffer.byteLength%2!==0) return null;
  const raw = new Int16Array(buffer);
  const view = new DataView(raw.buffer);
  if (raw.length<6) return null;
  const size=view.getInt32(8,true);
  if (size<2 || raw.length!==6+size*size) return null;
  return {x:view.getInt32(0,true), y:view.getInt32(4,true), size, values:raw.subarray(6)};
}
