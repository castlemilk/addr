import { foundation, localGround, type GroundGrid, type GroundPoint } from "./elevation";
import { GRID_SIZE, type StudioFrame } from "./studio-site";

/** Reproject the bare-earth grid onto the exact aerial image window. Keep the
 * Australian Height Datum separately so local Three.js coordinates stay small. */
export function studioTerrain(frame:StudioFrame,grid:GroundGrid,eave:number) {
  const read=localGround(grid,frame);
  const values=new Float32Array(GRID_SIZE*GRID_SIZE);
  let datum=Infinity;
  const step=frame.width/(GRID_SIZE-1);
  for (let y=0;y<GRID_SIZE;y++) for (let x=0;x<GRID_SIZE;x++) {
    const z=read(x*step-frame.width/2,frame.width/2-y*step);
    if (z==null) return null;
    values[y*GRID_SIZE+x]=z;
    datum=Math.min(datum,z);
  }
  datum=Math.floor(datum);
  for (let i=0;i<values.length;i++) values[i]-=datum;
  const ring=frame.footprint?.ring.map(([u,v]):GroundPoint=>[(u-.5)*frame.width,(.5-v)*frame.width]);
  const pad=foundation(read,ring?.length ? ring : [[0,0]],eave);
  if (!pad) return null;
  return { grid, datum, values, base:pad.base-datum, variation:pad.max-pad.min };
}
export type StudioGround = NonNullable<ReturnType<typeof studioTerrain>>;
