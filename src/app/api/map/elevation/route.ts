import { NextResponse, type NextRequest } from "next/server";
import { elevationGrid, elevationTile } from "@/lib/elevation-store";
import { ELEVATION_ZOOM } from "@/lib/elevation";

export const dynamic = "force-dynamic";

export function GET(request:NextRequest) {
  const p=request.nextUrl.searchParams;
  const version=p.get("v") ?? "";
  const fail=(status:number) => NextResponse.json({error:status===400 ? "Invalid terrain request." : "Terrain unavailable."},
    {status,headers:{"Cache-Control":"no-store"}});
  if (!/^[a-f0-9]{16}$/.test(version)) return fail(400);
  const tile=p.get("tile");
  if (tile!==null) {
    if (!/^\d{2}\/\d{1,5}\/\d{1,5}$/.test(tile)) return fail(400);
    const [z,x,y]=tile.split("/").map(Number);
    if (z<ELEVATION_ZOOM-2 || z>ELEVATION_ZOOM || x>=2**z || y>=2**z) return fail(400);
    const data=elevationTile(z,x,y,version);
    return data ? new NextResponse(new Uint8Array(data),{headers:{
      "Content-Type":"image/png","Cache-Control":"public, max-age=86400, immutable",
    }}) : fail(404);
  }
  if (!["lat","lon","width"].every(k=>p.get(k)?.trim())) return fail(400);
  const lat=Number(p.get("lat")),lon=Number(p.get("lon")),width=Number(p.get("width"));
  if (!(Math.abs(lat)<=85 && Math.abs(lon)<=180 && Number.isInteger(width) && width>=1 && width<=1100)) return fail(400);
  const grid=elevationGrid({lat,lon},width,version);
  return grid ? new NextResponse(new Uint8Array(grid),{headers:{
    "Content-Type":"application/octet-stream","Cache-Control":"private, max-age=300",
  }}) : fail(404);
}
