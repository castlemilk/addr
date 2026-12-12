import { NextRequest, NextResponse } from "next/server";
import { readNeighbourhood } from "@/lib/map-estimates/read";

export const dynamic = "force-dynamic";

export async function GET(request: NextRequest) {
  const p = request.nextUrl.searchParams;
  const preferred = p.getAll("scene");
  const lat = Number(p.get("lat")), lon = Number(p.get("lon"));
  if (!p.get("lat")?.trim() || !p.get("lon")?.trim() || !Number.isFinite(lat) || !Number.isFinite(lon) ||
      Math.abs(lat) > 85 || Math.abs(lon) > 180 || preferred.length > 2 ||
      preferred.some(id => !/^[a-zA-Z0-9_-]{1,100}$/.test(id))) {
    return NextResponse.json({ error: "Choose a valid position and capture." }, { status: 400 });
  }
  try {
    const data = await readNeighbourhood({ lat, lon }, preferred, request.signal);
    return NextResponse.json(data, { headers: { "Cache-Control": "no-store" } });
  } catch {
    return NextResponse.json({ error: "Nearby aerial estimates are unavailable." }, { status: 503 });
  }
}
