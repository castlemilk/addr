import { NextRequest, NextResponse } from "next/server";
import { reverseGeocode } from "@/lib/geo-engine";
import { districtNearby } from "@/lib/address-catalogue";
import { includeDistrict } from "@/lib/address-matches";

export const dynamic = "force-dynamic";

export async function GET(request: NextRequest) {
  const searchParams = request.nextUrl.searchParams;
  const latStr = searchParams.get("lat");
  const lonStr = searchParams.get("lon");
  const radiusStr = searchParams.get("radius");

  if (!latStr || !lonStr) {
    return NextResponse.json(
      { error: "Missing required query parameters: 'lat' and 'lon'" },
      { status: 400 }
    );
  }

  const lat = Number(latStr.trim() || NaN);
  const lon = Number(lonStr.trim() || NaN);
  const maxRadiusMeters = radiusStr ? Number(radiusStr) : 300;

  if (!(Math.abs(lat)<=90 && Math.abs(lon)<=180 && Number.isFinite(maxRadiusMeters) && maxRadiusMeters>0)) {
    return NextResponse.json(
      { error: "Invalid coordinates format for 'lat' or 'lon'" },
      { status: 400 }
    );
  }

  try {
    const result = reverseGeocode(lat, lon, { maxRadiusMeters });
    const extra = districtNearby({lat,lon},maxRadiusMeters,8);
    return NextResponse.json(includeDistrict(result,extra,maxRadiusMeters),{headers:{"Cache-Control":"private, no-store"}});
  } catch (err: unknown) {
    console.error("Reverse geocoding error:", err);
    return NextResponse.json(
      { error: err instanceof Error ? err.message : "Failed to reverse geocode" },
      { status: 500 }
    );
  }
}
