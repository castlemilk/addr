import { NextRequest, NextResponse } from "next/server";
import { getNearby } from "@/lib/geo-engine";
import { districtNearby } from "@/lib/address-catalogue";
import { closestAddresses } from "@/lib/address-matches";

export const dynamic = "force-dynamic";

export async function GET(request: NextRequest) {
  const params=request.nextUrl.searchParams;
  const lat=Number(params.get("lat")?.trim() || NaN),lon=Number(params.get("lon")?.trim() || NaN);
  const radius=Number(params.get("radius") ?? 400),limit=Number(params.get("limit") ?? 50);
  const send=(value:unknown,status=200)=>NextResponse.json(value,{status,headers:{"Cache-Control":"private, no-store"}});
  if (!(Math.abs(lat)<=90 && Math.abs(lon)<=180 && Number.isFinite(radius) && radius>0 && Number.isSafeInteger(limit) && limit>0)) {
    return send({error:"Choose valid coordinates, a distance and a result count."},400);
  }
  try {
    const district=districtNearby({lat,lon},radius,limit);
    if (params.get("source")==="district") return send({ addresses:district });
    const local=getNearby(lat,lon,radius,limit);
    return send({places:local.places,addresses:closestAddresses(local.addresses,district,limit)});
  } catch {
    return send({error:"Nearby records are unavailable."},503);
  }
}
