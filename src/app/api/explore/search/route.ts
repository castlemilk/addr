import { NextRequest, NextResponse } from "next/server";
import { addressSuggestions } from "@/lib/address-catalogue";

export const dynamic = "force-dynamic";

/** Share verified address candidates with landing, map and Explorer. The
 * geometry is small enough to draw in the list without fetching scene images. */
export function GET(request: NextRequest) {
  const params=request.nextUrl.searchParams;
  const query=(params.get("q") ?? "").trim();
  const send = (results:unknown[],status=200) => NextResponse.json({results},{status,headers:{"Cache-Control":"private, no-store"}});
  if (query.length>128) return send([],400);
  if (!query && params.get("suggest")!=="1") return send([]);
  const point = params.has("lat") || params.has("lon")
    ? { lat:Number(params.get("lat")?.trim() || NaN),lon:Number(params.get("lon")?.trim() || NaN) } : undefined;
  if (point && !(Math.abs(point.lat)<=85 && Math.abs(point.lon)<=180)) return send([],400);
  try { return send(addressSuggestions(query,point)); }
  catch { return send([],503); }
}
