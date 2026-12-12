import { NextRequest, NextResponse } from "next/server";
import { search } from "@/lib/geo-engine";
import { addressSuggestions } from "@/lib/address-catalogue";
import { combineMatches } from "@/lib/address-matches";

export const dynamic = "force-dynamic";

export async function GET(request: NextRequest) {
  const params=request.nextUrl.searchParams;
  const q=params.get("q")?.trim() ?? "";
  const send=(results:unknown[],status=200)=>NextResponse.json({results},{status,headers:{"Cache-Control":"private, no-store"}});
  if (!q) return send([]);
  const limit=Number(params.get("limit") ?? 15);
  const point=params.has("lat") || params.has("lon")
    ? {lat:Number(params.get("lat")?.trim() || NaN),lon:Number(params.get("lon")?.trim() || NaN)} : undefined;
  if (q.length>128 || !Number.isSafeInteger(limit) || limit<1 ||
      (point && !(Math.abs(point.lat)<=90 && Math.abs(point.lon)<=180))) return send([],400);
  try {
    const exact=addressSuggestions(q,point);
    const results=search(q,{ ...point,limit });
    return send(combineMatches(q,exact,results).slice(0,limit));
  } catch {
    return send([],503);
  }
}
