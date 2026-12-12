import { NextRequest, NextResponse } from "next/server";
import { areaSnapshot } from "@/lib/explorer/index-read";
import { METRICS, type Metric } from "@/lib/explorer/types";

export const dynamic = "force-dynamic";

export async function GET(request: NextRequest) {
  const params = request.nextUrl.searchParams;
  const send = (data: unknown, status = 200) => NextResponse.json(data, { status, headers: { "Cache-Control": "private, no-store" } });
  const metric = params.get("metric") ?? "strip";
  const suburb = (params.get("suburb") ?? "MOOROOLBARK").toUpperCase();
  if (!Object.hasOwn(METRICS, metric) || suburb.length > 80) return send({ error: "Choose a listed measurement and suburb." }, 400);
  try {
    const area = await areaSnapshot(metric as Metric, suburb);
    return area ? send(area) : send({ error: "Choose a suburb from the local register." }, 404);
  } catch {
    return send({ error: "The comparison index is unavailable. You can still search for an address." }, 503);
  }
}
