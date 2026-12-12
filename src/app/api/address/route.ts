import { NextRequest, NextResponse } from "next/server";
import { addressDetails, resolveAddress } from "@/lib/address-details";

export const dynamic = "force-dynamic";

export async function GET(request: NextRequest) {
  const params = request.nextUrl.searchParams;
  const respond = (body: unknown, status: number) =>
    NextResponse.json(body, { status, headers: { "Cache-Control": "no-store" } });
  try {
    const result = resolveAddress(params);
    if ("error" in result) return respond({ error:result.error },result.status);
    return respond(await addressDetails(result.address, params.get("units") === "all", result.district), 200);
  } catch {
    return respond({ error: "The address register could not be read." }, 503);
  }
}
