import { NextRequest, NextResponse } from "next/server";
import { resolveAddress } from "@/lib/address-details";
import { propertyData, registerPreview } from "@/lib/explorer/property";

export const dynamic = "force-dynamic";

export async function GET(request: NextRequest) {
  const params = request.nextUrl.searchParams;
  const send = (body: unknown, status = 200) => NextResponse.json(body, {
    status, headers: { "Cache-Control": "private, no-store" },
  });
  try {
    const result = resolveAddress(params);
    if ("error" in result) return send({ error:result.error },result.status);
    const { address,district } = result;
    return send(params.get("preview")==="1" ? registerPreview(address,district) : await propertyData(address,request.signal,district));
  } catch {
    return send({ error:"The property data could not be read. Please try again." }, 503);
  }
}
