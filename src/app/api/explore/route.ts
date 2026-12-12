import { NextRequest, NextResponse } from "next/server";
import { resolveAddress } from "@/lib/address-details";
import { propertyContext, registerPreview } from "@/lib/explorer/property";
import { pack } from "@/lib/scenarios/packet";
import { prepare } from "@/lib/scenarios/study";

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
    if (params.get("preview")==="1") return send(registerPreview(address,district));
    const context=await propertyContext(address,request.signal,district);
    return send(params.get("scenarios")==="1" ? {...context.data,scenarios:pack(prepare(context))} : context.data);
  } catch {
    return send({ error:"The property data could not be read. Please try again." }, 503);
  }
}
