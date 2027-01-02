import { NextRequest, NextResponse } from "next/server";
import { localityOf,resolveAddress } from "@/lib/address-details";
import { propertyContext, registerPreview } from "@/lib/explorer/property";
import { effectiveContext } from "@/lib/records/effective";
import { featureIdentity } from "@/lib/records/identity";
import { readHistory } from "@/lib/history/read";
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
    const raw=await propertyContext(address,request.signal,district,params.get("studio")==="1");
    const context=params.get("original")==="1" ? raw : await effectiveContext(raw,request.signal);
    context.data.locality=localityOf(address.uuid);
    for (const item of context.data.items) item.recordPrefix = featureIdentity(item).prefix;
    if (params.get("history")==="1") return send({...context.data,dates:await readHistory(context.data,request.signal)});
    return send(params.get("scenarios")==="1" ? {...context.data,scenarios:pack(prepare(context))} : context.data);
  } catch {
    return send({ error:"The property data could not be read. Please try again." }, 503);
  }
}
