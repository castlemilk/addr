import { NextRequest,NextResponse } from "next/server";
import { addressByKey,localityOf,resolveAddress } from "@/lib/address-details";

export const dynamic="force-dynamic";

/** Just the name of an address and its suburb, for the top that every page about it shares. */
export async function GET(request:NextRequest) {
  const send=(body:unknown,status=200)=>NextResponse.json(body,{status,headers:{"Cache-Control":"private, no-store"}});
  try {
    const params=request.nextUrl.searchParams,key=params.get("addressUuid");
    // A report's own address holds only the exact identifier. Everything else names both.
    const result=!params.has("address") && key && /^[a-zA-Z0-9_-]{1,128}$/.test(key) ? addressByKey(key) : resolveAddress(params);
    if ("error" in result) return send({error:result.error},result.status);
    const {id,uuid,full_address,suburb,state,postcode}=result.address;
    return send({address:{id,uuid,full_address,suburb,state,postcode},locality:localityOf(uuid)});
  } catch {
    return send({error:"The address register could not be read."},503);
  }
}
