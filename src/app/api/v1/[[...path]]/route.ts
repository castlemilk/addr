import { NextResponse, type NextRequest } from "next/server";
import { RequestFault } from "@/lib/property-api/contract";
import { readPropertyApi } from "@/lib/property-api/read";

export const dynamic="force-dynamic";
export const runtime="nodejs";

export async function GET(request:NextRequest,{params}: {params:Promise<{path?:string[]}>}) {
  const headers=new Headers({"Cache-Control":"private, no-store","X-Content-Type-Options":"nosniff"});
  try {
    const {path=[]}=await params;
    const body=await readPropertyApi(path,request.nextUrl.searchParams,request.signal);
    if (path[2]==="layers") headers.set("Content-Type","application/geo+json");
    return NextResponse.json(body,{headers});
  } catch (error) {
    const {status,code,message}=error instanceof RequestFault ? error :
      new RequestFault(503,"data_unavailable","The local property data could not be read. Try again.");
    headers.set("Content-Type","application/json");
    return NextResponse.json({error:{code,message}},{status,headers});
  }
}
