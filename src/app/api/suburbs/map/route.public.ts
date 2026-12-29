import { type NextRequest,NextResponse } from "next/server";
import { GET as read } from "./route";

export const dynamic="force-dynamic";

// The national map only. Address pins and lot outlines belong to the property pages, which aren't public yet.
const known=new Set(["version","part","context","near","q","bbox","state","postcode","measure","coverage","min","max"]);

export function GET(request:NextRequest) {
  if ([...request.nextUrl.searchParams.keys()].some(key=>!known.has(key))) {
    return NextResponse.json({message:"This isn’t part of the public site."},{status:404,headers:{"Cache-Control":"no-store"}});
  }
  return read(request);
}
