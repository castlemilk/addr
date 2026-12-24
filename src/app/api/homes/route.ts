import { NextRequest,NextResponse } from "next/server";
import { homeCount,homesForSale } from "@/lib/homes/read";

export const dynamic="force-dynamic";

/** The homes on show. `?count=1` is all a menu needs to know whether to offer them. */
export function GET(request:NextRequest) {
  return NextResponse.json(request.nextUrl.searchParams.has("count") ? {count:homeCount()} : homesForSale(),{headers:{"Cache-Control":"private, no-store"}});
}
