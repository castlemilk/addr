import { type NextRequest, NextResponse } from "next/server";
import { readBrief, readWeek } from "@/lib/brief/read";
import { EvidenceError } from "@/lib/explorer/evidence-error";

export const runtime="nodejs";
const headers={"Cache-Control":"no-store","X-Robots-Tag":"noindex"};

export function GET(request:NextRequest) {
  try {
    const keys=request.nextUrl.searchParams.getAll("place");
    if (keys.length!==1 || !keys[0]) throw new EvidenceError(400,"Choose one suburb, street or address.");
    const views=request.nextUrl.searchParams.getAll("view");
    if (views.length>1 || (views.length && views[0]!=="week")) throw new EvidenceError(400,"Unknown brief view.");
    return NextResponse.json(views[0]==="week" ? readWeek(keys[0]) : readBrief(keys[0]),{headers});
  } catch (error) {
    const problem=error instanceof EvidenceError ? error : new EvidenceError(503,"The local brief couldn’t load. Try again shortly.");
    return NextResponse.json({message:problem.message},{status:problem.status,headers});
  }
}
