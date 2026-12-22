import { type NextRequest, NextResponse } from "next/server";
import { resolvePlace } from "@/lib/community/places";
import { EvidenceError } from "@/lib/explorer/evidence-error";
import { history, readUpdates } from "@/lib/updates/read";

export const runtime="nodejs";
const headers={"Cache-Control":"no-store","X-Robots-Tag":"noindex"};

export function GET(request:NextRequest) {
  try {
    const query=request.nextUrl.searchParams;
    const data=query.has("history") ? history(query.get("history")!) :
      readUpdates(query,[resolvePlace(query.get("place")??"AU").trail]);
    return NextResponse.json(data,{headers});
  } catch (error) {
    const problem=error instanceof EvidenceError ? error : new EvidenceError(503,"Updates are unavailable. Try again shortly.");
    return NextResponse.json({message:problem.message},{status:problem.status,headers});
  }
}
