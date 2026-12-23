import { NextResponse } from "next/server";
import { homeDetail } from "@/lib/homes/read";

export const dynamic="force-dynamic";

export async function GET(_request:Request,{params}:{params:Promise<{id:string}>}) {
  const detail=await homeDetail((await params).id);
  return NextResponse.json(detail??{message:"This home isn’t on addr. It may have sold, or its listing may have ended."},{status:detail ? 200 : 404,headers:{"Cache-Control":"private, no-store"}});
}
