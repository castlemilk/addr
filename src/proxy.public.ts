import { NextResponse,type NextRequest } from "next/server";
import { HERE } from "@/lib/local/here";
import { isPublic } from "@/lib/public/routes";

// Runs before every request to a public build, files and images included. It has no `matcher` on purpose:
// a matcher is a list of what to check, and a new route left off it would be open.
export default function proxy(request:NextRequest) {
  // The launch check runs in src/instrumentation.public.ts. If a server ever starts without it, nothing opens.
  if (process.env.ADDR_PUBLIC_READY!=="1") {
    return NextResponse.json({message:"This copy of addr didn’t check its data before it started."},{status:503,headers:{"Cache-Control":"no-store"}});
  }
  // A preview skips the launch check, so it can run beside private data. It answers no other device.
  if (process.env.ADDR_PUBLIC_PREVIEW==="1" && request.headers.get(HERE)!=="1") {
    return NextResponse.json({message:"This is a preview. It only opens on the computer that runs it."},{status:403,headers:{"Cache-Control":"no-store"}});
  }
  const {pathname,searchParams}=request.nextUrl;
  if (isPublic(request.method,pathname,searchParams)) {
    // A server action is a POST, already refused. Its header has no use on a read.
    const headers=new Headers(request.headers);
    headers.delete("next-action");
    const response=NextResponse.next({request:{headers}});
    if (process.env.ADDR_PUBLIC_TRIAL==="1") response.headers.set("X-Robots-Tag","noindex");
    return response;
  }
  const page=(request.method==="GET" || request.method==="HEAD") && !pathname.startsWith("/api/") &&
    request.headers.get("accept")?.includes("text/html");
  // No route has this name, so Next answers with the site's own missing page and a 404. Start the server on
  // `localhost` or 0.0.0.0. Next writes 127.0.0.1 as localhost here, then takes its own address for another site.
  if (page) {
    const missing=request.nextUrl.clone();
    missing.pathname="/_missing";
    missing.search="";
    return NextResponse.rewrite(missing);
  }
  return NextResponse.json({message:"This isn’t part of the public site."},{status:404,headers:{"Cache-Control":"no-store"}});
}
