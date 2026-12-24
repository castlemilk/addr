import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { HERE } from "@/lib/local/here";

export const dynamic = "force-dynamic";

const expected = "df0b821ff8e582b444281bc9691120abe52c485a647fe3c17567b7a876f7c803";

/** Serve only the reviewed offline handout, without granting a generic path into the evidence archive. */
export async function GET(request: Request) {
  const disabled = () => new Response("This local study is unavailable.", { status:404 });
  if (process.env.ADDR_EXPLORER_STUDY !== "1" || request.headers.get(HERE) !== "1") return disabled();
  const file = path.join(process.cwd(),"data/reviews/eyes/training/tree-heights/reports/2026-12-12/index.html");
  const source = await readFile(file,"utf8").catch(()=>null);
  if (!source || createHash("sha256").update(source).digest("hex") !== expected) return disabled();
  const html = source.replaceAll("http://127.0.0.1:3091/","/")
    .replace("<span>Model development</span>",'<span><a href="/explore?address=29790&amp;layer=trees">Property explorer</a></span>');
  return new Response(html,{ headers:{
    "Content-Type":"text/html; charset=utf-8",
    "Cache-Control":"private, no-store",
    "Referrer-Policy":"no-referrer",
    "Content-Security-Policy":"default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data: blob:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
  }});
}
