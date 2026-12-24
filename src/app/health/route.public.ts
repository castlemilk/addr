export const runtime="nodejs";
export const dynamic="force-dynamic";
const headers={"Cache-Control":"no-store","X-Robots-Tag":"noindex"};
let goodUntil=0;

/**
 * For the host: whether this copy can show a suburb. The host asks every few seconds and gives up after one, so a good
 * answer stands for a while. A bad one is asked again each time.
 */
export async function GET() {
  if (Date.now()>=goodUntil) {
    const ok=await fetch(process.env.ADDR_PROPERTY_ORIGIN+"/api/v1/suburbs?limit=1",{cache:"no-store",signal:AbortSignal.timeout(800)}).then(r=>r.ok,()=>false);
    goodUntil=ok ? Date.now()+15_000 : 0;
  }
  return Response.json({ok:goodUntil>0},{status:goodUntil ? 200 : 503,headers});
}
