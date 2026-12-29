import { gunzipSync } from "node:zlib";
import { type NextRequest, NextResponse } from "next/server";
import { EvidenceError } from "@/lib/explorer/evidence-error";
import { parcels,pins } from "@/lib/suburbs/addresses";
import { bad,snapshot } from "@/lib/suburbs/database";
import { councilMatches,nearSuburbs } from "@/lib/suburbs/near";
import { mapSelection } from "@/lib/suburbs/search";
import { isSal,isVersion,states,type Near } from "@/lib/suburbs/types";

export const dynamic="force-dynamic";

// Rendering transport only. Evidence and pagination use the property service.
// Serve a versioned, data-only shape once, separately from changing selections.
export function GET(request:NextRequest) {
  try {
    const query=request.nextUrl.searchParams;
    const get=(key:string)=>query.get(key)??undefined;
    // What a name could mean besides the suburbs that match it. It draws nothing, so it needs no pinned release.
    const near=get("near");
    if (near!=null) {
      if (near.length>128) bad("Use a shorter name.");
      return NextResponse.json({suburbs:nearSuburbs(near),councils:councilMatches(near)} satisfies Near,{headers:{"Cache-Control":"private, no-store"}});
    }
    const version=get("version");
    if (!version || !isVersion(version)) bad("Pin the current suburb release.");
    const {db}=snapshot(version);
    const part=get("part");
    if (part!=null) {
      if (!states.some(s=>s===part)) bad("Unknown map region.");
      const bytes=db.prepare("SELECT body FROM map_part WHERE state=?").get(part)?.body;
      if (!(bytes instanceof Uint8Array)) throw new EvidenceError(503,"The overview layer is unavailable.");
      const compressed=/\bgzip\b/.test(request.headers.get("accept-encoding")??"");
      return new Response(new Uint8Array(compressed ? bytes : gunzipSync(bytes)),{headers:{
        "Content-Type":"application/json", "Cache-Control":"public, max-age=31536000, immutable",
        "Vary":"Accept-Encoding",...(compressed ? {"Content-Encoding":"gzip"} : {})}});
    }
    const context=get("context");
    if (context) {
      if (!isSal(context)) bad("Unknown locality.");
      const neighbours=db.prepare("SELECT sal,preview FROM boundary WHERE sal IN "+
        "(SELECT value FROM profile,json_each(evidence,'$.neighbours') WHERE sal=?)").all(context);
      return NextResponse.json(neighbours.map(r=>[r.sal,JSON.parse(String(r.preview))]),
        {headers:{"Cache-Control":"public, max-age=86400, immutable"}});
    }
    const sal=get("sal");
    const q=get("q"),bbox=get("bbox");
    if (sal!=null && !isSal(sal)) bad("Unknown locality.");
    const number=(key:string)=>get(key)==null ? undefined : Number(get(key));
    const outlines=get("outlines");
    const filters=sal ? {sal,q,bbox,version,street:get("street"),pin:get("pin"),parcel:get("parcel"),mapped:get("mapped")==="true"} : null;
    if (outlines!=null && !filters) bad("Choose a locality for parcel outlines.");
    const data=filters ? (outlines==null ? pins(filters) : parcels(filters,outlines)) :
      mapSelection({q,bbox,version,state:get("state"),postcode:get("postcode"),measure:get("measure"),
        coverage:get("coverage"),min:number("min"),max:number("max")});
    return NextResponse.json(data,{headers:{"Cache-Control":"private, no-store"}});
  } catch (error) {
    const known=error instanceof EvidenceError;
    return NextResponse.json({message:known ? error.message : "Map data is unavailable."},
      {status:known ? error.status : 503,headers:{"Cache-Control":"no-store"}});
  }
}
