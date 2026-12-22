import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import path from "node:path";
import { NextResponse, type NextRequest } from "next/server";
import { EvidenceError } from "@/lib/explorer/evidence-error";
import { bad, directory, page, snapshot, summary } from "@/lib/suburbs/database";
import { searchSuburbs, select } from "@/lib/suburbs/search";
import { field, locationPath, measures, type Suburb } from "@/lib/suburbs/types";
import { context } from "@/lib/suburbs/format";
import { indicators, queues, type CheckSource,type Dashboard,type Indicator,type Monitor,type Queue,type ReviewRow } from "@/lib/suburbs/quality";

export const dynamic="force-dynamic";

// Nothing from the Fieldwork service, local reports or the operator's log is
// included here. Only expose bounded operational counters and public inputs.
function monitor():Monitor|null {
  try {
    const {at,success,action,durationSeconds}=JSON.parse(readFileSync(path.join(directory(),"last-refresh.json"),"utf8"));
    if (typeof at==="string" && Number.isFinite(Date.parse(at)) && typeof success==="boolean" &&
      ["prepare","export","stage","refresh","activate","rollback"].includes(action) && Number.isFinite(durationSeconds)) {
      return {at,success,action,durationSeconds};
    }
  } catch { /* First install, before any refresh. */ }
  return null;
}

function row(suburb:Suburb,release:string,key:string,
  reading:Pick<CheckSource,"label"|"kind"|"subject"|"source"|"unit"|"dimension"|"original"|"minimum"|"maximum">,property?:string):ReviewRow {
  const sal=suburb.salCode;
  const uuid="sal-"+sal;
  const version=createHash("sha256").update([release,uuid,key].join("|")).digest("hex").slice(0,32);
  const source:CheckSource={uuid,release,address:suburb.name+", "+suburb.state,center:[suburb.lon,suburb.lat],key,version,...reading};
  return {sal,link:locationPath(suburb),source,property};
}

function dashboard(query:URLSearchParams):Dashboard {
  const queue=(query.get("queue")??"coverage") as Queue;
  const measure=(query.get("measure")??"population") as Indicator;
  if (!Object.hasOwn(queues,queue) || !Object.hasOwn(indicators,measure)) bad("Choose a review queue and indicator.");
  const offset=Number(query.get("offset")??"0");
  const {db,release,manifest}=snapshot(query.get("version")??undefined);
  const options={state:query.get("state")||undefined,q:query.get("q")||undefined,measure,version:release.version,
    sort:"name",limit:20,offset};
  const base={release,checkedAt:new Date().toISOString(),issues:manifest.issues,refresh:monitor()};
  if (queue==="coverage" || queue==="missing") {
    const result=searchSuburbs({...options,coverage:queue==="missing" ? "missing" : undefined});
    const [dimension,unit]=indicators[measure];
    const rows=result.results.map(s=>{
      const reading=s[field[measure]];
      return row(s,release.version,measure,{label:measures[measure],dimension,unit,kind:measure==="population"?"integer":"number",
        source:context[measure],subject:"SAL "+s.salCode+(measure==="price" && s.period ? " · "+s.period : ""),
        ...(measure!=="elevation" && {minimum:0}),...(unit==="%" && {maximum:100}),...(reading!=null && {original:String(reading)})});
    });
    return {...base,rows,total:result.page.total,nextOffset:result.page.nextOffset??null};
  }
  const {filter}=select(options);
  filter.add("kind=?",queue);
  const from=" FROM issues JOIN locality USING(sal)"+filter.where;
  const {total,nextOffset}=page(options,Number(db.prepare("SELECT count(*) AS n"+from).get(...filter.params)?.n),20);
  const records=db.prepare("SELECT summary,subject,details,(SELECT title FROM address WHERE uuid=subject) AS title"+
    from+" ORDER BY sal,subject LIMIT ? OFFSET ?").all(...filter.params,options.limit,offset);
  const rows=records.map(record=>{
    const s=summary(record);
    const subject=String(record.subject);
    const property=record.title ? subject : undefined;
    return row(s,release.version,queue+"."+subject,{
      label:queues[queue],dimension:queue,unit:"",kind:"text",original:String(record.details),
      source:queue==="price" ? "Official median · annual change of at least 30%" :
        queue==="planning" ? "Planning comparison with the previous release" :
        queue==="comparable" ? "Authorised sale · matching pool" : "Installed property register",
      subject:String(record.title??subject)},property);
  });
  return {...base,rows,total,nextOffset};
}

export function GET(request:NextRequest) {
  const headers={"Cache-Control":"no-store"};
  try {return NextResponse.json(dashboard(request.nextUrl.searchParams),{headers});}
  catch (error) {
    const known=error instanceof EvidenceError;
    return NextResponse.json({message:known ? error.message : "Suburb review data unavailable."},{status:known ? error.status : 503,headers});
  }
}
