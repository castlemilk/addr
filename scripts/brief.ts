// Read-only operational checks. No network calls, account exports or writes.
import { readFileSync, realpathSync, statSync } from "node:fs";
import { outcome } from "../src/lib/brief/pilot";
import { readBrief, readWeek } from "../src/lib/brief/read";
import { snapshot } from "../src/lib/suburbs/database";
import { australian } from "../src/lib/updates/model";

function results(files:string[]) {
  const unique=new Set<string>();
  const schema=outcome({start:"2026-01-01",stage:"saved"},"2026-01-01");
  let complete=0,returned=0,shown=0,opened=0;
  for (const path of files) {
    const file=realpathSync(path);
    if (unique.has(file)) throw Error("Each participant’s file should be supplied once.");
    unique.add(file);
    const stat=statSync(file);
    if (!stat.isFile() || stat.size>1024) throw Error("Expected an individual addr pilot result.");
    let row:typeof schema;
    try {row=JSON.parse(readFileSync(file,"utf8"));} catch {throw Error("Invalid pilot file.");}
    if (!row || row.study!==schema.study || Object.keys(row).length!==Object.keys(schema).length ||
      Object.entries(schema).some(([key,value])=>typeof row[key as keyof typeof row]!==typeof value) ||
      (row.openedChange && !row.shownChange) || (row.shownChange && !row.returned)) {
      throw Error("Expected an unmodified addr 30-day pilot result.");
    }
    if (!row.complete) continue;
    complete++;
    if (row.returned) returned++;
    if (row.shownChange) shown++;
    if (row.openedChange) opened++;
  }
  return {files:files.length,inProgress:files.length-complete,complete,
    didNotReturn:complete-returned,returnedWithoutChange:returned-shown,shownButDidNotOpen:shown-opened,
    returnedAndOpened:opened,shareOfCompleted:complete ? opened/complete : null};
}

function coverage(ids:string[]) {
  const {db,release}=snapshot();
  const registered=ids.length===1 && ids[0]==="--registered";
  const places=db.prepare(registered ?
    "SELECT sal,state,count(DISTINCT uuid) AS addresses FROM locality JOIN address USING(sal) GROUP BY sal,state ORDER BY addresses DESC,sal" :
    "SELECT sal,state FROM locality ORDER BY sal").all();
  const wanted=new Set(registered ? [] : ids);
  const selected=places.filter(row=>!wanted.size || wanted.has(String(row.sal)));
  if (!selected.length || (wanted.size && selected.length!==wanted.size)) throw Error("Choose valid locality codes.");
  const now=Date.now(),weeklyLinks=new Set<string>();
  const counts=()=>({places:0,notices:0,streetOrSuburb:0,housing:0,weekly:0,weeklyStreetOrSuburb:0,awaitingCheck:0});
  const totals:Record<string,ReturnType<typeof counts>>={AU:counts()};
  const localities=[];
  for (const row of selected) {
    const sal=String(row.sal),state=String(row.state);
    const brief=readBrief(sal,now),week=readWeek(sal,now);
    if (!brief.highlights || !week.notices) throw Error("Archive unavailable while checking locality "+sal);
    const {news,housing}=brief.highlights;
    const councils=new Set(brief.councils.map(c=>c.key));
    const local=(key:string)=>key===sal || key.startsWith(sal+":");
    for (const notice of [...news,...housing,...week.notices]) {
      const scope="scope" in notice ? notice.scope : notice.scopes[0];
      if (!local(scope.key) && !councils.has(scope.key) && (scope.key!==state || "scope" in notice)) {
        throw Error("Unexpected geography in "+sal);
      }
    }
    if (new Set(week.notices.map(n=>n.url)).size!==week.notices.length) throw Error("Duplicate weekly URL in "+sal);
    if (week.project && (week.project.question.suburb.key!==sal ||
      week.notices.some(n=>local(n.scope.key) || n.url===week.project?.url))) throw Error("Invalid background project in "+sal);
    if (registered) localities.push({sal,name:brief.location.trail[2].label,state,addresses:Number(row.addresses),
      streetOrSuburb:news.filter(n=>local(n.scopes[0].key)).length,
      weeklyStreetOrSuburb:week.notices.filter(n=>local(n.scope.key)).length,weekly:week.notices.length});
    for (const n of week.notices) weeklyLinks.add(n.url);
    for (const key of ["AU",state]) {
      const current=totals[key]??=counts();
      current.places++;
      current.notices+=Number(!!news.length);
      current.streetOrSuburb+=Number(news.some(n=>local(n.scopes[0].key)));
      current.housing+=Number(!!housing.length);
      current.weekly+=Number(!!week.notices.length);
      current.weeklyStreetOrSuburb+=Number(week.notices.some(n=>local(n.scope.key)));
      current.awaitingCheck+=Number(week.held>0);
    }
    if (totals.AU.places%2000===0) console.error("Checked",totals.AU.places,"of",selected.length);
  }
  const register=registered ? {addresses:localities.reduce((total,p)=>total+p.addresses,0),localities} : undefined;
  return {date:australian.format(now),release:release.version,weeklyLinks:weeklyLinks.size,totals,register};
}

try {
  const [command,...args]=process.argv.slice(2);
  if (command==="coverage") console.log(JSON.stringify(coverage(args),null,2));
  else if (command==="pilot" && args.length) console.log(JSON.stringify(results(args),null,2));
  else throw Error("Use task brief -- coverage [--registered or locality codes] or task brief -- pilot <result files>");
} catch (error) {
  console.error(error instanceof Error ? error.message : "Brief check failed");
  process.exitCode=1;
}
