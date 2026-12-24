import { withReader } from "../../src/lib/updates/database";

// Asks the running site for one page of each kind, and checks that news is still coming in. Exits with 1 if not.
//   node bin/health.cjs [address] [--started]     --started skips the news check, for a site that has just been set up
const args=process.argv.slice(2),started=args.includes("--started"),site=args.find(a=>!a.startsWith("--")) ?? "http://localhost:3018";
const problems:string[]=[];
async function ask(url:string,wanted:number,holds?:string) {
  try {
    const response=await fetch(site+url,{signal:AbortSignal.timeout(20_000),redirect:"manual"}),text=await response.text();
    if (response.status!==wanted) problems.push(url+" answered "+response.status+", not "+wanted);
    else if (holds && !text.includes(holds)) problems.push(url+" came back without "+holds);
    return text;
  } catch { problems.push(url+" didn’t answer"); }
}
async function main() {
  await Promise.all([ask("/",200,"addr"),ask("/suburbs",200,"</html>"),ask("/news",200,"</html>"),ask("/privacy",200,"</html>"),
    ask("/api/updates",200,"results"),ask("/health",200,"true"),ask("/api/ingest",404),ask("/reports",404),ask("/api/v1/sites",404)]);
  const found=await ask("/api/v1/suburbs?limit=1",200,"salCode");
  const sal=found && /"salCode":"(\d{5})"/.exec(found)?.[1];
  if (sal) await Promise.all([ask("/api/v1/suburbs/"+sal,200,"census"),ask("/api/brief?place="+sal,200,"facts")]);
  if (!started) {
    const day=86_400_000;
    const latest=withReader(db=>Number(db?.prepare("SELECT max(success) AS at FROM sources WHERE manual=0").get()?.at ?? 0));
    if (Date.now()-latest>day) problems.push(latest ? "No news source has been read since "+new Date(latest).toISOString() : "News has never been read");
  }
  if (problems.length) {
    console.error(problems.map(problem=>"- "+problem).join("\n"));
    process.exitCode=1;
  } else console.log("The site is well.");
}
void main();
