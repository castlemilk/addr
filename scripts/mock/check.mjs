// Asks the running mock environment for every screen in scripts/mock/screens and everything each one reads, with no
// browser. It checks the words that come back. `task mock:check` starts the environment first if it isn't running.
//   node scripts/mock/check.mjs [words in a screen's name]
import { readdirSync } from "node:fs";
import { app } from "./env.mjs";

export async function screens() {
  const folder=new URL("screens/",import.meta.url),all=[];
  for (const file of readdirSync(folder).filter(name=>name.endsWith(".mjs")).sort()) {
    const area=file.slice(0,-4),{default:open,signedIn=[]}=await import(new URL(file,folder));
    for (const screen of [...open,...signedIn]) all.push({...screen,area});
  }
  const names=all.map(s=>s.name),twice=names.find((name,i)=>names.indexOf(name)!==i);
  if (twice) throw Error("Two screens are called "+twice);
  return all;
}
/** The cookie for a screen that only a made-up member sees. */
export async function cookie(screen) {
  if (!screen.as) return {};
  const [{session},{sha}]=await Promise.all([import("./data/30-community.mjs"),import("./world.mjs")]);
  return {cookie:"addr_community="+session(sha,screen.as)};
}

export async function check(filter="") {
  const list=(await screens()).filter(s=>s.name.toLowerCase().includes(filter.toLowerCase())),faults=[];
  let asked=0;
  const one=async screen=>{
    const headers=await cookie(screen),problems=[];
    const ask=async (path,status,words)=>{
      asked++;
      try {
        const answer=await fetch(new URL(path,app),{headers,signal:AbortSignal.timeout(90000),redirect:"follow"}),body=await answer.text();
        if (answer.status!==status) problems.push(path+" answered "+answer.status+", not "+status+": "+body.slice(0,160));
        // React puts empty comments between words, and marks characters HTML reserves.
        const plain=body.replace(/<!--.*?-->/g,"").replaceAll("&#x27;","'").replaceAll("&amp;","&").replaceAll("&quot;",'"');
        for (const word of words) if (!plain.includes(word) && !body.includes(word)) problems.push(path+" doesn’t say “"+word+"”");
      } catch (error) { problems.push(path+" "+(error.cause?.message ?? error.message)); }
    };
    await ask(screen.path,screen.status ?? 200,screen.text ?? []);
    for (const read of screen.reads ?? []) await ask(read.path,read.status ?? 200,read.has ?? []);
    if (problems.length) faults.push({screen,problems});
  };
  const queue=[...list];
  await Promise.all(Array.from({length:4},async ()=>{for (let next;(next=queue.shift());) await one(next);}));
  return {list,faults,asked};
}

if (process.argv[1]?.endsWith("check.mjs")) {
  const {list,faults,asked}=await check(process.argv.slice(2).join(" "));
  for (const {screen,problems} of faults) console.log("\n✗ "+screen.name+"  "+screen.path+"\n    "+problems.join("\n    "));
  console.log("\n"+(list.length-faults.length)+" of "+list.length+" screens and states are right. "+asked+" pages and reads asked for.");
  if (faults.length) process.exitCode=1;
}
