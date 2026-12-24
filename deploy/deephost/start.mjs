// Runs the whole public site in one container: the suburb reads, the website and the news refresh.
// If the website or the suburb reads stop, everything stops, and the host starts a new copy.
import { spawn } from "node:child_process";
import { constants,copyFileSync,existsSync,mkdirSync,renameSync,rmSync } from "node:fs";
import path from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import { newsStore } from "./news-store.mjs";

const minute=60_000,updates=process.env.ADDR_UPDATES_DIR,copy=process.env.ADDR_NEWS_COPY;
const every=Number(process.env.ADDR_NEWS_MINUTES || 15)*minute;
let stopping=false;
const running=new Set();
function run(name,command,args,env=process.env) {
  const child=spawn(command,args,{stdio:"inherit",env});
  running.add(child);
  const ended=new Promise(done=>{
    child.on("error",error=>{console.error(name+" didn’t start: "+error.message);running.delete(child);done(1);});
    child.on("exit",(code,signal)=>{running.delete(child);done(code ?? signal);});
  });
  return {child,ended};
}
async function stop(code) {
  if (stopping) return;
  stopping=true;
  for (const child of running) child.kill("SIGTERM");
  // Requests under way get a few seconds. The host waits longer than this before it ends the container.
  for (let i=0;running.size && i<80;i++) await new Promise(done=>setTimeout(done,100));
  process.exit(code);
}
for (const signal of ["SIGTERM","SIGINT"]) process.on(signal,()=>void stop(0));

// The news archive starts from the copy in the image. A restart that keeps /tmp keeps the newer one. With a bucket bound
// as "news" on Deephost, the copy kept there comes before both.
mkdirSync("/tmp/next",{recursive:true});
mkdirSync(updates,{recursive:true});
const archive=path.join(updates,"updates.sqlite");
const fromImage=()=>{
  copyFileSync(copy,archive+".part",constants.COPYFILE_FICLONE);
  renameSync(archive+".part",archive);
};
if (copy && existsSync(copy) && !existsSync(archive)) fromImage();

const bucket=process.env.DEEPHOST_OBJECT_STORE_NEWS;
let store=bucket ? newsStore(bucket,archive) : null;
// Until the bucket has been read, nothing is saved, so an older copy can't take the place of a newer one.
let read=false;
if (store) {
  // The host gives a new copy two minutes to answer, so the site doesn't wait long for its news.
  for (const until=Date.now()+Number(process.env.ADDR_NEWS_WAIT_SECONDS || 15)*1000;!read && !stopping;await delay(2000)) {
    try {
      const kept=await store.load();
      read=true;
      console.log(kept ? "Took the news from its bucket" : "The news bucket is empty, so this copy fills it");
      // The rules may be stricter than when an item was kept, so today's apply before anyone sees it.
      if (kept && await run("The news check",process.execPath,["bin/news.cjs","prune"]).ended!==0 && !stopping) {
        console.error("The kept news couldn’t be checked, so it isn’t shown. This copy won’t save its news.");
        store=null;
        for (const end of ["","-wal","-shm"]) rmSync(archive+end,{force:true});
        if (copy && existsSync(copy)) fromImage();
      }
      break;
    } catch (error) { console.error("Can’t read the news bucket yet: "+error.message); }
    if (Date.now()>until) { console.error("Starting with the news in the image. It isn’t saved until the bucket answers.");break; }
  }
}
if (stopping) await new Promise(()=>{}); // stop() ends the process.

// PORT is the website's. The suburb service would take it over its own -port.
const {PORT,...rest}=process.env;
const service=run("The suburb service","./bin/geoserver",["-port","8087"],rest);
const site=run("The website",process.execPath,["server.js"],{...rest,PORT:PORT || "8080"});
for (const [name,{ended}] of [["The suburb service",service],["The website",site]]) void ended.then(code=>{
  if (!stopping) console.error(name+" stopped ("+code+"), so this copy is stopping too.");
  void stop(1);
});

// Each source has its own times, so most rounds read only a few. A round that fails keeps what was there.
async function news() {
  if (stopping) return;
  if (store && !read) {
    // Once the bucket answers, a new start takes the news from it. The host starts one right away.
    try { await store.load({look:true});console.log("The news bucket answers again, so this copy starts over with it.");return void stop(0); }
    catch (error) { console.error("Can’t read the news bucket: "+error.message); }
  }
  const {child,ended}=run("The news refresh",process.execPath,["bin/news.cjs","refresh","--due"]);
  const late=setTimeout(()=>child.kill("SIGKILL"),14*minute);
  await ended;
  clearTimeout(late);
  if (store && read && !stopping) try { if (await store.save()) console.log("Kept the news in its bucket"); }
  catch (error) { console.error("Can’t keep the news: "+error.message); }
  setTimeout(news,every);
}
setTimeout(news,Math.min(every,20_000));
