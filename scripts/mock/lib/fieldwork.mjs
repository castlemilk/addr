// Fieldwork's mock data goes in through Fieldwork's own service, so every rule about what may be saved, and in what order,
// is addr's. The service runs on a spare port while the data is made, on a database that is then put in place.
import { spawn } from "node:child_process";
import { existsSync,mkdirSync,readFileSync,readdirSync,rmSync } from "node:fs";
import { createServer } from "node:net";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { root } from "../copy.mjs";
import { ports } from "../env.mjs";
import { sha } from "../world.mjs";

const store="data/fieldwork-local",links=path.join(root,store,"mock-links.json");
/** Where Fieldwork answers in the running environment. Its pages ask it directly, not through the site. */
export const service=file=>"http://127.0.0.1:"+ports.fieldwork+file;
/** An item's ID by its mock name. A check's ID is made from the reading it checks, so it changes when that reading does. */
export function link(name) {
  const known=existsSync(links) ? JSON.parse(readFileSync(links,"utf8")) : {};
  return known[name] ?? "not-made-yet";
}

const spare=()=>new Promise((resolve,reject)=>{const probe=createServer();probe.once("error",reject);probe.listen(0,"127.0.0.1",()=>{const {port}=probe.address();probe.close(()=>resolve(port));});});

export async function open({env,data}) {
  const file=data("fieldwork-local","making.db"),assets=data("fieldwork-local","assets","x").slice(0,-2),port=await spare(),clear=()=>["","-wal","-shm"].forEach(end=>rmSync(file+end,{force:true}));
  clear();mkdirSync(assets,{recursive:true});
  const child=spawn(path.join(root,"bin/fieldwork"),["--listen","127.0.0.1:"+port,"--dev","--sqlite",file,"--asset-dir",assets],{cwd:root,env:env(),stdio:["ignore","ignore","pipe"]});
  let said="";child.stderr.on("data",text=>{said+=text;});
  const base="http://127.0.0.1:"+port,ended=new Promise(done=>child.once("exit",done)),stop=async ()=>{if (child.exitCode==null) child.kill("SIGTERM");await ended;};
  for (let n=0;!await fetch(base+"/healthz").then(r=>r.ok,()=>false);n++) {
    if (child.exitCode!=null || n>200) {await stop();throw Error("Fieldwork didn't start: "+said.slice(-500));}
    await new Promise(done=>setTimeout(done,50));
  }
  async function call(method,body) {
    const reply=await fetch(base+"/api/v1/rpc/"+method,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)}),value=await reply.json();
    if (!reply.ok) throw Error(method+" was refused: "+(value.message ?? reply.status)+" "+JSON.stringify(body).slice(0,300));
    return value;
  }
  // The service stamps everything with the time of the save. The days are put right once it has stopped.
  const days=new Map(),names={},stamp=(item,days_)=>{days.set(item.id+"/"+item.revision,days_);return item;};
  const save=async (item,when)=>stamp((await call("SaveItem",{item,expectedRevision:item.revision ?? 0})).item,when);
  return {
    save,stop,names,
    name(key,item) {names[key]=item.id;return item;},
    project:async (id,name,description,labels={})=>{
      await call("SaveProject",{project:{id,name,description},expectedRevision:0});
      for (const [key,[label,color]] of Object.entries(labels)) await call("SaveLabel",{label:{id:id+"-"+key,projectId:id,name:label,color},expectedRevision:0});
    },
    /** A saved item changed step by step. Each step is [days ago, what changes]. */
    async steps(item,steps) {
      for (const [when,change] of steps) item=typeof change==="function" ? await change(item,when) : await save({...item,...change},when);
      return item;
    },
    /** An assistant's separate opinion of an item, or of one outline in it. */
    review:(decision,notes,more={})=>async (item,when)=>stamp((await call("SaveAgentReview",{itemId:item.id,expectedRevision:item.revision,reviewer:"mock-assistant",decision,notes,...more})).item,when),
    async asset(body,contentType) {
      const bytes=Buffer.isBuffer(body) ? body : Buffer.from(JSON.stringify(body)),digest=sha(bytes);
      const reply=await fetch(base+"/api/v1/assets/"+digest,{method:"PUT",headers:{"Content-Type":contentType ?? "application/json"},body:bytes});
      if (!reply.ok) throw Error("The picture or file was refused: "+await reply.text());
      return {url:"/api/v1/assets/"+digest,sha256:digest,bytes:bytes.length,contentType:contentType ?? "application/json"};
    },
    /** Stops the service, dates every change, and puts the result where Fieldwork reads it, even while it is running. */
    async install(world,write) {
      await stop();
      const db=new DatabaseSync(file),doc=new Map(),at=(n,order)=>new Date(Math.min(Date.parse(world.daysAgo(n))+9*36e5+order*7e3,Date.now()-6e4)).toISOString();
      db.exec("BEGIN");
      const put=db.prepare("UPDATE annotation_changes SET body=? WHERE cursor=?");
      for (const {cursor,body} of db.prepare("SELECT cursor,body FROM annotation_changes ORDER BY cursor").all()) {
        const change=JSON.parse(body),key=change.kind+"/"+change.id,before=doc.get(key),time=at(days.get(change.id+"/"+change.revision) ?? 60,cursor%600);
        const created=before?.createdAt ?? time,reviews=change.document.agentReviews;
        change.timestamp=time;
        Object.assign(change.document,{createdAt:created,updatedAt:time});
        if (reviews) reviews.forEach((review,n)=>{review.createdAt=before?.agentReviews?.[n]?.createdAt ?? time;});
        doc.set(key,change.document);put.run(JSON.stringify(change),cursor);
      }
      const set=db.prepare("UPDATE annotation_documents SET body=? WHERE kind=? AND id=?");
      for (const [key,value] of doc) set.run(JSON.stringify(value),key.slice(0,key.indexOf("/")),key.slice(key.indexOf("/")+1));
      db.exec("COMMIT");
      const live=data("fieldwork-local","checks.db");
      if (!existsSync(live)) {
        db.prepare("VACUUM INTO ?").run(live);db.close();
      } else {
        db.close();
        const old=new DatabaseSync(live);
        old.exec("PRAGMA busy_timeout=5000");
        old.prepare("ATTACH ? AS made").run(file);
        const tables=old.prepare("SELECT name FROM made.sqlite_master WHERE type='table' AND name LIKE 'annotation_%'").all().map(row=>row.name);
        old.exec("BEGIN IMMEDIATE;"+tables.map(t=>`DELETE FROM main.${t};INSERT INTO main.${t} SELECT * FROM made.${t};`).join("")+"COMMIT;DETACH made;");
        old.close();
      }
      clear();
      const used=new Set([...doc.values()].flatMap(value=>JSON.stringify(value).match(/[0-9a-f]{64}/g) ?? []));
      for (const name of readdirSync(assets)) if (/^[0-9a-f]{64}(\.type)?$/.test(name) && !used.has(name.slice(0,64))) rmSync(path.join(assets,name));
      write(links,JSON.stringify(names));
    },
  };
}

/** Property records from addr's own reader, before any check is attached. A home it can't read is left out, but not all of them. */
export async function records({env,uuids}) {
  let why="";
  const read=async keys=>{
    const child=spawn(process.execPath,["bin/property-evidence.cjs"],{cwd:root,env:env({ADDR_FIELDWORK_PORT:""}),stdio:["pipe","pipe","pipe"]});
    let text="";child.stdout.on("data",part=>{text+=part;});child.stderr.on("data",part=>{why||=/^.*Error: .*$/m.exec(part)?.[0] ?? "";});
    child.stdin.end(keys.map(key=>JSON.stringify({operation:"propertyRecord",request:{key,limit:4096,offset:0,includeGeometry:true,reviewedOnly:false}})+"\n").join(""));
    await new Promise((done,failed)=>{child.once("close",done);child.once("error",failed);});
    return text.trim().split("\n").filter(Boolean).map(line=>JSON.parse(line).data).filter(Boolean);
  };
  const shares=[0,1,2].map(n=>read(uuids.filter((_,i)=>i%3===n)));
  const found=(await Promise.all(shares)).flat();
  if (!found.length) throw Error("addr can't read any of the made-up homes, so there is nothing for Fieldwork to check. "+why);
  return new Map(found.map(record=>[record.address.uuid,record]));
}
