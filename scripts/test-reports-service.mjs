// The optional reported posts service: every way it must refuse a request, and that hiding is never final.
// Runs against a temporary database with made-up posts.
import assert from "node:assert/strict";
import { execFileSync, spawn } from "node:child_process";
import { once } from "node:events";
import { mkdtempSync, readFileSync, readdirSync, rmSync } from "node:fs";
import { request } from "node:http";
import { networkInterfaces, tmpdir } from "node:os";
import { join } from "node:path";

const directory=mkdtempSync(join(tmpdir(),"addr-reports-"));
process.env.ADDR_COMMUNITY_DIR=directory;
const { open }=await import("./community/moderation.mjs");
const { admit, serve }=await import("./community/reports-service.mjs");
const command=(...args)=>execFileSync(process.execPath,args,{encoding:"utf8",stdio:"pipe",env:{...process.env,NODE_NO_WARNINGS:"1"}});
try {
  // Asking for reports never creates a database.
  assert.throws(open,/No community database here/);
  assert.throws(()=>command("scripts/serve-reports.mjs","3008"),/No community database here/);
  assert.deepEqual(readdirSync(directory),[]);

  const { database }=await import("../src/lib/community/storage.ts");
  const db=database();
  db.exec(`INSERT INTO members(id,name,avatar,salt,digest) VALUES(1,'ana','{}','s','d'),(2,'bo','{}','s','d'),(3,'cy','{}','s','d');
    INSERT INTO posts(id,member,nonce,place,trail,topic,title,body,created) VALUES(1,1,'a','AU','[]','general','A made-up thread','Sample words',1);
    INSERT INTO posts(id,member,nonce,thread,parent,body,created) VALUES(2,2,'b',1,1,'A made-up reply',2),(3,2,'c',1,1,'Nobody reported this',3),(4,2,'d',1,1,'Taken down by its author',4);
    UPDATE posts SET deleted=5 WHERE id=4;
    INSERT INTO reports(post,member,reason,created) VALUES(1,2,'Spam',6),(2,1,'Spam',7),(2,3,'Harassment',8),(4,1,'Spam',9);`);
  const row=id=>db.prepare("SELECT hidden,body FROM posts WHERE id=?").get(id);
  const looked=id=>db.prepare("SELECT count(*) AS n FROM reports WHERE post=? AND reviewed IS NOT NULL").get(id).n;

  const app=4321,service=await serve(open(),{app});
  const {port,key}=service;
  assert.equal(service.server.address().address,"127.0.0.1","it listens on the loopback address and nothing else");
  assert.match(service.link,new RegExp(`^http://127\\.0\\.0\\.1:4321/annotations\\?view=reports#reports=${port}\\.[\\w-]{43}$`),"the key is after the #, which a browser never sends");

  const good={host:"127.0.0.1:"+port,origin:"http://127.0.0.1:"+app,authorization:"Bearer "+key};
  const ask=async ({method="GET",path="/reports",headers={},drop=[],body,address="127.0.0.1"}={})=>{
    const all={...good,...body!==undefined && {"content-type":"application/json"},...headers};
    for (const name of drop) delete all[name];
    const call=request({host:address,port,method,path,headers:all,setHost:false});
    call.end(body===undefined ? undefined : typeof body==="string" ? body : JSON.stringify(body));
    const [response]=await once(call,"response");
    let text="";
    for await (const chunk of response) text+=chunk;
    return {status:response.statusCode,headers:response.headers,data:text ? JSON.parse(text) : undefined};
  };
  /** A refusal says nothing about any post, and changes none. */
  const refuse=async (status,options,why)=>{
    const before=JSON.stringify([db.prepare("SELECT id,hidden FROM posts").all(),db.prepare("SELECT post,member,reviewed FROM reports").all()]);
    for (const attempt of [options,{...options,method:options.method ?? "POST",body:options.body ?? {action:"hide",id:1}}]) {
      const answer=await ask(attempt);
      assert.equal(answer.status,status,why+" ("+(attempt.method ?? "GET")+")");
      assert.deepEqual(Object.keys(answer.data),["error"],why);
      assert.doesNotMatch(JSON.stringify(answer),/made-up|Sample words/,why);
      assert.match(answer.headers["cache-control"],/no-store/);
    }
    assert.equal(JSON.stringify([db.prepare("SELECT id,hidden FROM posts").all(),db.prepare("SELECT post,member,reviewed FROM reports").all()]),before,why+": nothing changed");
  };

  // 1. Another computer. The address is the connection's own, which a header can't change.
  const from=(remoteAddress,headers={})=>({socket:{remoteAddress},headers:{...good,...headers}});
  for (const address of ["127.0.0.1","::1","::ffff:127.0.0.1"]) assert.equal(admit(from(address),{port,app}),good.origin);
  for (const address of ["192.168.1.20","10.0.0.4","::ffff:192.168.1.20","2001:db8::1","127.0.0.1.example.test","",undefined])
    assert.throws(()=>admit(from(address,{"x-forwarded-for":"127.0.0.1"}),{port,app}),/Only this computer/,"refuses "+address);
  const outside=Object.values(networkInterfaces()).flat().find(entry=>entry.family==="IPv4" && !entry.internal);
  if (outside) await assert.rejects(ask({address:outside.address}),{code:"ECONNREFUSED"},"nothing answers on this computer's network address");

  // 2. A request something passed on.
  for (const name of ["Forwarded","Via","X-Forwarded-For","X-Forwarded-Host","X-Forwarded-Proto","X-Real-IP","X-Original-Host","True-Client-IP","CF-Connecting-IP","Tailscale-User-Login"])
    await refuse(403,{headers:{[name]:"127.0.0.1"}},"forwarded by "+name);
  // 3. Another name for this computer.
  for (const host of ["addr.example.test:"+port,"127.0.0.1","127.0.0.1:"+app,"localhost.example.test:"+port,"0.0.0.0:"+port]) await refuse(403,{headers:{host}},"host "+host);
  // 4. Another site's page, or no page at all.
  for (const origin of ["https://example.test","http://127.0.0.1:"+port,"http://127.0.0.1:"+(app+1),"https://127.0.0.1:"+app,"http://127.0.0.1:"+app+".example.test","http://localhost","null"])
    await refuse(403,{headers:{origin}},"origin "+origin);
  await refuse(403,{drop:["origin"]},"no origin");
  for (const site of ["cross-site","none"]) await refuse(403,{headers:{"sec-fetch-site":site}},"fetch site "+site);
  // 5. No key, an old key, or a key in the wrong place.
  for (const authorization of ["Bearer "+"a".repeat(43),"Bearer "+key.slice(1),"Bearer "+key+"x",key,"Basic "+key,""]) await refuse(401,{headers:{authorization}},"key "+authorization.slice(0,12));
  await refuse(401,{drop:["authorization"]},"no key");
  await refuse(404,{path:"/reports?key="+key,drop:["authorization"]},"a key in the address");
  // Other sites get no permission from the browser's own check either.
  const preflight=headers=>ask({method:"OPTIONS",drop:["authorization"],headers:{"access-control-request-method":"POST",...headers}});
  assert.equal((await preflight({origin:"https://example.test"})).headers["access-control-allow-origin"],undefined);
  const allowed=await preflight({});
  assert.deepEqual([allowed.status,allowed.headers["access-control-allow-origin"],allowed.headers["access-control-allow-methods"],allowed.headers["access-control-allow-credentials"]],[204,good.origin,"GET, POST",undefined]);

  // A page can't reach it with a plain form, and there is no way to delete.
  await refuse(415,{method:"POST",headers:{"content-type":"text/plain"}},"a form's content type");
  await refuse(415,{method:"POST",headers:{"content-type":"application/x-www-form-urlencoded"},body:"action=hide&id=1"},"a form");
  for (const method of ["DELETE","PUT","PATCH"]) await refuse(405,{method},method);
  for (const body of [{action:"delete",id:1},{action:"hide"},{action:"hide",id:"1"},{action:"hide",id:-1},{action:"hide",id:1,member:2},[],"null","{"]) await refuse(400,{method:"POST",body},"body "+JSON.stringify(body));
  await refuse(413,{method:"POST",body:{action:"hide",id:1,pad:"x".repeat(2000)}},"a large body");
  await refuse(404,{path:"/"},"another path");
  await refuse(409,{method:"POST",body:{action:"hide",id:99}},"a missing post");
  await refuse(409,{method:"POST",body:{action:"restore",id:4}},"a post its author deleted");

  // What it's for. The same names work for the page's address and the service's.
  let answer=await ask({headers:{host:"localhost:"+port,origin:"http://localhost:"+app,"sec-fetch-site":"same-site"}});
  assert.equal(answer.headers["access-control-allow-origin"],"http://localhost:"+app);
  assert.deepEqual(answer.data.pending.map(post=>[post.id,post.thread,post.reports,post.reasons.split(", ").sort().join()]),[[2,1,2,"Harassment,Spam"],[1,1,1,"Spam"]]);
  assert.deepEqual(answer.data.hidden,[]);
  assert.doesNotMatch(JSON.stringify(answer.data),/ana|bo"|cy|digest|salt|member/,"nobody's name or account is in it");
  const change=async (action,id)=>(await ask({method:"POST",body:{action,id}})).data;
  answer=await change("hide",2);
  assert.ok(row(2).hidden>0); assert.equal(looked(2),2); assert.equal(row(2).body,"A made-up reply","hiding keeps the words");
  assert.deepEqual([answer.pending.map(post=>post.id),answer.hidden.map(post=>post.id)],[[1],[2]]);
  answer=await change("restore",2);
  assert.equal(row(2).hidden,null); assert.deepEqual(answer.hidden,[]);
  answer=await change("dismiss",1);
  assert.deepEqual([row(1).hidden,looked(1),answer.pending],[null,1,[]]);

  // The command and the page keep one record.
  assert.equal(command("scripts/moderate-community.mjs","hide","3").trim(),'{"action":"hide","id":3}');
  assert.deepEqual((await ask()).data.hidden.map(post=>post.id),[3]);
  await change("restore",3);
  assert.equal(command("scripts/moderate-community.mjs","list").trim(),"[]");
  assert.throws(()=>command("scripts/moderate-community.mjs","delete","3"),/Use list, hide ID/);
  await service.close();
  await assert.rejects(ask(),{code:"ECONNREFUSED"},"closing it turns it off");

  // Each start has its own key, and leaving it alone turns it off.
  const next=await serve(open(),{app,idle:60});
  assert.notEqual(next.key,key);
  await once(next.server,"close");

  // Off unless it's run, and Ctrl-C ends it.
  const run=spawn(process.execPath,["scripts/serve-reports.mjs","4321"],{env:{...process.env,NODE_NO_WARNINGS:"1"}});
  let said="";
  run.stdout.setEncoding("utf8").on("data",text=>{ said+=text; });
  while (!said.includes("Ctrl-C")) await once(run.stdout,"data");
  assert.match(said,/this computer only[\s\S]*\/annotations\?view=reports#reports=\d+\./);
  run.kill("SIGINT");
  assert.deepEqual(await once(run,"exit"),[0,null]);

  // The web app, hosted Fieldwork and the Go services have no way in. Only the operator's scripts import it.
  const files=(folder,skip=/node_modules|dist|^\.next/)=>readdirSync(folder,{recursive:true,withFileTypes:true}).filter(file=>file.isFile() && !skip.test(file.parentPath)).map(file=>join(file.parentPath,file.name));
  for (const file of [...files("src"),...files("apps"),...files("deploy"),...files("cmd"),...files("internal")].filter(file=>/\.(tsx?|mjs|js|go)$/.test(file)))
    assert.doesNotMatch(readFileSync(file,"utf8"),/scripts\/community\/|reports-service|moderation\.mjs|UPDATE posts SET hidden/,file+" has no moderation in it");
  for (const file of [...files("apps"),"src/components/annotations/AnnotationWorkspace.tsx"].filter(file=>/\.tsx?$/.test(file)))
    assert.doesNotMatch(readFileSync(file,"utf8"),/admin\/Reports/,file+": Fieldwork on its own doesn't contain the page");
  console.log("Reported posts passed. Off by default, this computer only, every refusal, one record with the command, and every hide undone.");
} finally {
  rmSync(directory,{recursive:true,force:true});
}
