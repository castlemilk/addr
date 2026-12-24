import { createHash } from "node:crypto";
import { copyFileSync,createReadStream,existsSync,mkdirSync,readFileSync,rmSync,writeFileSync } from "node:fs";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { launchProblems } from "../../src/lib/public/launch";
import { publicArchive } from "../../src/lib/updates/database";

// Puts exactly the data an image may hold into a folder of its own: the suburb release in use and a clean copy of the
// news. The image build gets that folder and no other, so nothing else under data/ can ride along.
//   task public:image      [suburbs] [updates] [folder to make]

export async function gather(suburbs:string,updates:string,to:string) {
  const {active}=JSON.parse(readFileSync(path.join(suburbs,"current.json"),"utf8")) as {active:string};
  if (!/^[0-9a-f]{64}$/.test(active)) throw Error("current.json doesn’t name a release");
  const from=path.join(suburbs,"releases",active+".sqlite"),hash=createHash("sha256");
  for await (const part of createReadStream(from)) hash.update(part);
  if (hash.digest("hex")!==active) throw Error(from+" isn’t whole. Run `task public:data` again");
  const release=new DatabaseSync(from,{readOnly:true});
  let places=0;
  try {
    if (JSON.parse(String(release.prepare("SELECT document FROM manifest").get()?.document)).audience!=="public") throw Error("That is the full release. Run `task public:data` first");
    places=Number(release.prepare("SELECT count(*) AS n FROM locality").get()?.n);
  } finally { release.close(); }

  rmSync(to,{recursive:true,force:true});
  mkdirSync(path.join(to,"suburbs/releases"),{recursive:true});
  mkdirSync(path.join(to,"updates"));
  copyFileSync(from,path.join(to,"suburbs/releases",active+".sqlite"));
  writeFileSync(path.join(to,"suburbs/current.json"),JSON.stringify({active,previous:null}));
  const news=path.join(updates,"updates.sqlite");
  let read:{notices:number;sources:number;failed:number}|null=null;
  if (existsSync(news)) {
    const db=new DatabaseSync(news,{readOnly:true});
    try {
      if (db.prepare("PRAGMA application_id").get()?.application_id!==publicArchive) throw Error(news+" isn’t the public site’s news. Run `task public:news` first");
      const count=(sql:string)=>Number(db.prepare("SELECT count(*) AS n FROM "+sql).get()?.n);
      read={notices:count("items"),sources:count("sources"),failed:count("sources WHERE failure IS NOT NULL")};
      db.prepare("VACUUM INTO ?").run(path.join(to,"updates/updates.sqlite"));
    } finally { db.close(); }
  }
  const problems=await launchProblems([to],{});
  if (problems.length) {
    rmSync(to,{recursive:true,force:true});
    throw Error("Not gathered.\n"+problems.join("\n"));
  }
  return {active,places,news:read};
}
