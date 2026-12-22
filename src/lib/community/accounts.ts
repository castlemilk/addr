import { createHash, randomBytes, scrypt, timingSafeEqual } from "node:crypto";
import type { DatabaseSync, SQLOutputValue } from "node:sqlite";
import { EvidenceError } from "../explorer/evidence-error";
import { accessories, animals, isVoice, skies, type AvatarStyle, type Command, type Member } from "./model";
import { transaction } from "./storage";

export type Viewer = Member & { id:number; readThrough:number };
export const sessionLifetime=30*86400;
export const sessionCookie="addr_community";
const hash=(input:string)=>createHash("sha256").update(input).digest("hex");

export function member(row:Record<string,SQLOutputValue>):Member {
  const profile={name:String(row.name),avatar:JSON.parse(String(row.avatar))};
  return isVoice(row.persona) ? {...profile,persona:row.persona} : profile;
}

export function viewer(db:DatabaseSync, token?:string):Viewer|null {
  if (!token || !/^[a-f0-9]{64}$/.test(token)) return null;
  const row=db.prepare("SELECT m.id,m.name,m.avatar,m.read_through FROM sessions s JOIN members m ON m.id=s.member "+
    "WHERE s.digest=? AND s.expires>?").get(hash(token),Date.now());
  return row ? {...member(row),id:Number(row.id),readThrough:Number(row.read_through)} : null;
}

export function disconnect(db:DatabaseSync, token?:string) {
  if (token) db.prepare("DELETE FROM sessions WHERE digest=?").run(hash(token));
}

export function avatar(style:AvatarStyle) {
  const valid=(index:number,options:readonly string[])=>Number.isInteger(index) && index>=0 && index<options.length;
  if (!style || !valid(style.animal,animals) || !valid(style.sky,skies) || !valid(style.accessory,accessories)) {
    throw new EvidenceError(400,"Choose an animal, background and accessory.");
  }
  return JSON.stringify({animal:style.animal,sky:style.sky,accessory:style.accessory});
}

export function throttle(db:DatabaseSync,bucket:string,max:number,seconds=60) {
  const now=Date.now();
  db.prepare("DELETE FROM limits WHERE expiry<=?").run(now);
  const result=db.prepare(`INSERT INTO limits VALUES (?,1,?)
    ON CONFLICT(bucket) DO UPDATE SET hits=hits+1 WHERE hits<? RETURNING hits`).get(bucket,now+seconds*1000,max);
  if (!result) throw new EvidenceError(429,"Too many attempts. Wait a minute and try again.");
}

let running=0;
async function derive(password:string,salt:string) {
  if (running>=4) throw new EvidenceError(429,"Sign-in is busy. Please try again shortly.");
  running++;
  try {
    return await new Promise<Buffer>((resolve,reject)=>{
      scrypt(password,salt,64,{N:32768,r:8,p:3,maxmem:64*1024*1024},(err,key)=>err ? reject(err) : resolve(key));
    });
  } finally { running--; }
}

export async function connect(db:DatabaseSync, account:Extract<Command,{action:"join"|"login"}>, previous?:string) {
  const {password,action}=account;
  const name=typeof account.name==="string" ? account.name.trim() : "";
  if (!/^[a-zA-Z0-9_]{3,24}$/.test(name)) {
    throw new EvidenceError(400,"Use 3–24 letters, numbers or underscores for your username.");
  }
  if (typeof password!=="string" || password.trim().length<12 || password.length>128) {
    throw new EvidenceError(400,"Use a password of 12–128 characters.");
  }
  const look=action==="join" ? avatar(account.avatar) : null;
  throttle(db,"sign-in",60);
  throttle(db,"name:"+hash(name.toLowerCase()),10);
  const found=db.prepare("SELECT id,salt,digest FROM members WHERE name=?").get(name);
  const salt=found ? String(found.salt) : randomBytes(16).toString("hex");
  const key=await derive(password,salt);
  if (action==="login" && (!found || !timingSafeEqual(key,Buffer.from(String(found.digest),"hex")))) {
    throw new EvidenceError(401,"Check your username and password.");
  }
  return transaction(db,()=>{
    let id=found?.id;
    if (action==="join") {
      const created=db.prepare("INSERT INTO members(name,avatar,salt,digest) VALUES(?,?,?,?) "+
        "ON CONFLICT(name) DO NOTHING RETURNING id").get(name,look,salt,key.toString("hex"));
      if (!created) throw new EvidenceError(409,"That username is taken. Choose another or sign in.");
      id=created.id;
    }
    if (!id) throw new EvidenceError(401,"Check your username and password.");
    const token=randomBytes(32).toString("hex");
    disconnect(db,previous);
    db.prepare("DELETE FROM sessions WHERE expires<=?").run(Date.now());
    db.prepare("INSERT INTO sessions VALUES (?,?,?)").run(hash(token),id,Date.now()+sessionLifetime*1000);
    return token;
  });
}
