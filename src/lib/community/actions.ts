import type { DatabaseSync } from "node:sqlite";
import { EvidenceError } from "../explorer/evidence-error";
import { avatar, throttle, type Viewer } from "./accounts";
import { bodyLimit, current, isVoice, maxTurns, takesHour, placeLabel, reasons, titleLimit, topics, turnLimit, type Command, type Turn } from "./model";
import { attach, sameDraft, sourceRefs } from "./citations";
import { resolvePlace } from "./places";
import { transaction } from "./storage";

export type MemberAction = Exclude<Command,{action:"join"|"login"|"logout"|"draft"}>;
export const signIn=()=>new EvidenceError(401,"Sign in to take part in this discussion.");
export const unavailable=()=>new EvidenceError(404,"This post is no longer available.");

export function id(value:unknown):number {
  if (typeof value!=="number" || !Number.isSafeInteger(value) || value<1) throw new EvidenceError(400,"Choose a valid post.");
  return value;
}

export function text(input:unknown, title=false, optional=false) {
  if (typeof input!=="string") throw new EvidenceError(400,"Enter plain text.");
  // Text copied from a page or a document often carries marks nobody can see, like a soft hyphen or a direction mark.
  // Leave them out instead of refusing the post. The ones that reorder the words around them are still refused.
  const clean=input.replace(/\r\n?/g,"\n").replace(/[\u00ad\u061c\u200b\u200e\u200f\u2060\ufeff]/g,"").trim();
  if ((!clean && !optional) || clean.length>(title ? titleLimit : bodyLimit) || (title && clean.includes("\n")) ||
    /[\p{Cc}\p{Cf}]/u.test(clean.replace(/[\t\n\u200c\u200d]|\u{1f3f4}[\u{e0061}-\u{e007a}]{2,6}\u{e007f}/gu,"")) || (clean && !clean.replace(/[\s\u200c\u200d]/g,""))) {
    throw new EvidenceError(400,title ? "Enter a title on one line, up to 160 characters." : "Use plain text up to 4,000 characters.");
  }
  return clean;
}

function dialogue(input:unknown):Turn[] {
  if (input===undefined) return [];
  if (!Array.isArray(input) || !input.length || input.length>maxTurns) {
    throw new EvidenceError(400,"Include one to "+maxTurns+" persona replies.");
  }
  return input.map((line,index)=>{
    if (!line || !isVoice(line.persona) || !Number.isInteger(line.parent) || line.parent<0 || line.parent>index) {
      throw new EvidenceError(400,"Choose a voice and an earlier message for each reply.");
    }
    const body=text(line.body);
    if (body.length>turnLimit) throw new EvidenceError(400,"Keep each draft reply under 1,001 characters.");
    return {persona:line.persona,body,parent:line.parent};
  });
}

// Client nonces cannot contain ':'. This distinguishes the original set of
// replies from later discussion, including later replies by the same owner.
function sameDialogue(db:DatabaseSync,thread:number,nonce:string,lines:Turn[]) {
  const rows=db.prepare(`SELECT id,persona,body,parent,hidden,deleted FROM posts
    WHERE thread=? AND nonce GLOB ? ORDER BY id`).all(thread,nonce+":*");
  return rows.length===lines.length && lines.every(({parent,persona,body},i)=>{
    const row=rows[i];
    return !row.deleted && !row.hidden && row.persona===persona && row.body===body &&
      row.parent===(parent===0 ? thread : rows[parent-1].id);
  });
}

function create(db:DatabaseSync,user:Viewer,cmd:Extract<Command,{action:"post"|"reply"}>) {
  if (typeof cmd.nonce!=="string" || !/^[a-z0-9-]{16,64}$/i.test(cmd.nonce)) throw new EvidenceError(400,"Start a new draft and try again.");
  if (cmd.persona!==undefined && !isVoice(cmd.persona)) throw new EvidenceError(400,"Choose a valid voice.");
  if (cmd.action==="reply" && "replies" in cmd) throw new EvidenceError(400,"Post one reply at a time.");
  const lines=cmd.action==="post" ? dialogue(cmd.replies) : [];
  const persona=cmd.persona??null;
  const hour=cmd.action==="post" ? cmd.hour : undefined;
  if (hour!==undefined && !(Number.isInteger(hour) && hour>=0 && hour<=23)) throw new EvidenceError(400,"Choose an hour of the day.");
  const refs=cmd.action==="post" ? sourceRefs(cmd.sources) : [];
  const title=cmd.action==="post" ? text(cmd.title,true) : null;
  const body=text(cmd.body,false,cmd.action==="post");
  const previous=db.prepare("SELECT id,thread,parent,place,title,topic,persona,body,deleted,hidden FROM posts WHERE member=? AND nonce=?").get(user.id,cmd.nonce);
  if (previous) {
    const same=cmd.action==="post" ? previous.place===current(resolvePlace(cmd.place).trail).key &&
      previous.title===title && previous.topic===cmd.topic && sameDraft(db,Number(previous.id),refs) &&
        sameDialogue(db,Number(previous.id),cmd.nonce,lines) &&
        (db.prepare("SELECT hour FROM hours WHERE thread=?").get(previous.id)?.hour??undefined)===hour :
      previous.thread===cmd.thread && previous.parent===cmd.parent;
    if (!same || previous.deleted || previous.hidden || previous.body!==body || previous.persona!==persona) {
      throw new EvidenceError(409,"That draft has already been posted.");
    }
    return Number(previous.id);
  }
  throttle(db,"write:"+user.id,15);
  const now=Date.now();
  const reply=db.prepare("INSERT INTO posts(member,nonce,thread,parent,body,created,persona) VALUES(?,?,?,?,?,?,?)");
  if (cmd.action==="post") {
    if (!topics.includes(cmd.topic)) throw new EvidenceError(400,"Choose a topic.");
    const {trail}=resolvePlace(cmd.place);
    const root=Number(db.prepare("INSERT INTO posts(member,nonce,place,trail,topic,title,body,created,persona) VALUES(?,?,?,?,?,?,?,?,?)")
      .run(user.id,cmd.nonce,current(trail).key,JSON.stringify(trail),cmd.topic,title,body,now,persona).lastInsertRowid);
    attach(db,root,trail,refs);
    if (hour!=null) {
      if (!takesHour(current(trail).level)) throw new EvidenceError(400,"Pick a street or suburb to write about an hour of the day.");
      db.prepare("INSERT INTO hours(thread,hour) VALUES(?,?)").run(root,hour);
    }
    const index=db.prepare("INSERT INTO areas(place,thread) VALUES(?,?)");
    for (const place of trail) index.run(place.key,root);
    const ids=[root];
    for (const line of lines) {
      throttle(db,"write:"+user.id,15);
      const row=reply.run(user.id,cmd.nonce+":"+ids.length,root,ids[line.parent],line.body,now,line.persona);
      ids.push(Number(row.lastInsertRowid));
    }
    return root;
  }
  const target=db.prepare(`SELECT root.member FROM posts parent JOIN posts root ON root.id=coalesce(parent.thread,parent.id)
    WHERE parent.id=? AND root.id=? AND parent.deleted IS NULL AND parent.hidden IS NULL
      AND root.deleted IS NULL AND root.hidden IS NULL`).get(id(cmd.parent),id(cmd.thread));
  if (!target) throw new EvidenceError(409,"That message is unavailable in this thread. Refresh before replying.");
  if (persona && target.member!==user.id) throw new EvidenceError(403,"Use your own profile in someone else’s thread.");
  return Number(reply.run(user.id,cmd.nonce,cmd.thread,cmd.parent,body,now,persona).lastInsertRowid);
}

export function change(db:DatabaseSync, user:Viewer|null, cmd:MemberAction) {
  if (!user) throw signIn();
  throttle(db,"action:"+user.id,120);
  return transaction(db,()=>{
    switch (cmd.action) {
      case "avatar":
        db.prepare("UPDATE members SET avatar=? WHERE id=?").run(avatar(cmd.avatar),user.id);
        return;
      case "read":
        db.prepare(`UPDATE members SET read_through=max(read_through,?)
          WHERE id=? AND EXISTS (SELECT 1 FROM posts c JOIN posts p ON p.id=c.parent WHERE c.id=? AND p.member=?)`)
          .run(id(cmd.through),user.id,cmd.through,user.id);
        return;
      case "follow": {
        if (typeof cmd.value!=="boolean" || typeof cmd.place!=="string") throw new EvidenceError(400,"Choose a place to follow.");
        // A followed home can leave the register. Its own key still has to work here, or nobody could stop following it.
        if (!cmd.value && db.prepare("DELETE FROM follows WHERE member=? AND place=?").run(user.id,cmd.place).changes) return;
        const {trail}=resolvePlace(cmd.place);
        const place=current(trail);
        if (!cmd.value) {
          db.prepare("DELETE FROM follows WHERE member=? AND place=?").run(user.id,place.key);
        } else {
          db.prepare("INSERT INTO follows VALUES(?,?,?,?) ON CONFLICT DO NOTHING").run(user.id,place.key,placeLabel(trail),place.level);
        }
        return;
      }
      case "post":
      case "reply":
        return create(db,user,cmd);
      case "edit":
      case "remove":
      case "vote":
      case "report":
        break;
      default: throw new EvidenceError(400,"Unknown community action.");
    }
    const post=db.prepare(`SELECT p.member,p.persona,p.thread,p.created,p.edited FROM posts p JOIN posts t ON t.id=coalesce(p.thread,p.id)
      WHERE p.id=? AND p.hidden IS NULL AND p.deleted IS NULL AND t.hidden IS NULL`).get(id(cmd.id));
    if (!post) throw unavailable();
    if (cmd.action==="vote") {
      if (![0,1,-1].includes(cmd.value)) throw new EvidenceError(400,"Choose an upvote or a downvote.");
      if (post.persona && post.member===user.id && cmd.value!==0) throw new EvidenceError(403,"You can’t vote for your own personas.");
      if (cmd.value===0) db.prepare("DELETE FROM votes WHERE post=? AND member=?").run(cmd.id,user.id);
      else db.prepare("INSERT INTO votes VALUES(?,?,?) ON CONFLICT(post,member) DO UPDATE SET value=excluded.value")
        .run(cmd.id,user.id,cmd.value);
    } else if (cmd.action==="report") {
      if (user.id===post.member || !reasons.some(r=>r===cmd.reason)) throw new EvidenceError(400,"Choose a reason to report someone else’s post.");
      db.prepare("INSERT INTO reports(post,member,reason,created) VALUES(?,?,?,?) ON CONFLICT DO NOTHING")
        .run(cmd.id,user.id,cmd.reason,Date.now());
    } else {
      if (post.member!==user.id) throw new EvidenceError(403,"Only the author can change this message.");
      if (cmd.revision!==(post.edited??post.created)) throw new EvidenceError(409,"This message has changed. Refresh to see the current version.");
      if (cmd.action==="remove") {
        db.prepare("UPDATE posts SET deleted=?,title=CASE WHEN thread IS NULL THEN '' ELSE NULL END,body='' WHERE id=?")
          .run(Date.now(),cmd.id);
        db.prepare("DELETE FROM votes WHERE post=?").run(cmd.id);
        db.prepare("DELETE FROM citations WHERE thread=?").run(cmd.id);
        db.prepare("DELETE FROM hours WHERE thread=?").run(cmd.id);
      } else {
        const root=post.thread==null;
        db.prepare("UPDATE posts SET edited=?,title=?,body=? WHERE id=?").run(Math.max(Date.now(),cmd.revision+1),
          root ? text(cmd.title,true) : null,text(cmd.body,false,root),cmd.id);
      }
    }
  });
}
