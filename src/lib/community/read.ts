import type { DatabaseSync, SQLOutputValue } from "node:sqlite";
import { statSync } from "node:fs";
import { EvidenceError } from "../explorer/evidence-error";
import { readUpdates } from "../updates/read";
import { linked, threadSources } from "./citations";
import { draftable, featured, suggestions } from "./suggestions";
import { member, type Viewer } from "./accounts";
import { id, signIn, unavailable } from "./actions";
import { current, pageSize, takesHour, sorts, topics, type CommunityPage, type Listing, type Location, type Message, type Page, type Place, type Thread } from "./model";
import { childPlaces, resolvePlace } from "./places";
import { voiceSocket } from "./storage";

type Row=Record<string,SQLOutputValue>;
const fields=`p.id,p.parent,p.member,p.persona,p.created,p.edited,p.deleted,p.hidden,p.body,m.name,m.avatar,
  coalesce((SELECT sum(value) FROM votes WHERE post=p.id),0) AS score,
  coalesce((SELECT value FROM votes WHERE post=p.id AND member=?),0) AS vote,
  EXISTS(SELECT 1 FROM reports WHERE post=p.id AND member=?) AS reported`;
const headline=`p.title,p.topic,p.trail,
  (SELECT count(*) FROM posts c WHERE c.thread=p.id AND c.deleted IS NULL AND c.hidden IS NULL) AS replies,
  (SELECT hour FROM hours WHERE thread=p.id) AS hour,
  coalesce((SELECT created FROM posts c WHERE c.thread=p.id AND c.deleted IS NULL AND c.hidden IS NULL ORDER BY id DESC LIMIT 1),p.created) AS active`;
const source=" FROM posts p JOIN members m ON m.id=p.member ";
const visible="p.deleted IS NULL AND p.hidden IS NULL";

// The local brief has no viewer. Return public headlines only, without a
// session, voting state, drafts or the bodies of posts. A street can feature
// in its suburb. Never promote a property's thread to a neighbouring address.
export function publicHeadlines(db:DatabaseSync,trail:Place[],since?:number) {
  const place=current(trail);
  // A member can write every voice in a Q&A. Only count distinct other
  // accounts writing as themselves, and never expose their account IDs.
  const participants="r.thread=p.id AND r.member<>p.member AND r.persona IS NULL AND r.deleted IS NULL AND r.hidden IS NULL";
  const rows=db.prepare(`SELECT p.id,p.persona,p.created,p.edited,m.name,m.avatar,${headline},
    (SELECT count(DISTINCT r.member) FROM posts r WHERE ${participants}) AS respondents,
    (SELECT max(r.created) FROM posts r WHERE ${participants}) AS latestResponse
    ${source}
    WHERE p.thread IS NULL AND ${visible} AND (p.place IN (SELECT value FROM json_each(?))
      OR p.place GLOB ?)
      ${since===undefined ? "" : "AND ((p.persona IS NULL AND p.created>=?) OR latestResponse>=?)"}
    ORDER BY ${since===undefined ? "max(active,coalesce(p.edited,p.created))" : "coalesce(latestResponse,p.created)"} DESC,
      p.id DESC LIMIT ${since===undefined ? 3 : 30}`)
    .all(JSON.stringify(trail.slice(2).map(p=>p.key)),place.level==="suburb"?place.key+":*":"",
      ...since===undefined ? [] : [since,since]);
  return rows.map(row=>({
    id:Number(row.id),title:String(row.title),author:member(row),place:current(JSON.parse(String(row.trail))),
    replies:Number(row.replies),active:Math.max(Number(row.active),Number(row.edited)),
    respondents:Number(row.respondents),lastParticipation:Number(row.latestResponse??row.created),
  }));
}

function message(row:Row, viewer:number):Message {
  const removed=row.deleted ? "Deleted by the author" : row.hidden ? "Removed by a moderator" : null;
  return {id:Number(row.id),parent:row.parent==null ? null : Number(row.parent),
    author:removed ? null : member(row),own:!removed && row.member===viewer,body:removed ? "" : String(row.body),
    created:Number(row.created),edited:row.edited && !removed ? Number(row.edited) : null,removed,
    score:removed ? 0 : Number(row.score),vote:removed ? 0 : Number(row.vote),reported:!removed && !!row.reported};
}

function thread(row:Row, viewer:number):Thread {
  const root=message(row,viewer);
  return {...root,topic:row.topic as Thread["topic"],title:root.removed ?? String(row.title),
    trail:JSON.parse(String(row.trail)),replies:Number(row.replies),active:Number(row.active),
    ...(row.hour!=null && !root.removed && {hour:Number(row.hour)})};
}

/** What people say about each hour in one place. Hours that nobody has written about are left out. */
function hourNotes(db:DatabaseSync,place:Place):Listing["hours"] {
  if (!takesHour(place.level)) return;
  const rows=db.prepare(`SELECT h.hour,p.id,p.title,p.persona,m.name,m.avatar,count(*) OVER (PARTITION BY h.hour) AS notes,
    row_number() OVER (PARTITION BY h.hour ORDER BY p.id DESC) AS newest FROM hours h JOIN areas a ON a.thread=h.thread
    JOIN posts p ON p.id=h.thread JOIN members m ON m.id=p.member WHERE a.place=? AND ${visible} ORDER BY h.hour`).all(place.key);
  return rows.filter(row=>row.newest===1).map(row=>({hour:Number(row.hour),notes:Number(row.notes),id:Number(row.id),title:String(row.title),author:member(row)}));
}

// Show one real, visible answer in the feed. A nested reply to a removed
// comment would lose its context here, so only use direct responses.
function answers(db:DatabaseSync,results:Thread[],viewer:number) {
  const threads=new Map(results.filter(t=>t.replies).map(t=>[t.id,t]));
  if (!threads.size) return;
  const rows=db.prepare("SELECT "+fields+source+`WHERE p.id IN (
      SELECT (SELECT c.id FROM posts c WHERE c.parent=ids.value AND c.deleted IS NULL AND c.hidden IS NULL
        ORDER BY c.id LIMIT 1) FROM json_each(?) ids
    ) AND `+visible).all(viewer,viewer,JSON.stringify([...threads.keys()]));
  for (const row of rows) {
    const post=threads.get(Number(row.parent));
    if (post) post.answer=message(row,viewer);
  }
}

function starters(db:DatabaseSync,trail:Place[]):Listing["starters"] {
  // Archive outages must not prevent someone from reading community posts.
  let ideas;
  try { ideas=suggestions(trail); }
  catch { return {prompts:[],stale:true}; }
  const existing=linked(db,[current(trail).key],ideas.prompts.map(p=>p.sources[0]));
  const prompts=ideas.prompts.filter(p=>!existing[p.sources[0].id]);
  if (!prompts.length && ideas.prompts.length) return;
  return {prompts:featured(prompts,trail),stale:ideas.stale};
}

function context(db:DatabaseSync,user:Viewer|null,location:Location):Page {
  const following=user ? db.prepare("SELECT place AS key,label,level FROM follows WHERE member=? ORDER BY label,place")
    .all(user.id).map(r=>({key:String(r.key),label:String(r.label),level:r.level as Place["level"]})) : [];
  const inbox=user ? db.prepare(`SELECT max(c.id) AS latest,sum(c.id>?) AS unread FROM posts p
    JOIN posts c ON c.parent=p.id JOIN posts root ON root.id=c.thread
    WHERE p.member=? AND c.member<>? AND c.deleted IS NULL AND c.hidden IS NULL AND p.deleted IS NULL
      AND p.hidden IS NULL AND root.deleted IS NULL AND root.hidden IS NULL`).get(user.readThrough,user.id,user.id) : undefined;
  const localWriter=user ? statSync(voiceSocket(user.id),{throwIfNoEntry:false})?.isSocket() : undefined;
  return {me:user ? {name:user.name,avatar:user.avatar} : null,localWriter,location,children:childPlaces(location),following,
    unread:Number(inbox?.unread??0),latestReply:Number(inbox?.latest??0)};
}

const replyPageSize=100;
export function comments(db:DatabaseSync,viewer:number,root:number,after:number) {
  // A parent is always inserted first. Fetching by id guarantees that a
  // child has an anchor even if the parent was removed or the thread is busy.
  const replies=db.prepare("SELECT "+fields+source+"WHERE p.thread=? AND p.id>? ORDER BY p.id LIMIT ?")
    .all(viewer,viewer,root,after,replyPageSize+1);
  const lastReplyId=Number(db.prepare("SELECT max(id) AS last FROM posts WHERE thread=?").get(root)?.last??0);
  return {comments:replies.slice(0,replyPageSize).map(r=>message(r,viewer)),more:replies.length>replyPageSize,lastReplyId};
}

/** A place, or nothing when it has left the register since someone posted there or followed it. */
function known(key:string):Location|undefined {
  try { return resolvePlace(key); }
  catch (error) {
    if (error instanceof EvidenceError && error.status===404) return;
    throw error;
  }
}

export function read(db:DatabaseSync,user:Viewer|null,query:URLSearchParams):CommunityPage {
  const viewer=user?.id??0;
  if (query.has("thread")) {
    const root=id(Number(query.get("thread")));
    const row=db.prepare("SELECT "+fields+","+headline+source+"WHERE p.id=? AND p.thread IS NULL AND p.hidden IS NULL")
      .get(viewer,viewer,root);
    if (!row) throw unavailable();
    const post=thread(row,viewer);
    if (!post.removed) post.sources=threadSources(db,[root]).get(root);
    // What people wrote about a home stays readable after the home leaves the register. Open it at the closest place left.
    const location=post.trail.toReversed().reduce<Location|undefined>((found,place)=>found??known(place.key),undefined)??resolvePlace("AU");
    const after=query.has("after") ? id(Number(query.get("after"))) : 0;
    return {...context(db,user,location),mode:"thread",post,...comments(db,viewer,root,after)};
  }

  const view=query.get("view")??"area";
  if (view==="topics") {
    const location=resolvePlace(query.get("place")??"AU");
    const {prompts,stale,partial}=suggestions(location.trail);
    const links=linked(db,[current(location.trail).key],prompts.map(p=>p.sources[0]));
    // A member may have changed the topic or replaced a supporting source.
    // Show what they shared, even if the suggested pair has since changed.
    const active=Object.values(links);
    const saved=threadSources(db,active.map(link=>link.id));
    for (const link of active) link.sources=saved.get(link.id);
    return {...context(db,user,location),mode:"topics",prompts,links,stale,partial};
  }
  if (view==="updates") {
    const following=query.get("following")==="1";
    if (following && !user) throw signIn();
    const location=resolvePlace(following ? "AU" : query.get("place")??"AU");
    const page=context(db,user,location);
    const found=following ? page.following.map(p=>known(p.key)?.trail) : [];
    if (following) page.following=page.following.map((p,i)=>found[i] ? p : {...p,gone:true});
    const trails=following ? found.filter(trail=>trail!==undefined) : [location.trail];
    const feed=readUpdates(query,trails);
    const links=linked(db,trails.map(trail=>current(trail).key),feed.results);
    return {...page,mode:"updates",feed,links,draftable:following ? [] : draftable(location.trail,feed)};
  }
  const sort=query.get("sort")??"Active";
  const topic=query.get("topic");
  const q=query.get("q")?.trim().toLowerCase();
  const offset=Number(query.get("offset")??0);
  const hour=query.has("hour") ? Number(query.get("hour")||NaN) : null;
  if (!["area","mine","following","replies"].includes(view) || !sorts.some(s=>s===sort) ||
      (topic && !topics.some(t=>t===topic)) || (q?.length??0)>128 || (hour!=null && !(Number.isInteger(hour) && hour>=0 && hour<=23)) ||
      !Number.isInteger(offset) || offset<0 || offset>1000000) throw new EvidenceError(400,"Check your discussion filters.");
  if (view!=="area" && !user) throw signIn();
  const location=resolvePlace(view==="area" ? query.get("place")??"AU" : "AU");
  const key=current(location.trail).key;
  const where=["p.thread IS NULL",visible];
  const values:(string|number)[]=[viewer,viewer];
  let join="",extra=", (SELECT count(*) FROM citations WHERE thread=p.id) AS sources";
  let order=sort==="Active" ? "active DESC,p.id DESC" : sort==="Top" ? "score DESC,p.id DESC" : "p.id DESC";
  if (view==="replies") {
    join="JOIN posts c ON c.thread=p.id JOIN posts parent ON parent.id=c.parent ";
    extra+=",c.id AS reaction";
    where.push("parent.member=? AND c.member<>? AND c.deleted IS NULL AND c.hidden IS NULL AND parent.deleted IS NULL AND parent.hidden IS NULL");
    values.push(viewer,viewer);
    order="c.id DESC";
  } else if (view==="mine") {
    where.push("(p.member=? OR p.id IN (SELECT thread FROM posts WHERE member=? AND deleted IS NULL AND hidden IS NULL))");
    values.push(viewer,viewer);
  } else if (view==="following") {
    where.push("p.id IN (SELECT thread FROM areas JOIN follows USING(place) WHERE member=?)");
    values.push(viewer);
  } else if (query.get("only")==="1") {
    where.push("p.place=?");
    values.push(key);
  } else if (key!=="AU") {
    where.push("p.id IN (SELECT thread FROM areas WHERE place=?)");
    values.push(key);
  }
  if (topic) {where.push("p.topic=?");values.push(topic);}
  if (hour!=null) {where.push("p.id IN (SELECT thread FROM hours WHERE hour=?)");values.push(hour);}
  if (q) {where.push("instr(lowered(p.title||' '||p.body),?)>0");values.push(q);}
  const records=db.prepare("SELECT "+fields+","+headline+extra+source+join+
    "WHERE "+where.join(" AND ")+" ORDER BY "+order+" LIMIT ? OFFSET ?").all(...values,pageSize+1,offset);
  const results:Thread[]=records.slice(0,pageSize).map(row=>({...thread(row,viewer),sourceCount:Number(row.sources)}));
  if (view==="replies" && results.length) {
    const reply=db.prepare("SELECT "+fields+source+"WHERE p.id=? AND "+visible);
    results.forEach((t,i)=>{
      const r=reply.get(viewer,viewer,records[i].reaction);
      if (r) t.response=message(r,viewer);
    });
  } else if (view!=="replies") answers(db,results,viewer);
  const preview=view==="area" && query.get("starters")==="1" && !q && !topic && hour==null && !offset && results.length<pageSize;
  const page=context(db,user,location);
  if (view==="following") page.following=page.following.map(p=>known(p.key) ? p : {...p,gone:true});
  return {...page,mode:"listing",results,more:records.length>pageSize,
    hours:view==="area" ? hourNotes(db,current(location.trail)) : undefined,
    starters:preview ? starters(db,location.trail) : undefined};
}
