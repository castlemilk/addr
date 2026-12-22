import type { DatabaseSync, SQLOutputValue } from "node:sqlite";
import type { Place } from "../community/model";
import { EvidenceError } from "../explorer/evidence-error";
import { bad, words } from "../suburbs/database";
import { withReader } from "./database";
import { categories, levels, pageSize, type Entry, type History, type Publisher, type Updates, type Update } from "./model";
import { coverage, type Target } from "./scope";

export function entry(row:Record<string,SQLOutputValue>):Entry {
  const update:Update=JSON.parse(String(row.document));
  // Put the location that matched this request first in a multi-place notice.
  const index=update.scopes.findIndex(p=>p.key===row.matched);
  if (index>0) update.scopes.unshift(...update.scopes.splice(index,1));
  return {...update,id:String(row.id),source:String(row.source),firstSeen:Number(row.first_seen),
    changed:Number(row.changed),revision:Number(row.revision)};
}

// A story may be syndicated. Even if a relay has not caught up with a
// withdrawal, it must not offer a second path to start a discussion.
export function withdrawnLinks(db:DatabaseSync,urls:string[]) {
  if (!urls.length) return new Set<string>();
  const rows=db.prepare(`SELECT url FROM items WHERE url IN (SELECT value FROM json_each(?))
    AND json_extract(document,'$.stage')='withdrawn'`).all(JSON.stringify(urls));
  return new Set(rows.map(r=>String(r.url)));
}

function publications(db:DatabaseSync,rows:Record<string,SQLOutputValue>[]) {
  const withdrawn=withdrawnLinks(db,rows.map(r=>String(r.url)));
  return rows.map(row=>{
    const result=entry(row);
    if (withdrawn.has(result.url)) result.withdrawn=true;
    return result;
  });
}

export function readUpdates(query:URLSearchParams,trails:Place[][]):Updates {
  const scope=query.get("scope")??"all",kind=query.get("kind"),source=query.get("source");
  const sort=query.get("sort")??"local",q=query.get("q")?.trim()??"";
  const offset=Number(query.get("offset")??0);
  const council=/^LGA:\d{5}$/.test(scope);
  if ((!["all","within","here"].includes(scope) && !Object.hasOwn(levels,scope) && !council) ||
    (kind && !Object.hasOwn(categories,kind)) || (source && !/^[a-z0-9-]{1,64}$/.test(source)) ||
    !["local","latest"].includes(sort) || !Number.isInteger(offset) || offset<0 || offset>1000000 ||
    q.length>128) bad("Check the update filters.");
  const {here,broader,partial,councils}=coverage(trails);
  return withReader(db=>{
    const page:Updates={sources:[],results:[],partial,councils,counts:{},total:0,offset};
    if (!db || !here.length) return page;
    const sources=db.prepare("SELECT id,name,url,credit,targets,success,failure,skipped,manual FROM sources ORDER BY name,id").all();
    // Regional relays are scoped to a state at configuration time. Show
    // a local reader only relays that actually carry items for their area.
    const regions=here.includes("AU") ? null : new Set(db.prepare(`SELECT DISTINCT i.source
      FROM locations l JOIN items i ON i.id=l.item WHERE i.source LIKE 'region-%'
        AND l.area IN (SELECT value FROM json_each(?))
      UNION SELECT DISTINCT i.source FROM locations l JOIN items i ON i.id=l.item
        WHERE i.source LIKE 'region-%' AND l.target=l.area AND l.target IN (SELECT value FROM json_each(?))`)
      .all(JSON.stringify(here),JSON.stringify(broader)).map(r=>r.source));
    for (const row of sources) {
      if (regions && String(row.id).startsWith("region-") && !regions.has(row.id)) continue;
      const targets:Target[]=JSON.parse(String(row.targets));
      if (!targets.some(t=>broader.includes(t.scope.key) || t.ancestors.some(key=>here.includes(key)))) continue;
      page.sources.push({id:String(row.id),name:String(row.name),url:String(row.url),credit:row.credit ? String(row.credit) : undefined,
        skipped:Number(row.skipped),manual:!!row.manual,stale:!!row.success && !row.manual && Date.now()-Number(row.success)>86400000,
        scopes:targets.map(t=>t.scope),success:row.success as number|null,failed:!!row.failure} satisfies Publisher);
    }
    // Every item has AU in its indexed path. For the unfiltered national
    // feed, walk the date index and look up the latest copy of each URL
    // instead of ranking the entire archive to show the first twelve links.
    if (here.length===1 && here[0]==="AU" && scope==="all" && !kind && !source && !q) {
      const counts=db.prepare(`SELECT level,count(DISTINCT url) AS n FROM locations
        JOIN items ON items.id=locations.item WHERE area='AU' GROUP BY level`).all();
      for (const row of counts) page.counts[row.level as keyof typeof levels]=Number(row.n);
      page.total=Number(db.prepare("SELECT count(DISTINCT url) AS n FROM items").get()?.n);
      page.results=publications(db,db.prepare(`SELECT i.* FROM items i WHERE i.id=(SELECT id FROM items copy
        WHERE copy.url=i.url ORDER BY changed DESC,id LIMIT 1)
        ORDER BY day DESC,changed DESC,id LIMIT ? OFFSET ?`).all(pageSize,offset));
      return page;
    }
    // Match a child via its indexed path, or a broader item via its *direct*
    // target only. Joining both sides on an ancestor would leak sibling streets.
    const args:(number|string)[]=[JSON.stringify(here),JSON.stringify(broader)];
    const filters:string[]=[];
    if (kind) {filters.push("i.category=?");args.push(kind);}
    if (source) {filters.push("i.source=?");args.push(source);}
    for (const token of words(q).split(" ").filter(Boolean).slice(0,16)) {
      filters.push("instr(i.search,?)>0");args.push(token);
    }
    const conditions=filters.length ? " WHERE "+filters.join(" AND ") : "";
    const common=`WITH here AS (SELECT value FROM json_each(?)), broader AS (SELECT value FROM json_each(?)),
      hits AS (
        SELECT item,level,target,CASE WHEN area=target THEN 0 ELSE 1 END AS proximity
        FROM locations WHERE area IN here
        UNION ALL
        SELECT item,level,target,CASE level WHEN 'country' THEN 6 WHEN 'state' THEN 5
          WHEN 'council' THEN 4 WHEN 'suburb' THEN 3 ELSE 2 END
        FROM locations WHERE target IN broader AND area=target AND target NOT IN here
      ), matches AS (
        SELECT i.id,i.url,i.day,i.changed,level,target,proximity FROM hits JOIN items i ON i.id=hits.item`+conditions+")";
    for (const row of db.prepare(common+" SELECT level,count(DISTINCT url) AS n FROM matches GROUP BY level").all(...args)) {
      page.counts[row.level as keyof typeof levels]=Number(row.n);
    }
    const filter=scope==="here" ? " WHERE proximity=0" : scope==="within" ? " WHERE proximity<=1" :
      scope==="all" ? "" : council ? " WHERE target=?" : " WHERE level=?";
    if (council || Object.hasOwn(levels,scope)) args.push(scope);
    // A story can occur in a local and a state feed, or at several followed
    // places. Deduplicate *before* counting and paging, preferring the closest.
    const ranked=common+`, ranked AS (
      SELECT id,target,row_number() OVER(PARTITION BY url ORDER BY proximity,changed DESC,id,target) AS pick,proximity
      FROM matches`+filter+")";
    page.total=Object.hasOwn(levels,scope) ? page.counts[scope as keyof typeof levels]??0 :
      Number(db.prepare(common+" SELECT count(DISTINCT url) AS n FROM matches"+filter).get(...args)?.n);
    const local=sort==="local" && !here.includes("AU");
    const rows=db.prepare(ranked+` SELECT i.*,r.target AS matched FROM ranked r JOIN items i ON i.id=r.id
      WHERE pick=1 ORDER BY `+(local ? "max(1,r.proximity)," : "")+"i.day DESC,i.changed DESC,i.id LIMIT ? OFFSET ?")
      .all(...args,pageSize,offset);
    page.results=publications(db,rows);
    return page;
  });
}

export function history(id:string):History {
  if (!/^[a-f0-9]{32}$/.test(id)) bad("Invalid update link.");
  return withReader(db=>{
    const rows=db?.prepare(`SELECT revision,changed,document FROM items WHERE id=? UNION ALL
      SELECT revision,changed,document FROM history WHERE item=? ORDER BY revision DESC LIMIT 50`).all(id,id);
    if (!rows?.length) throw new EvidenceError(404,"We couldn’t find this update.");
    return rows.map(r=>({revision:Number(r.revision),changed:Number(r.changed),update:JSON.parse(String(r.document))}));
  });
}
