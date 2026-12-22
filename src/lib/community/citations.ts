import type { DatabaseSync } from "node:sqlite";
import { EvidenceError } from "../explorer/evidence-error";
import { withReader } from "../updates/database";
import { entry, withdrawnLinks } from "../updates/read";
import { coverage } from "../updates/scope";
import { member } from "./accounts";
import { citation, current, type Citation, type Links, type Place, type SourceRef, type Topic } from "./model";

export class AlreadyDiscussed extends EvidenceError {
  constructor(readonly thread:number) {
    super(409,"Someone has already started this discussion here. Your draft hasn’t been posted.");
  }
}

export function sourceRefs(value:unknown):SourceRef[] {
  if (value===undefined) return [];
  if (!Array.isArray(value) || !value.length || value.length>3 || value.some(ref=>!ref ||
    typeof ref.id!=="string" || !/^[a-f0-9]{32}$/.test(ref.id) || !Number.isSafeInteger(ref.revision) || ref.revision<1 ||
    (ref.target!==undefined && (typeof ref.target!=="string" || !ref.target)))) {
    throw new EvidenceError(400,"Choose up to three saved updates.");
  }
  return value.map(({id,revision,target})=>({id,revision,target}));
}

export function sameDraft(db:DatabaseSync,thread:number,refs:SourceRef[]) {
  const saved=db.prepare("SELECT item,revision,json_extract(document,'$.scopes[0].key') AS target FROM citations WHERE thread=? ORDER BY position").all(thread);
  return saved.length===refs.length && saved.every((row,i)=>row.item===refs[i].id && row.revision===refs[i].revision &&
    (refs[i].target===undefined || refs[i].target===row.target));
}

// Never trust a submitted URL, publisher, question or statistic as source
// evidence. Resolve the specific versions the author reviewed in one snapshot.
export function resolveSources(trail:Place[],refs:SourceRef[]) {
  if (!refs.length) return [];
  const place=current(trail).key;
  const {broader}=coverage([trail]);
  const sources=withReader(archive=>{
    // Multi-place notices can be filed under a different area first.
    // Keep the reviewed match only if it also covers this posting place.
    const match=archive?.prepare(`SELECT i.*,s.name,l.target AS matched
      FROM items i JOIN sources s ON s.id=i.source JOIN locations l ON l.item=i.id
      WHERE i.id=$item AND ($target IS NULL OR l.target=$target)
        AND (l.area=$place OR (l.target=l.area AND l.target IN (SELECT value FROM json_each($areas))))
      ORDER BY l.target=$place DESC,l.area=$place DESC,l.target LIMIT 1`);
    const selected=refs.map(ref=>{
      const row=match?.get({$item:ref.id,$target:ref.target??null,$place:place,$areas:JSON.stringify(broader)});
      if (!row || row.revision!==ref.revision) throw new EvidenceError(409,"A source changed or doesn’t match this place. Refresh before posting.");
      const record=entry(row);
      return citation(record,String(row.name));
    });
    if (archive && withdrawnLinks(archive,selected.map(s=>s.url)).size) {
      throw new EvidenceError(409,"This update was withdrawn. Choose a current source.");
    }
    return selected;
  });
  if (new Set(sources.map(s=>s.url)).size!==sources.length) throw new EvidenceError(400,"Choose distinct sources.");
  return sources;
}

export function attach(db:DatabaseSync,thread:number,trail:Place[],refs:SourceRef[]) {
  if (!refs.length) return;
  const place=current(trail).key;
  const sources=resolveSources(trail,refs);
  // A source can provide context for several questions. Only a lead story
  // claims a discussion, at the exact posting place, while the post is visible.
  const existing=linked(db,[place],[sources[0]])[sources[0].id];
  if (existing) throw new AlreadyDiscussed(existing.id);
  const save=db.prepare("INSERT INTO citations(thread,position,item,url,revision,document) VALUES(?,?,?,?,?,?)");
  sources.forEach((s,i)=>save.run(thread,i,s.id,s.url,s.revision,JSON.stringify(s)));
}

export function linked(db:DatabaseSync,places:string[],records:Pick<Citation,"id"|"url">[]):Links {
  const result:Links={};
  if (!places.length || !records.length) return result;
  const rows=db.prepare(`WITH selected AS (
      SELECT json_extract(value,'$.id') AS item,json_extract(value,'$.url') AS url FROM json_each(?)
    ) SELECT s.item,p.id,p.title,p.topic,p.persona,m.name,m.avatar,
      (SELECT count(*) FROM posts r WHERE r.thread=p.id AND r.deleted IS NULL AND r.hidden IS NULL) AS replies
    FROM selected s JOIN citations c ON c.item=s.item OR c.url=s.url
    JOIN posts p ON p.id=c.thread JOIN members m ON m.id=p.member
    WHERE c.position=0 AND p.hidden IS NULL AND p.deleted IS NULL AND p.place IN (SELECT value FROM json_each(?))
    ORDER BY p.id DESC`).all(JSON.stringify(records.map(({id,url})=>({id,url}))),JSON.stringify(places));
  for (const row of rows) {
    result[String(row.item)]??={id:Number(row.id),title:String(row.title),topic:row.topic as Topic,
      replies:Number(row.replies),author:member(row)};
  }
  return result;
}

export function threadSources(db:DatabaseSync,ids:number[]) {
  const grouped=new Map<number,Citation[]>();
  if (!ids.length) return grouped;
  const saved=db.prepare(`SELECT thread,document FROM citations
    WHERE thread IN (SELECT value FROM json_each(?)) ORDER BY thread,position`).all(JSON.stringify(ids));
  if (!saved.length) return grouped;
  const sources:Citation[]=saved.map(row=>{
    const thread=Number(row.thread);
    const record:Citation=JSON.parse(String(row.document));
    const citations=grouped.get(thread)??[];
    citations.push(record);
    grouped.set(thread,citations);
    return record;
  });
  // A problem with the importer must never make the discussion unreadable.
  try {
    withReader(archive=>{
      if (!archive) return;
      const withdrawn=withdrawnLinks(archive,sources.map(s=>s.url));
      const current=archive.prepare("SELECT revision,json_extract(document,'$.stage') AS stage FROM items WHERE id=?");
      for (const source of sources) {
        const now=current.get(source.id);
        if (now && now.revision!==source.revision) source.changedSincePost=true;
        if (now?.stage==="withdrawn" || withdrawn.has(source.url)) source.withdrawn=true;
      }
    });
  } catch { /* The cited edition remains available from the thread. */ }
  return grouped;
}
