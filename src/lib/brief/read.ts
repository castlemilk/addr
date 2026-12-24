import { existsSync } from "node:fs";
import { DatabaseSync } from "node:sqlite";
import { resolvePlace } from "../community/places";
import { citation, current, threadUrl, type Place } from "../community/model";
import { publicHeadlines } from "../community/read";
import { linked } from "../community/citations";
import { communityFile } from "../community/storage";
import { publicMode } from "../public/mode";
import { recentRecords, suggestions } from "../community/suggestions";
import { bad, snapshot, suburbByCode, words } from "../suburbs/database";
import { period } from "../suburbs/format";
import type { Profile } from "../suburbs/types";
import { coverage } from "../updates/scope";
import { australian, eventDay } from "../updates/model";
import { distinct, shift, type Bulletin, type Week } from "./week";
import { weeklyGroup } from "./relevance";
import type { Brief, Highlight, LocalFacts, Question } from "./model";

// A read must not create the community database. The public site returns before
// this, and never opens one even where a file is left on the server.
function discussions() {
  const file=communityFile();
  return !publicMode() && existsSync(file) ? new DatabaseSync(file,{readOnly:true}) : undefined;
}

function localityFacts(sal:string):LocalFacts {
  const {db,release}=snapshot();
  const suburb=suburbByCode(db,sal);
  const row=db.prepare("SELECT json_extract(evidence,'$.census') AS census FROM profile WHERE sal=?").get(sal);
  const census:Profile["census"]|undefined=row?.census ? JSON.parse(String(row.census)) : undefined;
  const median=suburb.price!=null && suburb.period ? {price:suburb.price,period:period(suburb)} : undefined;
  const sources=release.sources.filter(s=>s.id==="census" || (median && s.id==="vg_"+suburb.state.toLowerCase()))
    .map(({attribution,licence,vintage,url})=>({attribution,licence,vintage,url}));
  return {residents:suburb.population,dwellings:census?.dwelling_count,houses:census?.pct_separate_house,
    apartments:census?.pct_flat_apartment,median,sources};
}

// A council may publish one feed for dozens of towns. Use a name in its
// headline only to order already-matched notices. It never changes the
// evidence, the scope shown to readers or where a post can be published.
function noticePriority(item:Highlight,suburb:string) {
  if (item.scopes[0].level!=="council" || item.closesOn) return 0;
  const title=" "+words(item.title)+" ";
  if (/\b(awards?|wins?|mayoral|deputy mayor|mayor s message|vacanc(?:y|ies)|job opportunities|competitions?)\b/.test(title)) return 4;
  const index=title.indexOf(" "+suburb+" ");
  if (suburb.length>=4 && index>=0) {
    const before=title.slice(0,index);
    const after=title.slice(index+suburb.length+2);
    if (!/\b(greater|north|south|east|west|upper|lower|mount)$/.test(before) &&
      !/^(north|south|east|west|shire|council|city|valley|road|rd|street|st|lane|avenue|highway|drive|parkway)\b/.test(after)) return 1;
  }
  if (item.category==="planning" || item.category==="works" ||
    /\b(housing|rezoning|planning scheme|development applications?|building permits?|council rates|roadworks|footpaths?|stormwater)\b/.test(title)) return 2;
  return 3;
}

function highlights(trail:Place[],broader:string[],now:number) {
  // Match the register path, never the place name. Keep state/territory
  // context separate so it can never crowd out a local match.
  const records=recentRecords(current(trail),broader.filter(key=>key!=="AU"),now,"brief");
  if (!records) return;
  const news:{item:Highlight;priority:number}[]=[],housing:Highlight[]=[],wider:Highlight[]=[];
  const suburb=words(trail[2].label);
  let approvals:Highlight|undefined;
  const urls=new Set<string>(),series=new Set<string>();
  for (const record of records) {
    const {url,observation,scopes,age,checked,stale,credit,match}=record;
    if (urls.has(url)) continue;
    const item={...citation(record),checked,stale,credit,match,contentRevision:record.contentRevision};
    if (scopes[0].level==="state") {
      if (observation?.measure==="approvals") approvals??=item;
      else if (!observation && (age<=45 || record.closesOn) &&
        (["consultation","planning","legislation"].includes(item.category) ||
          (trail[1].key==="ACT" && item.category==="transport"))) wider.push(item);
      urls.add(url);
      continue;
    }
    if (observation) {
      // Compare the same measure and geography, without summing councils
      // that share a suburb. The first eligible edition is the most recent.
      if (scopes[0].level!=="council" || !["approvals","weeklyRent"].includes(observation.measure)) continue;
      const key=scopes[0].key+"/"+observation.measure;
      if (series.has(key)) continue;
      series.add(key);
      housing.push(item);
    } else {
      const recentService=record.category==="transport" && record.effectiveOn && record.effectiveOn<=australian.format(now) &&
        record.effectiveOn>=shift(australian.format(now),-45);
      if (age>45 && !record.closesOn && !recentService && record.category!=="works" && record.category!=="planning") continue;
      news.push({item,priority:noticePriority(item,suburb)});
    }
    urls.add(url);
  }
  if (!housing.length && approvals) housing.push(approvals);
  // Stable sort preserves the closing date and recency order in each group.
  const local=news.sort((a,b)=>a.priority-b.priority).slice(0,3).map(n=>n.item);
  return {news:local.length ? local : wider.slice(0,2),housing};
}

function briefPlace(key:string) {
  const location=resolvePlace(key);
  if (location.trail.length<3) bad("Choose a suburb, street or address for a local brief.");
  return location;
}

type TopicSource=Pick<Highlight,"id"|"revision"|"url"|"scopes"|"match">;
function questions(db:DatabaseSync|undefined,trail:Place[],items:TopicSource[],now:number) {
  // Reuse Topics and its review step. No address, account or private notes
  // go into a suggested question, even when starting at a property.
  const suburb=trail[2];
  const publicItems=items.filter(r=>r.match!=="permit" && r.scopes.every(s=>s.level!=="property"));
  const result=new Map<string,Question>();
  if (!publicItems.length) return result;
  const threads=db ? linked(db,[suburb.key],publicItems) : {};
  const {prompts}=suggestions(trail.slice(0,3),now);
  for (const {id,revision} of publicItems) {
    const thread=threads[id];
    if (thread) {
      result.set(id,{suburb,title:thread.title,source:id,thread:thread.id,author:thread.author});
      continue;
    }
    const prompt=prompts.find(p=>p.sources[0].id===id && p.sources[0].revision===revision);
    if (prompt) result.set(id,{suburb,title:prompt.title,source:id});
  }
  return result;
}

// The weekly view looks past the three featured stories. It returns one
// public location at a time. Selection and deduplication across saved places
// happen only in the browser.
export function readWeek(key:string,now=Date.now()):Week {
  const {trail,landscape}=briefPlace(key);
  const place=current(trail);
  const today=australian.format(now);
  const start=shift(today,-6),end=shift(today,6);
  const week:Week={place:place.key,sal:trail[2].key,landscape,today,start,held:0};
  const candidates:TopicSource[]=[];
  let project:(TopicSource & Pick<Highlight,"title"|"reviewedOn">)|undefined;
  try {
    const {councils}=coverage([trail]);
    const nearby=[...trail.slice(2),...councils].map(p=>p.key);
    const records=recentRecords(place,nearby,now,"week");
    if (records) {
      const notices:Bulletin[]=[];
      const held=new Set<string>();
      for (const r of records) {
        const published=eventDay(r);
        const first=australian.format(r.firstSeen),changed=australian.format(r.contentChanged);
        const due=r.closesOn && r.closesOn>=today && r.closesOn<=end;
        // An operator may refine an old project while first cataloguing it.
        // On that day keep the original release date, even after an edit.
        const backfill=r.manual && first===changed && (!published || published<start);
        const revised=r.contentRevision>1 && !backfill;
        const correction=revised && changed>=start && r.contentChanged<=now;
        const day=due ? r.closesOn! : correction ? changed : published??first;
        // Importing an old story, re-indexing its location or changing
        // a relay timestamp alone must not create a new alert.
        if (r.manual && !published && !due && !correction) continue;
        if (!due && !correction && (day<start || day>today || first<start || revised)) continue;
        const group=weeklyGroup(r);
        if (!group) continue;
        if (r.stale || !r.checked) {held.add(r.url);continue;}
        candidates.push(r);
        const {id,title,summary,url,category,publisher,credit,reference,checked,match}=r;
        notices.push({id,title,summary,url,category,publisher,credit,reference,checked,match,day,scope:r.scopes[0],changed:r.contentChanged,
          kind:due?"closing":correction?"revised":r.updatedOn?"updated":r.publishedOn?"published":
            r.registeredOn?"registered":r.issuedOn?"issued":"firstSeen",
          group});
      }
      for (const n of notices) held.delete(n.url);
      week.held=held.size;
      week.notices=distinct(notices);
      if (!held.size && week.notices.every(n=>n.scope.level==="council")) {
        // Only an explicitly checked local project can give a quiet week
        // a conversation starter. Keep it out of the new items above.
        project=records.find(r=>r.reviewedOn && !r.stale && r.match!=="permit" &&
          ["street","suburb"].includes(r.scopes[0].level) && ["works","planning","transport"].includes(r.category) &&
          !notices.some(n=>n.url===r.url));
        if (project) candidates.push(project);
      }
    }
  } catch {
    // A failed archive check is distinct from a quiet week.
  }
  if (publicMode()) return {...week,threads:[]};
  let db:DatabaseSync|undefined;
  try {
    db=discussions();
    // Start a day early in UTC, then apply the exact local calendar cut.
    const threads=db ? publicHeadlines(db,trail,Date.parse(start)-86400000) : [];
    week.threads=threads.filter(t=>t.lastParticipation<=now && australian.format(t.lastParticipation)>=start)
      .map(t=>({id:"thread-"+t.id,url:threadUrl(t.id),title:t.title,scope:t.place,
        day:australian.format(t.lastParticipation),changed:t.lastParticipation,kind:t.respondents?"response":"question",
        group:"discussions",discussion:t}));
    if (week.notices && candidates.length) {
      const local=questions(db,trail,candidates,now);
      for (const notice of week.notices) notice.question=local.get(notice.id);
      const question=project && local.get(project.id);
      if (question && project?.reviewedOn && !week.threads.length) {
        week.project={title:project.title,url:project.url,reviewedOn:project.reviewedOn,question};
      }
    }
  } catch {
    // Keep official sources accessible during a discussion outage.
  } finally {db?.close();}
  return week;
}

export function readBrief(key:string,now=Date.now()):Brief {
  const location=briefPlace(key);
  const {trail}=location;
  const {broader,councils,partial}=coverage([trail]);
  const brief:Brief={location,councils,partial:!!partial.length,facts:localityFacts(trail[2].key)};
  try {
    brief.highlights=highlights(trail,broader,now);
  } catch {
    // Keep public discussions usable during an archive outage.
  }
  // Community is closed there, so a notice comes without a question to post.
  if (publicMode()) return {...brief,conversations:[]};
  let db:DatabaseSync|undefined;
  try {
    db=discussions();
    brief.conversations=db ? publicHeadlines(db,trail) : [];
    if (brief.highlights) {
      const {news,housing}=brief.highlights;
      brief.question=questions(db,trail,[...news,...housing],now).values().next().value;
    }
  } catch {
    // A failed discussion lookup must not discard a source-backed notice.
  } finally {
    db?.close();
  }
  return brief;
}
