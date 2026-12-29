"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import {
  ArrowLeft, ArrowRight, ArrowUpRight, Bell, BellRing, Bookmark, CalendarDays, CalendarPlus,
  Check, ChevronRight, Clock3, MapPin, MessageCircleQuestion, RefreshCw, SlidersHorizontal,
} from "lucide-react";
import { briefUrl, questionUrl, type Question } from "@/lib/brief/model";
import { collect, cycle, groups, shift, weekdays, type Bulletin, type Group, type Settings } from "@/lib/brief/week";
import { reminder } from "@/lib/brief/calendar";
import { australian, categories, creditLine } from "@/lib/updates/model";
import { count } from "@/lib/suburbs/format";
import { Loading, Shell } from "../suburbs/Common";
import Masthead from "../suburbs/Masthead";
import Avatar, { Handle } from "../community/Avatar";
import { publicSite } from "@/lib/public/mode";
import { AddressSearch } from "@/components/public/held";
import { useSchedule, useWeek } from "./useWeek";
import { Participation, recordVisit } from "./Pilot";
import When from "./When";
import styles from "./weekly.module.css";

const day=new Intl.DateTimeFormat("en-AU",{day:"numeric",month:"short",timeZone:"Australia/Sydney"});
const stamp=(iso:string)=>day.format(new Date(iso));
const reasons={firstSeen:"First seen",published:"Published",revised:"Revised",closing:"Closes",
  issued:"Issued",registered:"Registered",updated:"Updated",
  question:"Started",response:"New reply"};

function download(today:string,weekday:number) {
  const data=reminder(location.origin,today,weekday,new Date());
  const href=URL.createObjectURL(new Blob([data],{type:"text/calendar;charset=utf-8"}));
  const a=document.createElement("a");
  a.href=href;
  a.download="addr-weekly.ics";
  a.click();
  window.setTimeout(()=>URL.revokeObjectURL(href),1000);
}

type Schedule=ReturnType<typeof useSchedule>;
function Preferences({state,close}:{state:Schedule;close:()=>void}) {
  const {settings,schedule,save}=state;
  const [draft,setDraft]=useState<Settings>(settings);
  return <form className={styles.form} onSubmit={e=>{
    e.preventDefault();
    if (draft.groups.length && save(draft)) close();
  }}>
    <label>Check for changes on
      <select aria-label="Weekly alert day" value={draft.weekday} onChange={e=>setDraft({...draft,weekday:Number(e.target.value)})}>
        {weekdays.map((name,i)=><option key={name} value={i}>{name}</option>)}
      </select>
    </label>
    <fieldset>
      <legend>Include in my digest</legend>
      {(Object.keys(groups) as Group[]).map(group=><label key={group}>
        <input type="checkbox" checked={draft.groups.includes(group)} onChange={e=>setDraft({...draft,
          groups:e.target.checked ? [...draft.groups,group] : draft.groups.filter(x=>x!==group)})}/>
        {groups[group]}
      </label>)}
    </fieldset>
    {!draft.groups.length && <p role="alert">Choose at least one topic.</p>}
    <label><input type="checkbox" checked={draft.council} onChange={e=>setDraft({...draft,council:e.target.checked})}/>
      Include council-wide updates</label>
    <p>When you visit addr on or after that day, a banner shows up if there’s news. These settings stay in this browser.</p>
    <div className={styles.controls}>
      <button type="submit" className="su-button su-primary" disabled={!draft.groups.length}>
        {schedule?"Save changes":"Turn on alerts"}
      </button>
      <button type="button" className="su-text" onClick={close}>Cancel</button>
    </div>
      {schedule && <>
        <button type="button" className="su-text" onClick={()=>{if (save(null)) close();}}>Turn off alerts</button>
        <small>If you imported a calendar reminder, remove the event in your calendar too.</small>
      </>}
  </form>;
}

function Alerts({state}:{state:Schedule}) {
  const {schedule,today,error}=state;
  const [editing,edit]=useState(false);
  const [calendar,showCalendar]=useState(false);
  const due=schedule && shift(cycle(today,schedule.weekday),7);
  const compact=!editing && !schedule;
  return <section className={styles.panel+" "+styles.alertPanel+(compact?" "+styles.compact:"")} aria-labelledby="weekly-alerts">
    <h2 id="weekly-alerts">{schedule?<BellRing size={19}/>:<Bell size={19}/>}Weekly alerts</h2>
    {editing ? <Preferences state={state} close={()=>edit(false)}/> : <>
      {schedule ? <>
        <p role="status">On for <strong>{weekdays[schedule.weekday]}s</strong> in this browser.
          {state.due ? " This week’s check is due." : " Next check "+stamp(due!)+"."}</p>
        <button type="button" className="su-text" onClick={()=>edit(true)}><SlidersHorizontal size={16}/>Edit alerts</button>
        <div className={styles.calendar}>
          <p>Want a reminder when addr is closed?</p>
          <button className="su-text" type="button" onClick={()=>{download(today,schedule.weekday);showCalendar(true);}}>
            <CalendarPlus size={17}/>Download calendar reminder</button>
          <small>Weekly at 9 am local time. No saved addresses in the file.</small>
          {calendar && <p role="status">Import the file into your calendar. To stop calendar reminders, remove the event there.</p>}
        </div>
      </> : <>
        <p>Choose a day and the topics you care about. See what’s new when you visit addr.</p>
        <button type="button" className="su-button su-primary" aria-label="Set up alerts" onClick={()=>edit(true)}>Set up <span>alerts</span> <ArrowRight size={16}/></button>
      </>}
    </>}
    {error && <p role="alert">{error}</p>}
  </section>;
}

function Discuss({question}:{question:Question}) {
  return <Link href={questionUrl(question)} prefetch={false} className={styles.topic}>
    {question.author ? <Avatar member={question.author} size={30}/> : <MessageCircleQuestion size={18}/>}
    <span><small>{question.thread ? "Join discussion in " : "Review a question for "}{question.suburb.label}</small>
      {question.title} <ArrowRight size={15}/>{question.author && <Handle member={question.author}/>}</span>
  </Link>;
}

function Story({item,baseline,questions}:{item:Bulletin;baseline?:number;questions:Question[]}) {
  const {scope,discussion}=item;
  const area=scope.label+(scope.level==="council"?" council area":"");
  const open=()=>recordVisit(baseline,"opened");
  const events={onClick:open,onAuxClick:(e:{button:number})=>{if (e.button===1) open();}};
  return <article className={styles.story} data-week-kind={item.kind}>
    <When day={item.day} label={reasons[item.kind]} act={item.kind==="closing"}/>
    <div>
    <div className={styles.meta}><span><MapPin size={14}/>{area}</span></div>
    <h3>{discussion ? <Link prefetch={false} href={item.url} {...events}>{item.title} <ArrowRight size={18}/></Link> :
      <a href={item.url} target="_blank" rel="noreferrer" {...events}>{item.title} <ArrowUpRight size={18} aria-label="Open original"/></a>}</h3>
    {item.summary && <p className={styles.summary}>{item.summary}</p>}
    {item.match==="headline" && <p className={styles.summary}>The headline names this suburb. Check the council notice for the area affected.</p>}
    {item.match==="project" && <p className={styles.summary}>Council lists this suburb on the project page. Check the page for the exact site.</p>}
    {item.match==="permit" && <p className={styles.summary}>Use the council reference to check the exact site.</p>}
    {discussion ? <div className={styles.byline}>
      <Avatar member={discussion.author} size={26}/><Handle member={discussion.author}/>
      <span>{discussion.respondents ? count(discussion.respondents,"other member")+" joined" : "Open for replies"}</span>
    </div> : <div className={styles.byline}>
      <span>{item.publisher}</span>
      {item.category && <span>{categories[item.category]}</span>}
      {item.reference && <span>{item.reference}</span>}
    </div>}
    {!discussion && (item.credit || item.checked) && <details><summary>Source details</summary>
      {item.credit && <p>{creditLine(item.credit,item.day.slice(0,4),item.checked)}</p>}
      {item.checked && <p>Last import {day.format(item.checked)}</p>}
    </details>}
    {questions.length===1 && <Discuss question={questions[0]}/>}
    {questions.length>1 && <details className={styles.choices}>
      <summary>Choose a suburb to discuss this update</summary>
      {questions.map(q=><Discuss key={q.suburb.key} question={q}/>)}
    </details>}
    </div>
  </article>;
}

function Empty() {
  return <section className={styles.empty}>
    <h2>Choose your first place</h2>
    <p>Find {publicSite ? "a suburb" : "a suburb, street or home"} and save it in Local brief. You’ll see the past seven days here.</p>
    <AddressSearch destination="brief"/>
    <Link prefetch={false} href={briefUrl("21755")} className="su-text">Try Mooroolbark, VIC <ArrowRight size={16}/></Link>
  </section>;
}

export default function WeeklyDigest() {
  const state=useSchedule(true);
  const {settings,today}=state;
  const {places,weeks,failed,gone,drop,error,pending,reload}=useWeek(true,today);
  const [filter,setFilter]=useState<Group|"all">("all");
  const [localOnly,setLocalOnly]=useState(false);
  const stories=collect(weeks,settings);
  const group=stories.length && filter!=="all" && settings.groups.includes(filter) ? filter : "all";
  const selection=localOnly ? stories.filter(s=>s.scope.level!=="council") : stories;
  const shown=group==="all" ? selection : selection.filter(s=>s.group===group);
  // A shared council story can have a different thread in each town.
  // Never choose the posting suburb by the order of a private shortlist.
  function discussions(story:Bulletin) {
    if (!settings.groups.includes("discussions") || story.discussion) return [];
    if (story.scope.level!=="council") return story.question ? [story.question] : [];
    const options=new Map<string,Question>();
    for (const week of weeks) {
      const related=week.notices?.find(n=>n.url===story.url && n.scope.key===story.scope.key);
      if (related?.question) options.set(related.question.suburb.key,related.question);
    }
    return [...options.values()];
  }
  // A closing date can put an unchanged item in a digest. Count only
  // material that actually arrived after a complete saved-place review.
  const baselines=new Map<Bulletin,number>();
  let reviewedAt:number|undefined;
  for (const week of weeks) {
    const at=places.find(p=>p.id===week.place)?.review?.at;
    if (!at || australian.format(at)>=today || !week.notices || !week.threads) continue;
    reviewedAt=at;
    for (const item of [...week.notices,...week.threads]) {
      if (item.changed>at) baselines.set(item,at);
    }
  }
  const changed=shown.some(item=>baselines.has(item));
  useEffect(()=>recordVisit(reviewedAt,changed?"changed":"returned"),[reviewedAt,changed]);
  const held=weeks.some(w=>w.held);
  const project=group==="all" && !held && !failed && settings.groups.includes("discussions") &&
    settings.groups.includes("projects") && weeks.find(w=>w.project)?.project;
  const scene=weeks[0]?.landscape;
  const broader=stories.filter(t=>t.scope.level==="council").length;
  return <Shell active="Weekly digest" search={pending || places.length>0}><main className={"su-width "+styles.page}>
    <nav className={styles.bar} aria-label="Digest navigation">
      <Link href="/brief" prefetch={false} className="su-text"><ArrowLeft size={16}/>Local brief</Link>
      {!!places.length && <button className="su-text" disabled={pending} type="button" onClick={reload}>
        <RefreshCw size={15}/>Check again</button>}
    </nav>
    <Masthead key={scene} id="digest-title" scene={scene??"21755"} sal={weeks[0]?.sal??"21755"} title="Weekly digest"
      path={<div className={styles.range}><CalendarDays size={16}/>{today ? stamp(shift(today,-6))+" – "+stamp(today)+" "+today.slice(0,4) : "Past seven days"}</div>}
      text={pending ? "Checking your saved places…" : !places.length ? "A week of local news, in one place." :
        !weeks.length ? "Your saved places couldn’t be checked." :
          broader===stories.length && broader ? count(broader,"council-wide update")+"." :
            broader ? count(stories.length-broader,"local update")+" · "+broader+" council-wide." :
              count(stories.length,"update")+(weeks.length===1 ? " for " : " across ")+count(weeks.length,"saved place")+"."}/>
    {pending ? <div className={styles.pending}><Loading text="Checking saved places…"/></div> :
      !places.length ? <div className={styles.columns}><Empty/><aside className={styles.side}>
        {state.schedule && <Alerts state={state}/>}
        <Participation today={today} ready={false}/>
      </aside></div> :
      <div className={styles.columns}>
        <div className={styles.stream}>
          {failed>0 && <div className={styles.caution} role="alert">
            Couldn’t check all sources for {count(failed,"saved place")}. <button type="button" className="su-text" onClick={reload}>Try again</button>
          </div>}
          {gone.map(place=><div key={place.id} className={styles.caution}>
            {place.label} is no longer in the register, so there’s nothing to check. <button type="button" className="su-text" onClick={()=>drop(place)}>Remove it</button>
          </div>)}
          {error && <p role="alert">{error}</p>}
          {held && <p className={styles.caution}><Clock3 size={15}/>Some notices are waiting for a fresh source check.</p>}
          {weeks.length>0 && <>
            {stories.length>0 && settings.groups.length>1 && <div role="group" className={styles.filter} aria-label="Filter weekly digest">
              {(["all",...settings.groups] as const).map(k=><button type="button" key={k} aria-pressed={group===k} onClick={()=>setFilter(k)}>
                {k==="all"?"All":groups[k]} <span>{k==="all"?selection.length:selection.filter(s=>s.group===k).length}</span>
              </button>)}
            </div>}
            {broader>0 && <label className={styles.scope}>
              <input type="checkbox" checked={!localOnly} onChange={e=>setLocalOnly(!e.target.checked)}/>
              Show council-wide updates ({broader})
            </label>}
            {shown.length ? shown.map(item=><Story key={item.url} item={item} baseline={baselines.get(item)}
              questions={discussions(item)}/>) :
              <div className={styles.quiet}>
                <h2>{failed?"No matching items from available sources":held?"Waiting for a fresh source check":
                  project && !stories.length?"No new updates this week":"Nothing new in this selection"}</h2>
                {group!=="all" ? <button type="button" className="su-text" onClick={()=>setFilter("all")}>See all topics</button> :
                  localOnly && broader>0 ? <p>Only council-wide updates matched your saved places this week.</p> :
                  !project && <p>Open a saved place for its full brief, including older notices and housing figures.</p>}
                {project && <section className={styles.background} aria-label="From your local brief">
                  <h3>From your local brief</h3>
                  <a href={project.url} target="_blank" rel="noreferrer">{project.title} <ArrowUpRight size={16} aria-label="Open original"/></a>
                  <small>Reviewed by addr {stamp(project.reviewedOn)}</small>
                  <Discuss question={project.question}/>
                </section>}
              </div>}
            {state.due && !failed && !!stories.length && <button type="button" className="su-button" onClick={()=>state.save(settings,true)}>
              <Check size={17}/>Mark digest read</button>}
            <p className={styles.note}>The past seven days include new records{publicSite ? " and corrections" : ", corrections and discussions"}. Closing dates look a week ahead. Shared sources appear once. Council-wide updates may cover other suburbs.</p>
          </>}
        </div>
        <aside className={styles.side}>
          {(state.schedule || weeks.length>0 && !failed && (!held || stories.length>0)) && <Alerts state={state}/>}
          <section className={styles.panel}>
            <h2><Bookmark size={18}/>Saved places</h2>
            {places.map(p=><Link className={styles.place} href={briefUrl(p.id)} key={p.id} prefetch={false}>
              {p.label}<ChevronRight size={16}/></Link>)}
            {publicSite ? <p>To remove a place, open its brief and press Saved.</p> :
              <Link className="su-text" href="/reports" prefetch={false}>Manage saved places <ArrowRight size={15}/></Link>}
          </section>
          <Participation today={today} ready={places.some(p=>!!p.review)}/>
        </aside>
      </div>}
  </main></Shell>;
}
