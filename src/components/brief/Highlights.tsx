import { useState } from "react";
import { publicSite } from "@/lib/public/mode";
import Link from "next/link";
import { ArrowRight, ArrowUpRight, MessageCircleQuestion, MessagesSquare, MapPin } from "lucide-react";
import { current, placeUrl, threadUrl, updatesUrl } from "@/lib/community/model";
import { questionUrl, type Brief, type Highlight, type Review } from "@/lib/brief/model";
import { count, money, number } from "@/lib/suburbs/format";
import { categories, creditLine, describe, eventDay, stages, type History } from "@/lib/updates/model";
import Avatar, { Handle } from "../community/Avatar";
import { useRead } from "../community/client";
import { deadline } from "../community/Sources";
import { recordVisit } from "./Pilot";
import When from "./When";
import styles from "./brief.module.css";

const calendar=new Intl.DateTimeFormat("en-AU",{day:"numeric",month:"short",year:"numeric",timeZone:"Australia/Sydney"});
export const date=(value:number|string)=>calendar.format(new Date(value));
type Changes=Record<string,string>;
type Props={brief:Brief;labels:Changes;review?:Review};

function Badge({label}:{label?:string}) {
  return label ? <strong className={styles.badge}>{label}</strong> : null;
}

// Request only the public record history. The version a visitor last read
// stays in this tab and is never part of the request.
function Previous({id,revision}:{id:string;revision:number}) {
  const [open,setOpen]=useState(false);
  const {data,pending,error,reload}=useRead<History>(open ? "/api/updates?history="+id : "");
  const earlier=data?.find(v=>v.revision===revision);
  const old=earlier?.update;
  return <details className={styles.previous} onToggle={event=>setOpen(event.currentTarget.open)}>
    <summary>See the version you reviewed</summary>
    {pending ? <p role="status">Loading earlier version…</p> :
      error ? <p role="alert">Couldn’t load this version. <button className="su-text" onClick={reload}>Try again</button></p> :
      earlier && old ? <>
        <p>Version {revision} · Archived {date(earlier.changed)}</p>
        <strong>{old.title}</strong>
        {old.summary && <p>{old.summary}</p>}
        {old.observation && ["approvals","weeklyRent"].includes(old.observation.measure) &&
          <p>{describe(old.observation.measure,old.observation.period)} · {old.observation.measure==="weeklyRent" ?
          money(old.observation.value)+" per week" : count(old.observation.value,"dwelling")+" approved"}</p>}
        <p>{old.scopes.map(scope=>scope.label).join(", ")}
          {old.stage && " · "+stages[old.stage]}
          {old.closesOn && " · Closing date "+date(old.closesOn)}</p>
      </> : <p>The earlier version is no longer in this archive.</p>}
  </details>;
}

function openChanged(label?:string,review?:Review) {
  if (!label || !review) return {};
  const opened=()=>recordVisit(review.at,"opened");
  return {onClick:opened,onAuxClick:(e:{button:number})=>{if (e.button===1) opened();}};
}

const stamp=(item:Highlight)=>item.updatedOn ? "Updated" : item.registeredOn && !item.publishedOn ? "Registered" :
  item.issuedOn && !item.publishedOn ? "Issued" : "Published";

// A closing date matters most. Otherwise, show the date that the publisher gave.
function Timing({item}:{item:Highlight}) {
  const day=eventDay(item);
  if (item.closesOn) {
    const [verb]=deadline(item).split(" ");
    return <When day={item.closesOn} label={verb} act={verb==="Closes"}/>;
  }
  return day ? <When day={day} label={stamp(item)}/> : item.reviewedOn ? <When day={item.reviewedOn} label="Reviewed"/> :
    <When day={item.firstSeen} label="First seen"/>;
}

function Source({item,review,label,dated=true}:{item:Highlight;review?:Review;label?:string;dated?:boolean}) {
  const day=eventDay(item);
  const previous=Number(review?.versions[item.id]);
  const verb=stamp(item);
  return <>
    <div className={styles.source}>
      <a href={item.url} target="_blank" rel="noreferrer" {...openChanged(label,review)}>{item.publisher}<ArrowUpRight size={14} aria-hidden/></a>
      {!dated ? null : day ? <span>{(verb==="Published" ? "" : verb+" ")+date(day)}</span> : !item.reviewedOn && <span>First seen {date(item.firstSeen)}</span>}
      {item.reviewedOn && <span>Reviewed by addr {date(item.reviewedOn)}</span>}
    </div>
    {Number.isInteger(previous) && previous>0 && previous<(item.contentRevision??item.revision) && <Previous id={item.id} revision={previous}/>}
  </>;
}

function Notices({brief,labels,review}:Props) {
  const place=current(brief.location.trail);
  const news=brief.highlights!.news;
  const nearest=news[0]?.scopes[0];
  const wider=nearest?.level==="state";
  const street=brief.location.trail[3];
  return <section aria-label="Local notices" className={styles.notices}>
    <div className={styles.heading}>
      <h2>{wider ? "Wider updates" : "Local notices"}</h2>
      <Link href={updatesUrl(place.key)} prefetch={false}>All updates <ArrowRight size={16}/></Link>
    </div>
    {wider && <p className={styles.scope}>No recent local notices matched. These updates cover {nearest.label}.</p>}
    {street && !wider && nearest && nearest.level!=="property" && <p className={styles.scope}>
      {nearest.level==="street" ? "Street notices may cover only part of "+street.label+"." :
        "These notices cover the wider area. None are matched to "+street.label+"."}
    </p>}
    {!news.length && <p className={styles.empty}>No recent notices matched this area. All updates includes older records and wider news.</p>}
    {news.map(item=>{
      const scope=item.scopes[0];
      const label=scope.level==="council" ? scope.label+" council area" : scope.label;
      return <article key={item.id} data-level={scope.level}>
        <Timing item={item}/>
        <div>
        <div className={styles.meta}>
          <Badge label={labels[item.id]}/>
          <span><MapPin size={15} aria-hidden/>{label}</span>
          <span>{categories[item.category]}</span>
        </div>
        <h3><a href={item.url} target="_blank" rel="noreferrer" {...openChanged(labels[item.id],review)}>{item.title} <ArrowUpRight size={19} aria-label="Open original"/></a></h3>
        {item.summary && <p>{item.summary}</p>}
        {item.match==="permit" && <p>Check the permit reference{item.reference && " "+item.reference} for the site and issue date.</p>}
        {item.match==="headline" && <p>The headline mentions this suburb. Check the notice for the affected area.</p>}
        {item.match==="project" && <p>The council lists this project for {scope.label}. See the project page for the exact site.</p>}
        {!item.closesOn && item.stage && <span className={styles.stage}>{stages[item.stage]}</span>}
        <Source item={item} review={review} label={labels[item.id]} dated={!!item.closesOn}/>
        {brief.question?.source===item.id && <Question brief={brief}/>}
        </div>
      </article>;
    })}
  </section>;
}

function Series({item,label,review}:{item:Highlight;label?:string;review?:Review}) {
  const {measure,value,period,previous,preliminary}=item.observation!;
  const rent=measure==="weeklyRent";
  const format=rent ? money : (v:number)=>number(v);
  const max=Math.max(1,value,previous?.value??0);
  const rows=previous ? [{period,value},previous] : [{period,value}];
  const change=previous ? value-previous.value : 0;
  return <div className={styles.series}>
    <h4>{rent ? "Median weekly rent" : "Dwellings approved"} <Badge label={label}/></h4>
    {rows.map(row=><div className={styles.measure} key={row.period}>
      <span title={describe(measure,row.period)}>{describe(measure,row.period)
        .replace(/^([A-Za-z]{3})[a-z]+/,"$1").replace("quarter","qtr")}</span>
      <span aria-hidden><i style={{width:row.value/max*100+"%"}}/></span>
      <strong>{format(row.value)}</strong>
    </div>)}
    {previous && <p className={styles.difference}>{!change ? "No change between periods" :
      rent ? money(Math.abs(change))+(change>0?" more":" less")+" per week" :
        number(Math.abs(change))+(change>0?" more":" fewer")+(Math.abs(change)===1?" dwelling":" dwellings")+" approved"}</p>}
    {preliminary && <small>Preliminary figures</small>}
    <Source item={item} review={review} label={label}/>
  </div>;
}

function Housing({brief,labels,review}:Props) {
  const {councils,partial,location,facts}=brief;
  const suburb=location.trail[2];
  const housing=brief.highlights?.housing??[];
  const region=housing.find(item=>item.scopes[0].level==="state");
  const flats=(facts.apartments??0)>(facts.houses??0);
  const share=flats ? facts.apartments : facts.houses;
  return <section className={styles.housing} aria-label="Housing">
    <h2>Housing</h2>
    <div className={styles.suburb}>
      <h3>{suburb.label} <Badge label={labels.suburb}/></h3>
      {facts.median && <div><span>{facts.median.period} house median</span><strong>{money(facts.median.price)}</strong></div>}
      {facts.residents==null && facts.dwellings==null ? <p>No Census figures available for this suburb.</p> :
      <p>{facts.residents!=null && count(facts.residents,"resident")}
        {facts.dwellings!=null && (facts.residents!=null ? " and " : "")+count(facts.dwellings,"dwelling")} in the 2021 Census.
        {share!=null && share>0 && " "+number(share,1)+"% of dwellings were "+(flats?"flats or apartments.":"separate houses.")}</p>}
    </div>
    {partial && <p>{location.trail[2].label} overlaps {councils.map(c=>c.label).join(" and ")}. Each series covers its whole council area.</p>}
    {region && <div className={styles.council}>
      <h3>{region.scopes[0].label} · {["ACT","NT"].includes(region.scopes[0].key)?"Territory-wide":"Statewide"}</h3>
      <p>No recent council figures matched this suburb.</p>
      <Series item={region} label={labels[region.id]} review={review}/>
    </div>}
    {brief.highlights && !region && councils.map(c=>{
      const measures=housing.filter(h=>h.scopes[0].key===c.key);
      return <div key={c.key} className={styles.council}>
        <h3>{c.label} council area</h3>
        {measures.map(item=><Series key={item.id} item={item} label={labels[item.id]} review={review}/>)}
        {!measures.length && <p>No recent approvals or rent figures in the archive for this council.</p>}
      </div>;
    })}
    {housing.some(item=>item.observation?.measure==="approvals") && <p className={styles.note}>An approval doesn’t mean construction has started.</p>}
  </section>;
}

function Question({brief}:{brief:Brief}) {
  const {question}=brief;
  const suburb=brief.location.trail[2];
  if (!question) return null;
  return <div className={styles.question}>
    <span><MessageCircleQuestion size={17} aria-hidden/>{question.thread ? "Discussion in " : "Suggested question for "}
      <Link href={placeUrl(suburb.key)} prefetch={false}>{suburb.label}</Link>
    </span>
    <h3>{question.title}</h3>
    {question.author && <span><Avatar member={question.author} size={26}/><Handle member={question.author}/></span>}
    <Link className={styles.action} prefetch={false} href={questionUrl(question)} referrerPolicy="no-referrer">
      {question.thread ? "Join discussion" : "Review question and sources"} <ArrowRight size={16}/>
    </Link>
  </div>;
}

function Discussions({brief,labels,review}:Props) {
  const {question,conversations,location:{trail}}=brief;
  const suburb=trail[2];
  const separate=question && !brief.highlights?.news.some(n=>n.id===question.source);
  if (question && !conversations?.length) return separate ? <Question brief={brief}/> : null;
  return <section className={styles.discussion} aria-label="Community">
    <div className={styles.heading}><h2>Community</h2>
      <Link href={placeUrl(suburb.key)} prefetch={false}>{suburb.label}<ArrowRight size={16}/></Link>
    </div>
    {separate && <Question brief={brief}/>}
    {conversations?.length ? conversations.map(thread=>
      <Link key={thread.id} className={styles.thread} prefetch={false} href={threadUrl(thread.id)}
        {...openChanged(labels["thread-"+thread.id],review)}>
        <Avatar member={thread.author} size={37}/>
        <span><strong>{thread.title}</strong> <Badge label={labels["thread-"+thread.id]}/>
          <small><Handle member={thread.author}/> · {thread.place.label} · {count(thread.replies,"reply","replies")}
            {thread.respondents>0 ? " · "+count(thread.respondents,"other member") : thread.replies>0 ? " · Author only" : ""}</small>
        </span>
      </Link>) : <div className={styles.question}>
        <p>No public discussions here yet. Start with a question about the area.</p>
        <Link className={styles.action} prefetch={false} href={placeUrl(suburb.key)}>
          <MessagesSquare size={16}/>Visit the suburb forum
        </Link>
      </div>}
  </section>;
}

export function Highlights({brief,labels,review}:Props) {
  const sources=brief.highlights ? [...brief.highlights.news,...brief.highlights.housing] : [];
  const older=sources.some(s=>s.stale);
  return <>
    <div className={styles.columns}>
      <div>{brief.highlights && <Notices brief={brief} labels={labels} review={review}/>}
        {brief.conversations && !publicSite && <Discussions brief={brief} labels={labels} review={review}/>}
      </div>
      <Housing brief={brief} labels={labels} review={review}/>
    </div>
    <details id="brief-sources" className={styles.credits}>
      <summary>Sources and dates{older && " · Some sources need a refresh"}</summary>
      <p>These are selected records from the archive. Check the publisher for the latest dates, affected sites and formal feedback.</p>
      {brief.facts.sources.map(source=><div key={source.attribution}>
        <a href={source.url} target="_blank" rel="noreferrer" {...openChanged(labels.suburb,review)}>{source.attribution} <ArrowUpRight size={14}/></a>
        <p>{source.vintage} · {source.licence}</p>
      </div>)}
      {sources.map(item=><div key={item.id}>
        <a href={item.url} target="_blank" rel="noreferrer" {...openChanged(labels[item.id],review)}>{item.title} <ArrowUpRight size={14}/></a>
        <p>{item.publisher}{item.reviewedOn ? " · Reviewed by addr "+date(item.reviewedOn) :
          item.checked && " · Last import "+date(item.checked)}{item.reference && " · "+item.reference}</p>
        {item.credit && <p>{creditLine(item.credit,eventDay(item)?.slice(0,4),item.checked)}</p>}
      </div>)}
    </details>
  </>;
}
