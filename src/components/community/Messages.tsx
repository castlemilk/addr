"use client";

import { useEffect, useRef, useState, type ReactNode } from "react";
import Link from "next/link";
import { ArrowBigDown, ArrowBigUp, Copy, Ellipsis, Flag, MessageCircle, Paperclip, Pencil, Trash2 } from "lucide-react";
import { clock } from "@/lib/sun";
import { count } from "@/lib/suburbs/format";
import { current, placeLabel, placeUrl, threadUrl, type Member, type Message, type Thread } from "@/lib/community/model";
import { ErrorLine, Modal, useAction, useSession } from "./client";
import { Compose, Confirm } from "./Compose";
import Avatar, { Handle } from "./Avatar";
import { LocationIcon } from "./PlaceThumbnail";

// Never cut an emoji in half.
const excerpt=(body:string)=>body.slice(0,360).replace(/[\ud800-\udbff]$/,"");

function ago(time:number) {
  const seconds=Math.floor((Date.now()-time)/1000);
  if (seconds<60) return "Just now";
  if (seconds<3600) return Math.floor(seconds/60)+" min ago";
  if (seconds<86400) return Math.floor(seconds/3600)+" hr ago";
  if (seconds<604800) return count(Math.floor(seconds/86400),"day")+" ago";
  return new Date(time).toLocaleDateString("en-AU",{day:"numeric",month:"short",year:"numeric"});
}

export function Byline({message,owner,children}:{message:Message;owner?:Member|null;children?:ReactNode}) {
  if (!message.author) return <p className="co-removed">{message.removed}</p>;
  const {author,created,edited}=message;
  return <div className="co-byline">
    <Avatar member={author} size={message.parent ? 38 : 44}/>
    <Handle member={author}/>
    {owner?.name===author.name && owner.persona===author.persona && <span className="co-op">Author</span>}
    <time dateTime={new Date(created).toISOString()} title={new Date(created).toLocaleString("en-AU")}>{ago(created)}</time>
    {edited && <span title={new Date(edited).toLocaleString("en-AU")}>Edited</span>}
    {children}
  </div>;
}

function Vote({message:m}:{message:Message}) {
  const {run,pending,error}=useAction();
  if (m.own && m.author?.persona) return <span className="co-score"><ArrowBigUp size={18}/>{m.score}</span>;
  return <>
    <div role="group" className="co-vote" aria-label="Vote">
      {[1,-1].map(v=>{
        const Icon=v===1 ? ArrowBigUp : ArrowBigDown;
        return <button type="button" key={v} aria-label={v===1?"Upvote":"Downvote"} aria-pressed={m.vote===v}
          disabled={pending} onClick={()=>run({action:"vote",id:m.id,value:m.vote===v ? 0 : v})}>
          <Icon size={20} fill={m.vote===v?"currentColor":"none"}/></button>;
      })}
      <span aria-label="Score">{m.score}</span>
    </div>
    <ErrorLine text={error}/>
  </>;
}

function More({message}:{message:Message|Thread}) {
  const {page:{me},account,announce}=useSession();
  const menu=useRef<HTMLDivElement>(null);
  const [expanded,expand]=useState(false);
  useEffect(()=>{
    if (!expanded) return;
    const dismiss=(e:PointerEvent)=>{ if (!menu.current?.contains(e.target as Node)) expand(false); };
    document.addEventListener("pointerdown",dismiss);
    return ()=>document.removeEventListener("pointerdown",dismiss);
  },[expanded]);
  const [dialog,show]=useState<"edit"|"confirm"|null>(null);
  const open=(name:"edit"|"confirm")=>{
    expand(false);
    if (me) show(name);
    else account("join",handle=>{
      if (handle===message.author?.name) announce("You can edit or delete your own message.");
      else show(name);
    });
  };
  return <>
    <div className="co-more" ref={menu} onBlur={e=>{if (e.relatedTarget && !e.currentTarget.contains(e.relatedTarget)) expand(false);}}
      onKeyDown={e=>{if (e.key==="Escape") { expand(false);e.currentTarget.querySelector("button")?.focus(); }}}>
      <button aria-label="Message options" className="su-icon" aria-expanded={expanded}
        onClick={()=>expand(!expanded)}><Ellipsis size={20}/></button>
      {expanded && <div>
        {message.own ? <>
          <button onClick={()=>open("edit")}><Pencil size={15}/>Edit</button>
          <button onClick={()=>open("confirm")}><Trash2 size={15}/>Delete</button>
        </> : <button disabled={message.reported} onClick={()=>open("confirm")}><Flag size={15}/>{message.reported?"Reported":"Report"}</button>}
      </div>}
    </div>
    {dialog==="edit" && <Compose original={message} close={()=>show(null)}/>}
    {dialog==="confirm" && <Confirm message={message} close={()=>show(null)}/>}
  </>;
}

export function Actions({message,thread,children}:{message:Message|Thread;thread:number;children?:ReactNode}) {
  const {announce}=useSession();
  const [manual,show]=useState("");
  if (message.removed) return null;
  const copy=async()=>{
    const url=new URL(threadUrl(thread,message.parent ? message.id : undefined),window.location.origin).href;
    try { await navigator.clipboard.writeText(url); announce("Link copied"); }
    catch { show(url); }
  };
  return <div className="co-actions">
    <Vote message={message}/>
    {children}
    <button className="co-action" aria-label="Copy link" onClick={copy}><Copy size={15}/><span>Copy link</span></button>
    <More message={message}/>
    {manual && <Modal title="Copy link" close={()=>show("")}>
      <label className="co-form">Link<input data-first readOnly value={manual} onFocus={e=>e.target.select()}/></label>
    </Modal>}
  </div>;
}

export function ThreadPlace({post}:{post:Thread}) {
  const {trail}=post;
  const place=current(trail);
  return <div className="co-post-place">
    <Link prefetch={false} href={placeUrl(place.key)}><LocationIcon level={place.level} size={15}/>{placeLabel(trail)}</Link>
    <span className="co-category" data-topic={post.topic}>{post.topic}</span>
    {post.hour!=null && <span className="co-hour">Around {clock(post.hour)}</span>}
  </div>;
}

// A discussion opened from a wider area, a search or the inbox should go
// back there. Keep those details in this tab, outside the shared permalink.
export function ThreadLink({url,children,className}:{url:string;children:ReactNode;className?:string}) {
  return <Link prefetch={false} className={className} href={url} onNavigate={event=>{
    event.preventDefault();
    window.history.replaceState({communityScroll:window.scrollY},"",window.location.href);
    window.history.pushState({communityFeed:window.location.search},"",url);
    window.scrollTo({top:0,behavior:"instant"});
  }}>{children}</Link>;
}

export function Summary({post}:{post:Thread}) {
  const response=post.response;
  const url=threadUrl(post.id,response?.id);
  const message=response??post;
  return <article className="co-summary">
    <Byline message={message}>{response && <span>replied to you</span>}<ThreadPlace post={post}/></Byline>
    <h2 dir="auto"><ThreadLink url={url}>{post.title}</ThreadLink></h2>
    {message.body && <p className="co-excerpt">{excerpt(message.body)}</p>}
    {!response && post.answer?.author && <div className="co-answer">
      <Avatar member={post.answer.author} size={36}/>
      <div><Handle member={post.answer.author}/>
        <ThreadLink url={threadUrl(post.id,post.answer.id)} className="co-answer-link">{excerpt(post.answer.body)}</ThreadLink>
      </div>
    </div>}
    <Actions message={message} thread={post.id}>
      <ThreadLink className="co-action" url={url}><MessageCircle size={16}/>
        {response ? "View reply" : count(post.replies,"reply","replies")}</ThreadLink>
      {!response && !!post.sourceCount && <ThreadLink className="co-action" url={url}><Paperclip size={15}/>
        {count(post.sourceCount,"source")}</ThreadLink>}
      {!response && post.active>post.created && <span className="co-last">Last reply {ago(post.active).toLowerCase()}</span>}
    </Actions>
  </article>;
}
