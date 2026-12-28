"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import Link from "next/link";
import { ArrowUpRight, Eye, MessageCirclePlus, Paperclip, Sparkles, WandSparkles } from "lucide-react";
import { PickSource, SourceList } from "./Sources";
import { bodyLimit, current, takesHour, placeLabel, placeUrl, reasons, threadUrl, titleLimit, topics, voices,
  type Citation, type Message, type Thread, type Topic, type Turn, type Voice } from "@/lib/community/model";
import { specialist, suggestTurn } from "@/lib/community/dialogue";
import { count } from "@/lib/suburbs/format";
import { clock } from "@/lib/sun";
import { keepPost, unfinishedPost } from "@/lib/community/unfinished";
import { ErrorLine, Modal, nonce, PostingGuide, useAction, useSession, useWriter } from "./client";
import Avatar, { Handle } from "./Avatar";
import { Content, DraftAnswers } from "./Transcript";
import { TurnEditor, VoiceSelect } from "./Voices";

export type PostDraft=Pick<Thread,"title"|"topic"|"body"|"sources"|"hour"> & {persona?:Voice;replies?:Turn[]};
export function Compose({close,original,initial:suggested,restart}:{close:()=>void;original?:Message|Thread;initial?:PostDraft;restart?:()=>void}) {
  const {page:{location:{trail},me},announce}=useSession();
  const router=useRouter();
  const root=original && "title" in original ? original : undefined;
  const post=!original || !!root;
  const slot=suggested?.title??"";
  const [kept]=useState(()=>original || !me ? undefined : unfinishedPost(me.name,slot));
  const initial=kept??suggested;
  const [place,choose]=useState(()=>trail.find(p=>p.key===kept?.place)?.key??current(trail).key);
  const [sources,attach]=useState<Citation[]>(initial?.sources??[]);
  const [picker,pickSource]=useState(false);
  const [title,setTitle]=useState(root?.title??initial?.title??"");
  const [topic,pick]=useState<Topic>(root?.topic??initial?.topic??"Discussion");
  const [body,setBody]=useState(original?.body??initial?.body??"");
  const [persona,as]=useState<Voice|undefined>(initial?.persona);
  const [hour,about]=useState<number|undefined>(initial?.hour);
  const timed=takesHour(trail.find(p=>p.key===place)!.level);
  const [turns,setTurns]=useState<Turn[]>(initial?.replies??[]);
  const qa=turns.length>0;
  const [preview,showPreview]=useState(false);
  const editorScroll=useRef<number|undefined>(undefined);
  const writer=useWriter();
  const [draft]=useState(()=>kept?.nonce??nonce());
  const [editing]=useState(original && {id:original.id,revision:original.edited??original.created});
  const {run,pending,error,thread}=useAction();
  const join=useRef<HTMLAnchorElement>(null);
  const form=useRef<HTMLFormElement>(null);
  const priorCount=useRef(turns.length);
  useEffect(()=>{
    const dialog=form.current?.closest("dialog");
    if (!dialog || editorScroll.current===undefined) return;
    dialog.scrollTop=preview ? 0 : editorScroll.current;
    dialog.querySelector<HTMLElement>(preview ? ".co-proof" : ".co-preview-button")?.focus({preventScroll:true});
    if (!preview) editorScroll.current=undefined;
  },[preview]);
  useEffect(()=>{if (thread) join.current?.focus();},[thread]);
  // Kept as it's typed, so Escape, a reload or signing in again never costs someone their words.
  const by=original ? undefined : me?.name;
  const written=!!(title.trim() || body.trim() || turns.some(t=>t.body.trim())) && (!suggested || !!kept || title!==suggested.title || body!==suggested.body ||
    JSON.stringify(turns)!==JSON.stringify(suggested.replies??[]));
  const keep=useCallback(()=>!!by && keepPost(by,slot,written ? {place,title,topic,body,sources,persona,hour,replies:turns,nonce:draft} : undefined) && written,
    [by,slot,written,place,title,topic,body,sources,persona,hour,turns,draft]);
  useEffect(()=>{keep();},[keep]);
  const leave=()=>{
    const stays=keep();
    close();
    if (stays) announce("Your unfinished post is kept in this tab");
  };
  useEffect(()=>{
    if (turns.length>priorCount.current) {
      const first=form.current?.querySelectorAll<HTMLTextAreaElement>(".co-draft-turn textarea")[priorCount.current];
      first?.scrollIntoView({block:"center"});
      first?.focus({preventScroll:true});
    }
    priorCount.current=turns.length;
  },[turns.length]);
  if (!me) return null;
  const subject={title,body,topic,sources};
  const places=trail.map((p,i)=>({key:p.key,label:placeLabel(trail.slice(0,i+1))})).reverse();
  const refs=sources.length ? sources.map(({id,revision,scopes})=>({
    id,revision,target:scopes.length>1 ? scopes[0].key : undefined,
  })) : undefined;
  const busy=pending || writer.pending;
  const ready=!busy && !!(post ? title.trim() : body.trim()) && turns.every(t=>t.body.trim());
  function addTurn() {
    const preferred=specialist(subject);
    const reply=preferred!==persona ? preferred : persona==="maya" ? "theo" : "maya";
    setTurns([{persona:reply,parent:0,body:""}]);
  }
  function draftTurn(index:number) {
    const {persona,parent}=turns[index];
    const branch:string[]=[];
    for (let at=parent;at && branch.length<3;at=turns[at-1].parent) {
      const previous=turns[at-1].body.trim();
      if (!previous) break;
      branch.unshift(previous);
    }
    writer.generate({action:"draft",mode:"turn",place,topic,title,body,persona,sources:refs,branch},
      rows=>setTurns(turns.map((turn,i)=>i===index ? {...turn,body:rows[0].body} : turn)));
  }
  return <><Modal title={original ? (post ? "Edit post" : "Edit reply") : preview ? "Q&A preview" : qa ? "Review Q&A" : "New post"}
    close={preview ? ()=>showPreview(false) : leave} busy={pending} wide={qa}>
    <form ref={form} className="co-form" onSubmit={e=>{
      e.preventDefault();
      if (!ready) return;
      if (editing) {
        run({action:"edit",...editing,body,title:post?title:undefined},
          ()=>{close();announce("Changes saved");});
      } else {
        run({action:"post",place,title,topic,body,nonce:draft,sources:refs,persona,replies:qa ? turns : undefined,hour:timed ? hour : undefined},id=>{
          keepPost(me.name,slot);
          close();
          if (id) router.push(threadUrl(id));
        });
      }
    }}>
      {preview ? <article className="co-proof" tabIndex={-1} aria-label="Unpublished discussion">
        <div className="co-byline">
          <Avatar member={{...me,persona}} size={42}/><Handle member={{...me,persona}}/>
          <span className="co-post-place">
            {places.find(p=>p.key===place)?.label}
            <span className="co-category" data-topic={topic}>{topic}</span>
          </span>
        </div>
        <h3>{title.trim()}</h3>
        {body.trim() && <Content text={body.trim()}/>}
        <SourceList sources={sources} mode="preview"/>
        <DraftAnswers replies={turns} owner={me}/>
      </article> : <>
        {kept && restart && <p className="co-fine" role="status">This is the post you left unfinished. <button type="button" className="su-text" disabled={busy} onClick={()=>{keepPost(me.name,slot);restart();}}>Start again</button></p>}
        {original ? <div className="co-identity">
          <Avatar member={original.author??me} size={34}/><Handle member={original.author??me}/>
        </div> : <>
          <VoiceSelect value={persona} choose={as} disabled={busy}/>
          {persona && <p className="co-fine">Shown as {voices[persona].name}, a persona by @{me.name}.</p>}
        </>}
        {!original && <div className="co-post-context">
          <label>Post in<select value={place} disabled={busy} onChange={e=>choose(e.target.value)}>
            {places.map(p=><option key={p.key} value={p.key}>{p.label}</option>)}
          </select></label>
          <label>Topic<select value={topic} disabled={busy} onChange={e=>pick(e.target.value as Topic)}>
            {topics.map(name=><option key={name}>{name}</option>)}
          </select></label>
          {timed && <label>About an hour of the day<select value={hour??""} disabled={busy} onChange={e=>about(e.target.value==="" ? undefined : Number(e.target.value))}>
            <option value="">No particular hour</option>
            {Array.from({length:24},(_,h)=><option key={h} value={h}>{clock(h)}</option>)}
          </select></label>}
        </div>}
        {post && <label>Title<textarea name="title" data-first required rows={initial?.title?2:1} value={title} disabled={busy}
          onKeyDown={e=>{if (e.key==="Enter" && !e.nativeEvent.isComposing) e.preventDefault();}}
          onChange={e=>setTitle(e.target.value.replace(/[\r\n]+/g," "))}
          maxLength={titleLimit} placeholder="What would you like to discuss?"/></label>}
        <label>{post ? "Details (optional)" : "Your reply"}<textarea name="body" data-first required={!post} disabled={busy}
          rows={qa ? 2 : sources.length?3:5} maxLength={bodyLimit} value={body} onChange={e=>setBody(e.target.value)} placeholder="Add local context or a question…"/></label>
        {!original && <>
          <SourceList sources={sources} remove={busy?undefined:i=>attach(sources.filter((_,j)=>j!==i))}/>
          {sources.length<3 && <button className="co-attach co-action" type="button" disabled={busy} onClick={()=>pickSource(true)}>
            <Paperclip size={15}/>{sources.length?"Add another source":"Attach an update"}</button>}
          {sources.length>1 && <span className="co-fine">The first source links this discussion to the update in this place.</span>}
          {qa && initial?.sources?.some(ref=>!sources.some(s=>s.id===ref.id && s.revision===ref.revision)) &&
            <span className="co-fine up-alert" role="status">You removed a source. Check the question and replies for figures or dates that need a reference.</span>}
          {sources.some(s=>s.category==="consultation") &&
            <span className="co-fine">This starts a public thread. Submit formal feedback through the consultation link.</span>}
          {qa ? <TurnEditor subject={subject} turns={turns} author={persona} setTurns={setTurns} disabled={busy}
            draft={writer.available ? draftTurn : undefined}/> :
            <div className="co-draft-buttons">
              <button type="button" className="su-text" disabled={busy} onClick={addTurn}><MessageCirclePlus size={16}/>Add a persona reply</button>
              {writer.available && <button type="button" className="su-text" disabled={busy || !title.trim()} onClick={()=>
                writer.generate({action:"draft",mode:"conversation",place,topic,title,body,persona,sources:refs},setTurns)}>
                <Sparkles size={16}/>{writer.pending?"Drafting…":"Draft replies with local AI"}</button>}
            </div>}
          {writer.pending && <button type="button" className="su-text" onClick={writer.cancel}>Stop drafting</button>}
          <ErrorLine text={writer.error}/>
        </>}
      </>}
      {preview ? <p className="co-guide">This preview is private. Publishing shares the question and all replies under @{me.name}.</p> : <PostingGuide/>}
      <ErrorLine text={error}/>
      {thread && <Link ref={join} className="su-text" href={threadUrl(thread)}>Join the existing discussion</Link>}
      <div className="co-form-end" data-compose={qa && !preview}><small>{qa ? "1 post + "+count(turns.length,"reply","replies") :
        body.length.toLocaleString("en-AU")+" / 4,000"}</small>
        <button type="button" className="su-text" disabled={pending} onClick={preview ? ()=>showPreview(false) : leave}>
          {preview ? "Back to edit" : "Cancel"}</button>
        {qa && !preview && <button type="button" className="su-text co-preview-button" disabled={!ready}
          aria-label="Preview Q&A" onClick={()=>{
            editorScroll.current=form.current?.closest("dialog")?.scrollTop??0;
            showPreview(true);
          }}><Eye size={16}/>Preview</button>}
        <button className="su-button su-primary" disabled={!ready}>
          {pending ? "Saving…" : original ? "Save changes" : qa ? "Publish Q&A" : "Publish post"}</button>
      </div>
    </form>
  </Modal>
    {picker && <PickSource place={place} sources={sources} close={()=>pickSource(false)}
      select={source=>{attach([...sources,source]);pickSource(false);}}/>}
  </>;
}

export type ReplyDraft={body:string;nonce:string;persona?:Voice};
export function Reply({thread,target,closed,close,posted,initial,save}:{
  thread:number;target:Message;closed:boolean;close:()=>void;posted:(id:number)=>void;
  initial?:ReplyDraft;save:(draft:ReplyDraft)=>void;
}) {
  const {page}=useSession();
  const {me}=page;
  const [body,setBody]=useState(initial?.body??"");
  const [persona,as]=useState(initial?.persona);
  const [draft]=useState(()=>initial?.nonce??nonce());
  const {run,error,pending}=useAction();
  const writer=useWriter();
  const field=useRef<HTMLTextAreaElement>(null);
  useEffect(()=>{field.current?.focus();},[]);
  if (!me || page.mode!=="thread") return null;
  const {post}=page;
  const suggestion=persona && suggestTurn(post,persona,target.id===post.id?post.title+" "+post.body:target.body,
    page.comments.map(m=>m.body));
  const busy=pending || writer.pending;
  return <form className="co-form co-reply-form" onBlur={()=>save({body,nonce:draft,persona})} onSubmit={e=>{
    e.preventDefault();
    if (busy || closed) return;
    run({action:"reply",thread,parent:target.id,body,nonce:draft,persona},id=>{
      close();
      if (id) posted(id);
    });
  }}>
    <div className="co-identity">
      {post.own ? <VoiceSelect label="Reply as" value={persona} choose={as} disabled={busy}/> :
        <><Avatar member={me} size={30}/><Handle member={me}/></>}
      {target.parent!=null && target.author && <span>replying to {target.author.persona ? voices[target.author.persona].name : "@"+target.author.name}</span>}
    </div>
    {persona && <p className="co-fine">Shown as {voices[persona].name}, a persona by @{me.name}.</p>}
    <label><span className="sr-only">Your reply</span>
      <textarea ref={field} rows={3} maxLength={bodyLimit} required disabled={busy}
        value={body} onChange={e=>setBody(e.target.value)} placeholder="Write a reply…"/></label>
    {persona && !body && <div className="co-draft-buttons">
      {suggestion && <button type="button" className="su-text" disabled={busy} onClick={()=>setBody(suggestion)}>
        <WandSparkles size={15}/>Suggest a reply</button>}
      {writer.available && <button type="button" className="su-text" disabled={busy} onClick={()=>
        writer.generate({action:"draft",mode:"reply",thread,parent:target.id,persona},rows=>setBody(rows[0].body))}>
        <Sparkles size={15}/>{writer.pending?"Drafting…":"Draft with local AI"}</button>}
      {writer.pending && <button type="button" className="su-text" onClick={writer.cancel}>Stop drafting</button>}
    </div>}
    <ErrorLine text={writer.error}/>
    <PostingGuide/>
    <ErrorLine text={closed ? "The message you’re answering has been removed, so this reply can’t be posted here. Copy your words if you want to keep them." : error}/>
    <div className="co-form-end"><small>{body.length.toLocaleString("en-AU")} / 4,000</small>
      <button type="button" className="su-text" onClick={close} disabled={pending}>{closed ? "Discard" : "Cancel"}</button>
      <button className="su-button su-primary" disabled={busy || closed || !body.trim()}>{pending ? "Posting…" : "Post reply"}<ArrowUpRight size={15}/></button>
    </div>
  </form>;
}

export function Confirm({message,close}:{message:Message;close:()=>void}) {
  const {page,announce}=useSession();
  const router=useRouter();
  const {run,pending,error}=useAction();
  const [reason,setReason]=useState("");
  const root=message.parent==null;
  const action=message.own ? "Delete" : "Report";
  const title=action+(root?" post":" reply");
  return <Modal title={title} close={close} busy={pending}>
    <form className="co-form" onSubmit={e=>{
      e.preventDefault();
      if (message.own) run({action:"remove",id:message.id,revision:message.edited??message.created},()=>{
        close();
        announce(root ? "Post deleted" : "Reply deleted");
        if (root && page.mode==="thread") router.replace(placeUrl(current(page.location.trail).key));
      });
      else run({action:"report",id:message.id,reason},()=>{close();announce("Reported for review");});
    }}>
      {message.own ? <p>This permanently removes your text. Replies to it will stay in the thread.</p> : <>
        <p>Only the moderation team can see the reason for your report.</p>
        <label>Reason<select required value={reason} onChange={e=>setReason(e.target.value)}>
          <option value="">Choose a reason</option>{reasons.map(r=><option key={r}>{r}</option>)}</select></label>
      </>}
      <ErrorLine text={error}/>
      <div className="co-form-end"><button type="button" className="su-text" onClick={close} disabled={pending}>Cancel</button>
        <button className={"su-button su-primary"+(message.own?" co-danger":"")} disabled={pending}>{title}</button></div>
    </form>
  </Modal>;
}
