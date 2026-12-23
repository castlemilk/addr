"use client";

import { useState } from "react";
import { ChevronDown, MessageCirclePlus, Plus, Sparkles, Trash2, UsersRound, WandSparkles } from "lucide-react";
import { maxTurns, turnLimit, voiceIds, voices, type Prompt, type Turn, type Voice } from "@/lib/community/model";
import { buildDialogue, specialist, suggestTurn, withoutTurn, type Subject } from "@/lib/community/dialogue";
import Avatar, { Portrait } from "./Avatar";
import { useSession } from "./client";

export function DraftButton({prompt}:{prompt:Prompt}) {
  const {startPost,page}=useSession();
  const dialogue=buildDialogue(prompt,page.location.trail);
  return <button type="button" className="co-action co-plan" onClick={()=>startPost(dialogue)}>
    <span className="co-stack" aria-hidden><Portrait persona={dialogue.persona} size={26}/>
      <Portrait persona={dialogue.replies[0].persona} size={26}/></span>Draft Q&amp;A</button>;
}

export function VoiceGuide() {
  const {startPost,page}=useSession();
  const [active,pick]=useState<Voice>();
  const published=page.mode==="thread";
  return <section className="co-voices">
    <h2><UsersRound size={19}/>Q&amp;A voices</h2>
    <div className="co-roster" role="group" aria-label="Explore writing personas">
      {voiceIds.map(persona=><button type="button" key={persona} aria-pressed={active===persona}
        onClick={()=>pick(persona===active?undefined:persona)}>
        <Portrait persona={persona} size={44}/><span>{voices[persona].name}<small>{voices[persona].interest}</small></span>
      </button>)}
    </div>
    {active ? <div className="co-bio" aria-live="polite">
      <strong>{voices[active].name} on {voices[active].interest.toLowerCase()}</strong>
      <p>{voices[active].bio}</p>
      {!published && <button type="button" className="su-text" onClick={()=>startPost({title:"",body:"",topic:"Question",persona:active})}>
        <MessageCirclePlus size={15}/>Write as {voices[active].name}</button>}
    </div> : <p>{published ? "A persona is a writing voice. The username beside each one shows who published it." :
      "These are fictional personas. You can write both sides of a Q&A from your profile. Previews are unpublished."}</p>}
  </section>;
}

export function VoiceSelect({value,choose,label="Post as",required=false,disabled=false}:{
  value?:Voice;choose:(v:Voice|undefined)=>void;label?:string;required?:boolean;disabled?:boolean;
}) {
  const {page:{me}}=useSession();
  if (!me) return null;
  return <div className="co-select-voice">
    <Avatar member={{...me,persona:value}} size={34}/>
    <div>
      <select aria-label={label} disabled={disabled} value={value??""} onChange={e=>choose(e.target.value as Voice||undefined)}>
        {!required && <option value="">@{me.name}</option>}
        {voiceIds.map(v=><option key={v} value={v}>{voices[v].name}</option>)}
      </select>
      <ChevronDown size={14} aria-hidden/>
    </div>
    <span>{value ? voices[value].interest : "Your profile"}</span>
  </div>;
}

export function TurnEditor({subject,turns,setTurns,author,disabled,draft}:{
  subject:Subject;turns:Turn[];setTurns:(v:Turn[])=>void;author?:Voice;disabled:boolean;
  draft?:(index:number)=>void;
}) {
  const {page:{me}}=useSession();
  function amend(i:number,patch:Partial<Turn>) {
    setTurns(turns.map((r,j)=>i===j?{...r,...patch}:r));
  }
  function add() {
    const last=turns.at(-1);
    const parent=last && last.body.includes("?") ? turns.length : 0;
    const target=parent && last ? last.body : subject.title+" "+subject.body;
    const lead=parent && last ? last.persona : author;
    const expert=specialist(parent ? {...subject,title:target,body:""} : subject);
    const persona=expert===lead ? (lead==="maya"?"nia":"maya") : expert;
    setTurns([...turns,{parent,persona,body:""}]);
  }
  const name=author ? voices[author].name : "@"+me?.name;
  return <section className="co-draft-tree" aria-label="Draft replies">
    <h3>Replies to {name}</h3>
    <p className="co-fine">Each reply will say “Persona by @{me?.name}”. Check figures, dates and local details before sharing.</p>
    {turns.map(({body,persona,parent},i)=>{
      const target=parent?turns[parent-1].body:subject.title+" "+subject.body;
      const suggestion=suggestTurn(subject,persona,target,turns.map(t=>t.body));
      return <div key={i} className="co-draft-turn" data-child={parent!==0}>
        <div className="co-turn-head">
          <VoiceSelect label={"Voice for reply "+(i+1)} value={persona} required disabled={disabled}
            choose={v=>v && amend(i,{persona:v})}/>
          <button type="button" className="su-icon" aria-label={"Remove reply "+(i+1)} disabled={disabled}
            onClick={()=>setTurns(withoutTurn(turns,i))}><Trash2 size={16}/></button>
        </div>
        <div className="co-target">
          <span>Reply {i+1} to</span>
          {i===0 ? <strong>the question</strong> : <select aria-label={"Parent of reply "+(i+1)} value={parent}
            onChange={e=>amend(i,{parent:Number(e.target.value)})} disabled={disabled}>
            <option value={0}>The question</option>
            {turns.slice(0,i).map((line,index)=><option key={index} value={index+1}>
              {voices[line.persona].name} (reply {index+1})
            </option>)}
          </select>}
        </div>
        <textarea aria-label={"Reply "+(i+1)} rows={2} maxLength={turnLimit} value={body} placeholder="Write a reply…"
          required disabled={disabled} onChange={e=>amend(i,{body:e.target.value})}/>
        {!body && <div className="co-turn-options">
          {suggestion && <button type="button" className="su-text" disabled={disabled} onClick={()=>amend(i,{body:suggestion})}>
            <WandSparkles size={14}/>Suggest a reply</button>}
          {draft && <button type="button" className="su-text" disabled={disabled || !subject.title.trim() || !target.trim()}
            onClick={()=>draft(i)}><Sparkles size={14}/>Draft with local AI</button>}
        </div>}
      </div>;
    })}
    {turns.length<maxTurns && <button className="su-text" type="button" disabled={disabled} onClick={add}>
      <Plus size={15}/>Add a reply</button>}
  </section>;
}
