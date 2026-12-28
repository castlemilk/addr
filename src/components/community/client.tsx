"use client";

import { createContext, useCallback, useContext, useEffect, useRef, useState, type ReactNode } from "react";
import { X } from "lucide-react";
import type { Command, CommunityPage, DraftCommand, Turn } from "@/lib/community/model";
import type { PostDraft } from "./Compose";

class ReadError extends Error {
  constructor(readonly status:number, message:string,readonly thread?:number) {super(message);}
}

export async function request<T>(url:string, options:RequestInit={}) {
  const response=await fetch(url,{...options,cache:"no-store"});
  const data=await response.json().catch(()=>null);
  if (!response.ok || !data) throw new ReadError(response.status,data?.message || "Community is unavailable. Try again.",data?.thread);
  return data as T;
}

function errorText(e:unknown) {
  return e instanceof Error && !(e instanceof TypeError) ? e.message : "Check your connection and try again.";
}

// Keep the current page mounted during votes and edits. A response from a
// previous location or member must never replace the new selection.
export function useRead<T>(url:string,retain=false) {
  const [revision,setRevision]=useState(0);
  const [result,setResult]=useState<{url:string; revision:number; data?:T; error?:string; status?:number}>();
  const reload=useCallback(()=>setRevision(n=>n+1),[]);
  useEffect(()=>{
    if (!url) return;
    const controller=new AbortController();
    request<T>(url,{signal:controller.signal}).then(data=>{
      if (!controller.signal.aborted) setResult({url,revision,data});
    }).catch(e=>{
      if (controller.signal.aborted) return;
      const status=e instanceof ReadError ? e.status : undefined;
      // A lost connection says nothing about the page on screen. Keep it, with whatever is half written on it.
      const kept=retain && (status===undefined || status>=500);
      setResult(last=>({url,revision,error:errorText(e),status,data:kept && last?.url===url ? last.data : undefined}));
    });
    return ()=>controller.abort();
  },[url,revision,retain]);
  const found=result?.url===url ? result : null;
  const pending=!!url && found?.revision!==revision;
  return {data:found?.data ?? (retain && pending ? result?.data : undefined),status:found?.status,error:pending ? undefined : found?.error,pending,reload,revision};
}

export const Session=createContext<{
  page:CommunityPage;
  reload:()=>void;
  account:(mode:"join"|"login"|"edit",next?:(name:string)=>void)=>void;
  compose:()=>void;
  startPost:(draft:PostDraft)=>void;
  announce:(status:string)=>void;
} | null>(null);

export function useSession() {
  const session=useContext(Session);
  if (!session) throw new Error("Missing community context");
  return session;
}

export function useAction() {
  const {page,reload,account,announce}=useSession();
  const [pending,setPending]=useState(false);
  const [error,setError]=useState("");
  const [thread,setThread]=useState<number>();
  const lock=useRef(false);
  async function run(cmd:Command,success?:(id?:number,name?:string)=>void,actingAs=page.me?.name) {
    if (lock.current) return;
    const authenticate=cmd.action==="join" || cmd.action==="login";
    if (!actingAs && !authenticate) {
      // A guest's vote or follow is a complete intent. Resume it once, with
      // the canonical handle returned by sign-in, even before the next read.
      account("join",name=>{
        if (cmd.action==="vote" || cmd.action==="follow") void run(cmd,success,name);
      });
      return;
    }
    lock.current=true;
    setError("");
    setThread(undefined);
    setPending(true);
    try {
      const result=await request<{id?:number;name?:string}>("/api/community",{
        method:"POST",headers:{"Content-Type":"application/json","X-Community-Member":actingAs??""},
        body:JSON.stringify(cmd),
      });
      reload();
      success?.(result.id,result.name);
      if (cmd.action==="logout") announce("Signed out");
    } catch (e) { setError(errorText(e));if (e instanceof ReadError) setThread(e.thread); }
    finally { lock.current=false;setPending(false); }
  }
  return {run,pending,error,thread,clear:()=>setError("")};
}

export function useWriter() {
  const {page}=useSession();
  const [error,setError]=useState("");
  const [pending,wait]=useState(false);
  const writer=useRef<AbortController|null>(null);
  useEffect(()=>()=>writer.current?.abort(),[]);
  async function generate(cmd:DraftCommand,done:(replies:Turn[])=>void) {
    if (writer.current || !page.me || !page.localWriter) return;
    const controller=new AbortController();
    writer.current=controller;
    setError("");
    wait(true);
    try {
      const result=await request<{replies:Turn[]}>("/api/community",{
        method:"POST",headers:{"Content-Type":"application/json","X-Community-Member":page.me.name},
        signal:controller.signal,body:JSON.stringify(cmd),
      });
      if (!controller.signal.aborted) done(result.replies);
    } catch (e) { if (!controller.signal.aborted) setError(errorText(e)); }
    finally {writer.current=null;wait(false);}
  }
  return {available:!!page.localWriter,generate,error,pending,cancel:()=>writer.current?.abort()};
}

export function Modal({title,close,children,busy=false,wide=false}:{title:string;close:()=>void;children:ReactNode;busy?:boolean;wide?:boolean}) {
  const ref=useRef<HTMLDialogElement>(null);
  useEffect(()=>{
    const dialog=ref.current!;
    dialog.showModal();
    dialog.querySelector<HTMLElement>("[data-first],input[type=search]")?.focus({preventScroll:true});
    return ()=>dialog.close();
  },[]);
  return <dialog ref={ref} className={wide?"co-modal co-wide":"co-modal"} aria-label={title}
    onCancel={event=>{event.preventDefault();if (!busy) close();}}>
    <div className="co-modal-title"><h2>{title}</h2>
      <button className="su-icon" type="button" aria-label="Close dialog" disabled={busy} onClick={close}><X size={19}/></button>
    </div>
    {children}
  </dialog>;
}

export function ErrorLine({text}:{text?:string}) {
  return text ? <p className="co-error" role="alert">{text}</p> : null;
}

export function PostingGuide() {
  return <p className="co-guide">Anyone can read this. Discuss the place and leave out residents’ names, contact details, routines and access codes.</p>;
}

export function nonce() {
  return Array.from(crypto.getRandomValues(new Uint8Array(16)),n=>n.toString(16).padStart(2,"0")).join("");
}
