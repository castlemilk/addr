"use client";

import { createContext, useContext, useEffect, useRef, useState } from "react";
import { ArrowRight, Check, Copy, Users, X } from "lucide-react";
import { api, apiError, selectTeam, type TeamList, type TeamMember, type TeamRole, type WorkspaceReceipt } from "../../lib/annotations/api";
import "./teams.css";

export type Account={uid:string;workspace:WorkspaceReceipt;data:TeamList};
export const AccountContext=createContext<(Account & {refreshMembers:()=>Promise<void>})|undefined>(undefined);
export function permissions(role?:TeamRole) {
  return {admin:!role || role==="owner",review:!role || role==="owner" || role==="reviewer",edit:role!=="viewer"};
}
export function useAccess() {
  const account=useContext(AccountContext);
  const role=account?.workspace.role;
  return {...permissions(role),role,refreshMembers:role ? account?.refreshMembers : undefined,assignees:role ? account?.data.members.filter(m=>["owner","editor","reviewer"].includes(m.role)) : undefined};
}
export function enterWorkspace(team:string,properties:boolean) {
  selectTeam(team);
  window.location.assign(window.location.pathname+(properties?"?properties=1":""));
}
export function TeamButton({account,open,disabled}:{account?:Account;open:()=>void;disabled?:boolean}) {
  if (!account) return null;
  const {workspace}=account;
  const name=workspace.role ? workspace.name+" · "+workspace.role : "Workspaces";
  return <button className="fw-button fw-quiet ft-switch" aria-label="Team workspaces" title={name}
    disabled={disabled} onClick={open}><Users size={16}/><span>{name}</span></button>;
}

const roles={viewer:"Read the team’s projects, evidence and history.",editor:"Record observations, assign checks and edit work in progress.",
  reviewer:"Edit, approve, reject, apply and roll back corrections."};
type Role=keyof typeof roles;
const names=(Object.keys(roles) as Role[]);
const label=(role:string)=>role==="removed"?"Removed":role.slice(0,1).toUpperCase()+role.slice(1);
const choices=names.map(key=><option value={key} key={key}>{label(key)}</option>);

function Member({entry,busy,change}:{entry:TeamMember;busy:boolean;change?:(role:Role|"removed")=>void}) {
  const [target,setTarget]=useState(entry.role);
  return <div className="ft-row">
    <span><strong>{entry.name}</strong>{entry.uid && <small>{entry.uid}</small>}</span>
    {change && entry.role!=="owner" ? <>
      <select aria-label={"Role for "+entry.name} value={target} disabled={busy} onChange={e=>setTarget(e.target.value as Role|"removed")}>
        {choices}<option value="removed">Remove access</option>
      </select>
      {target!==entry.role && target!=="owner" && <button disabled={busy} className="fw-button"
        onClick={()=>change(target)}>{target==="removed"?"Confirm removal":"Save role"}</button>}
    </> : <span>{label(entry.role)}</span>}
  </div>;
}

export function Teams({account,update,properties,close}:{account:Account;update:(a:Account)=>void;properties:boolean;close:()=>void}) {
  const modal=useRef<HTMLDialogElement>(null);
  const {data,workspace,uid}=account;
  const team=data.teams.find(row=>row.id===workspace.id);
  const [name,setName]=useState("");
  const [alias,setAlias]=useState("");
  const [member,setMember]=useState("");
  const [accountId,setAccountId]=useState("");
  const [role,setRole]=useState<Role>("viewer");
  const [busy,setBusy]=useState(false);
  const [error,setError]=useState("");
  const [message,setMessage]=useState("");
  const lock=useRef(false);
  useEffect(()=>{const node=modal.current!;node.showModal();return ()=>node.close();},[]);

  async function run(action:()=>Promise<void>) {
    if (lock.current) return;
    lock.current=true;setBusy(true);setError("");setMessage("");
    try {await action();}
    catch (e) {setError(apiError(e));}
    finally {lock.current=false;setBusy(false);}
  }
  async function reload(cursor?:number):Promise<void> {
    const next=await api.teams(cursor);
    const selected=next.teams.find(row=>row.id===workspace.id);
    if (team && !selected) throw new Error("This team is unavailable. Return to your own workspace.");
    if (cursor && team?.revision===selected?.revision) next.events=[...data.events,...next.events];
    else if (cursor) return reload();
    update({...account,data:next,workspace:{...workspace,role:selected?.role}});
  }
  const setAccess=(id:string,display:string,next:Role|"removed")=>void run(async()=>{
    if (!team) return;
    await api.setTeamMember(team,id.trim(),display.trim(),next);
    setMember("");setAccountId("");setRole("viewer");
    setMessage("Access updated for "+display+".");
    await reload();
  });
  return <dialog ref={modal} className="ft-dialog" aria-labelledby="ft-heading"
    onCancel={e=>{e.preventDefault();if (!busy) close();}}>
    <header><h2 id="ft-heading">Workspaces</h2><button className="fw-icon-button" aria-label="Close workspaces"
      disabled={busy} onClick={close}><X size={18}/></button></header>
    <div className="ft-body">
      <div className="ft-account"><span>My account ID<strong>{uid}</strong></span>
        <button className="fw-button" onClick={()=>void run(async()=>{
          await navigator.clipboard.writeText(uid);setMessage("Account ID copied.");
        })}><Copy size={14}/>Copy ID</button></div>
      <p>Use this ID to join a team. Your personal records stay in your own workspace.</p>
      <nav aria-label="Available workspaces">
        {[{id:"",name:"My workspace",role:"personal"},...data.teams].map(row=>{
          const current=row.id===(team?.id ?? "");
          return <button className="ft-row" key={row.id} aria-current={current} disabled={current || busy}
            onClick={()=>enterWorkspace(row.id,properties)}>
            <span><strong>{row.name}</strong><small>{label(row.role)}{row.id && " · "+row.id.slice(-6)}</small></span>
            {current ? <Check size={17}/> : <ArrowRight size={17}/>}</button>;
        })}
      </nav>
      {team && <section>
        <h3>{team.name} · members</h3>
        <p>{team.role==="owner" ? "Members can read all projects, evidence, images and exports in this team." : roles[team.role]}</p>
        {data.members.map(entry=><Member key={entry.name+"-"+entry.role} {...{entry,busy}}
          change={team.role==="owner" && entry.uid ? next=>setAccess(entry.uid!,entry.name,next) : undefined}/>)}
        {team.role==="owner" && <>
          <details className="ft-new">
            <summary>Add a member</summary>
            <p>Use the account ID from their Workspaces screen. No message is sent. Names stay attached to previous assignments.</p>
            <fieldset disabled={busy}>
              <label>Account ID<input value={accountId} autoComplete="off" maxLength={128} onChange={e=>setAccountId(e.target.value)}/></label>
              <div className="ft-pair">
                <label>Assignment name<input maxLength={60} value={member} onChange={e=>setMember(e.target.value)}/></label>
                <label>Role<select value={role} onChange={e=>setRole(e.target.value as Role)}>{choices}</select></label>
              </div>
              <p>{roles[role]}</p>
              <button className="fw-button fw-primary" disabled={!accountId.trim() || accountId.trim()===uid || !member.trim()}
                onClick={()=>setAccess(accountId,member,role)}>Grant access</button>
            </fieldset>
          </details>
          <details className="ft-history"><summary>Access history · {team.revision}</summary>
            {data.events.map(event=><div key={event.revision}>
              <strong>r{event.revision} · {event.name} · {event.previous && label(event.previous)+" → "}{label(event.role)}</strong>
              <small>{new Date(event.timestamp).toLocaleString("en-AU")} · {event.actor}</small></div>)}
            {!!data.beforeRevision && <button disabled={busy} className="fw-button" onClick={()=>void run(()=>reload(data.beforeRevision))}>Earlier changes</button>}
          </details>
        </>}
      </section>}
      <details className="ft-create"><summary>Create a team</summary>
        <p>Start with an empty workspace. Your personal projects and drafts stay where they are.</p>
        <fieldset disabled={busy}>
          <div className="ft-pair"><label>Team name<input maxLength={60} value={name} onChange={e=>setName(e.target.value)}/></label>
            <label>Your assignment name<input maxLength={60} value={alias} onChange={e=>setAlias(e.target.value)}/></label></div>
          <button className="fw-button fw-primary" disabled={!name.trim() || !alias.trim()} onClick={()=>void run(async()=>{
            const receipt=await api.createTeam(name.trim(),alias.trim());
            enterWorkspace(receipt.id,properties);
          })}>Create and open</button>
        </fieldset>
      </details>
    </div>
    <footer><span role={error?"alert":"status"}>{error || (busy ? "Checking access…" : message)}</span>
      <button className="fw-button" disabled={busy} onClick={()=>void run(()=>reload())}>Refresh access</button></footer>
  </dialog>;
}
