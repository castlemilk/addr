"use client";

import { createContext, useContext, useRef, useState } from "react";
import { ArrowRight, Check, Copy, RotateCw } from "lucide-react";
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
export function enterWorkspace(team:string,search="?view=today") {
  selectTeam(team);
  window.location.assign(window.location.pathname+search);
}
const roles={viewer:"Read the team’s projects, evidence and history.",editor:"Record observations, assign checks and edit work in progress.",
  reviewer:"Edit, approve, send back, reject, apply and roll back corrections."};
const abilities:[string,TeamRole[]][]=[
  ["Read, and download exports",["viewer","editor","reviewer","owner"]],
  ["Record, add photos and hand out checks",["editor","reviewer","owner"]],
  ["Approve, send back, turn down, apply and roll back",["reviewer","owner"]],
  ["Add people, change roles, and manage projects and labels",["owner"]],
];
const columns:TeamRole[]=["viewer","editor","reviewer","owner"];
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
      {target!==entry.role && target!=="owner" && <button disabled={busy} className="fa-button"
        onClick={()=>change(target)}>{target==="removed"?"Confirm removal":"Save role"}</button>}
    </> : <span>{label(entry.role)}</span>}
  </div>;
}

/** People, roles and the spaces this account can open. It was a window over the page; it's a page of its own now. */
export function People({account,update}:{account:Account;update:(a:Account)=>void}) {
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
  const owner=team?.role==="owner";
  const active=data.members.filter(entry=>entry.role!=="removed").length;
  return <main className="fa-page ft-people"><header className="fa-head"><div>
    <h1>{!team ? "Only you" : `${active} ${active===1 ? "person" : "people"}`}</h1>
    <p>{!team ? "This is your own space. Nobody else can open it." : owner ? "You’re the owner, so you decide who can do what. Everyone here can read all of this team’s projects, evidence, images and exports." : roles[team.role as Role]+" Only an owner can change who’s here."}</p></div>
    <button className="fa-button" disabled={busy} onClick={()=>void run(()=>reload())}><RotateCw size={15}/>Refresh access</button></header>
    {(error || message || busy) && <div className="fa-note" data-quiet={!error || undefined}><p role={error?"alert":"status"}>{error || (busy ? "Checking access…" : message)}</p></div>}
    <div className="fa-two ft-body"><div>
      {team && <section className="fa-group"><h2>{team.name}</h2>
        <div className="ft-members">{data.members.map(entry=><Member key={entry.name+"-"+entry.role} {...{entry,busy}}
          change={owner && entry.uid ? next=>setAccess(entry.uid!,entry.name,next) : undefined}/>)}</div>
        {owner && <p>Removing someone keeps their name on work they’ve done. A file they’ve already downloaded can’t be taken back.</p>}
        {owner && <details className="ft-new">
          <summary>Add someone</summary>
          <p>Ask for the account ID from their own People page. No message is sent.</p>
          <fieldset disabled={busy}>
            <label>Their account ID<input value={accountId} autoComplete="off" maxLength={128} onChange={e=>setAccountId(e.target.value)}/></label>
            <div className="ft-pair">
              <label>Name on checks<input maxLength={60} value={member} onChange={e=>setMember(e.target.value)}/></label>
              <label>Role<select value={role} onChange={e=>setRole(e.target.value as Role)}>{choices}</select></label>
            </div>
            <p>{roles[role]}</p>
            <button className="fa-button fa-primary" disabled={!accountId.trim() || accountId.trim()===uid || !member.trim()}
              onClick={()=>setAccess(accountId,member,role)}>Grant access</button>
          </fieldset>
        </details>}
      </section>}
      <section className="fa-group"><h2>Your spaces</h2>
        <nav aria-label="Available workspaces">
          {[{id:"",name:"My own space",role:"only you"},...data.teams].map(row=>{
            const current=row.id===(team?.id ?? "");
            return <button className="ft-row" key={row.id} aria-current={current} disabled={current || busy}
              onClick={()=>enterWorkspace(row.id,"?view=today")}>
              <span><strong>{row.name}</strong><small>{label(row.role)}{row.id && ", "+row.id.slice(-6)}</small></span>
              {current ? <Check size={17}/> : <ArrowRight size={17}/>}</button>;
          })}
        </nav>
        <details className="ft-create"><summary>Start a team</summary>
          <p>It begins empty. Your own projects and drafts stay where they are.</p>
          <fieldset disabled={busy}>
            <div className="ft-pair"><label>Team name<input maxLength={60} value={name} onChange={e=>setName(e.target.value)}/></label>
              <label>Your name on checks<input maxLength={60} value={alias} onChange={e=>setAlias(e.target.value)}/></label></div>
            <button className="fa-button fa-primary" disabled={!name.trim() || !alias.trim()} onClick={()=>void run(async()=>{
              const receipt=await api.createTeam(name.trim(),alias.trim());
              enterWorkspace(receipt.id,"?view=people");
            })}>Create and open</button>
          </fieldset>
        </details>
      </section>
    </div><aside>
      <section><h2>Joining a team</h2><div className="ft-account"><span>Your account ID<strong>{uid}</strong></span>
        <button className="fa-button" onClick={()=>void run(async()=>{
          await navigator.clipboard.writeText(uid);setMessage("Account ID copied.");
        })}><Copy size={14}/>Copy</button></div>
        <p>Give this to the team’s owner. Your own space stays private.</p></section>
      {team && <section><h2>What each role can do</h2><div className="ft-scroll"><table className="ft-roles">
        <thead><tr><td/>{columns.map(role=><th scope="col" key={role} data-mine={role===team.role || undefined}>{label(role)}</th>)}</tr></thead>
        <tbody>{abilities.map(([what,who])=><tr key={what}><th scope="row">{what}</th>{columns.map(role=><td key={role}>
          {who.includes(role) ? <Check size={16} aria-label="Yes"/> : <span className="sr-only">No</span>}</td>)}</tr>)}</tbody></table></div></section>}
      {owner && <section><details className="ft-history"><summary>Changes to access ({team.revision})</summary>
        {data.events.map(event=><div key={event.revision}>
          <strong>{event.name}: {event.previous && label(event.previous)+" to "}{label(event.role)}</strong>
          <small>{new Date(event.timestamp).toLocaleString("en-AU")} by {event.actor}</small></div>)}
        {!!data.beforeRevision && <button disabled={busy} className="fa-button" onClick={()=>void run(()=>reload(data.beforeRevision))}>Earlier changes</button>}
      </details></section>}
    </aside></div>
  </main>;
}
