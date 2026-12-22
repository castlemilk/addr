import { useEffect, useState } from "react";
import { apiError } from "../../../lib/annotations/api";
import { useAccess } from "../Teams";

type Props = {
  owner:string; due:string; brief?:string; review?:boolean;
  onOwner:(value:string)=>void; onDue:(value:string)=>void; onBrief?:(value:string)=>void;
};

export default function AssignmentInputs({owner,due,brief,review,onOwner,onDue,onBrief}:Props) {
  const {assignees,refreshMembers}=useAccess();
  const [attempt,retry]=useState(0);
  const [problem,setProblem]=useState("");
  useEffect(() => {
    if (!refreshMembers) return;
    let current=true;
    refreshMembers().then(() => {
      if (current) setProblem("");
    },error => {
      if (current) setProblem(apiError(error, "read"));
    });
    return () => {current=false;};
  },[refreshMembers,attempt]);
  return <>
    <div className="pr-pair">
      <label>Owner{assignees ? <select aria-label="Assigned member" value={owner} onChange={e=>onOwner(e.target.value)}>
        <option value="">Unassigned</option>
        {owner && !assignees.some(member=>member.name===owner) && <option disabled value={owner}>{owner} · inactive</option>}
        {assignees.map(member=><option value={member.name} key={member.name}>{member.name} · {member.role}</option>)}
      </select> : <input maxLength={60} placeholder="Name or team" value={owner} onChange={e=>onOwner(e.target.value)}/>}</label>
      <label>{review ? "Review by" : "Due date"}<input type="date" value={due} onChange={e=>onDue(e.target.value)}/></label>
    </div>
    <small>For this workspace only. No notification is sent. {assignees &&
      <button className="fw-text-button" type="button" onClick={()=>retry(n=>n+1)}>Refresh members</button>}
    </small>
    {problem && <p role="alert" className="pr-error">{problem}</p>}
    {onBrief && <label>Instructions<textarea maxLength={1500} rows={3} placeholder="What should be checked?" value={brief || ""}
      onChange={e=>onBrief(e.target.value)}/></label>}
  </>;
}
