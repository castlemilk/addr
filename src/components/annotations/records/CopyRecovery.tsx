"use client";

import { useState } from "react";
import { Download } from "lucide-react";
import { downloadText } from "../../../lib/annotations/drafts";
import { removeDamagedCopy, sameWorkspace, type DamagedCopy, type Workspace } from "../../../lib/records/device";

export default function CopyRecovery({copy,scope,onRemove}:{
  copy:DamagedCopy;scope:Workspace;onRemove:()=>void;
}) {
  const [error,setError]=useState("");
  const label=copy.id==="field-list" ? "field list" : (copy.id.startsWith("fact-") ? "property draft " : "measurement ")+copy.id.slice(-8);
  const current=()=>{
    if (sameWorkspace(scope)) return true;
    setError("Workspace changed. Reopen the original workspace.");
    return false;
  };
  function remove() {
    if (!window.confirm("Permanently remove this unreadable "+label+" from this device? Download it first if you need a copy.") || !current()) return;
    try {removeDamagedCopy(copy);onRemove();}
    catch {setError("Could not remove this copy. Reload to check for changes.");}
  }
  return <div className="pb-recovery">
    <p className="pr-error" role="alert">{error || "Couldn’t read the saved "+label+". You can download its original contents before removing it. Keep this file private."}</p>
    <div className="pb-list-actions">
      <button className="fw-button" onClick={()=>{
        if (current()) downloadText(copy.raw,"private-"+copy.id+".txt");
      }}><Download size={15}/>Download copy</button>
      <button className="fw-text-button" onClick={remove}>Remove unreadable copy</button>
    </div>
  </div>;
}
