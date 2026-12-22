import { useCallback, useEffect, useRef, useState } from "react";
import { draftKey, removeDraft, writeDraft } from "../../../lib/annotations/drafts";
import { isDirty } from "../../../lib/annotations/model";
import { propertyCopy } from "../../../lib/records/checks";
import { recordWorkspace, sameWorkspace } from "../../../lib/records/device";
import type { FieldCheck } from "../../../lib/records/types";

const unavailable="This browser couldn’t read local recovery. Check storage and reload.";
const changed="The workspace or draft changed in another tab. Download your edits before reloading to compare.";

// The editor is keyed by source version. Keep the exact copy we opened or
// last wrote. A save receipt must never clear a later copy from another tab.
export function usePropertyDraft(base:FieldCheck) {
  const {id}=base;
  const [scope]=useState(recordWorkspace);
  const [initial]=useState(()=>{
    try {return propertyCopy(id);} catch {return null;}
  });
  const expected=useRef(initial?.raw);
  const [recovery,setRecovery]=useState(initial?.value);
  const [damaged,setDamaged]=useState(initial?.damaged);
  const [stale,setStale]=useState(!initial);
  const [localError,setLocalError]=useState(initial ? "" : unavailable);

  const beforeWrite=useCallback(()=>{
    if (damaged) throw new Error("Resolve the unreadable draft before editing.");
    let current:string|null|undefined;
    try {if (sameWorkspace(scope)) current=localStorage.getItem(draftKey(id));} catch { /* Fail closed. */ }
    if (current===undefined || current!==expected.current) {
      setStale(true);
      setLocalError(changed);
      throw new Error(changed);
    }
  },[scope,damaged,id]);

  useEffect(()=>{
    if (damaged || stale) return;
    const recheck=()=>{
      try {beforeWrite();} catch { /* The editor now offers a download and reload. */ }
    };
    window.addEventListener("storage",recheck);
    return ()=>window.removeEventListener("storage",recheck);
  },[beforeWrite,damaged,stale]);

  function cache(next?:FieldCheck) {
    try {beforeWrite();} catch {return false;}
    try {
      if (next && isDirty(base,next)) expected.current=writeDraft(next,base.revision);
      else if (expected.current!==null) {removeDraft(id);expected.current=null;}
      setLocalError("");
      setRecovery(undefined);
      return true;
    } catch {
      setLocalError("This browser couldn’t update local recovery. Download your draft before leaving.");
      return false;
    }
  }
  const clearSaved=useCallback(()=>{
    try {
      beforeWrite();
      if (expected.current!==null) {removeDraft(id);expected.current=null;}
      setLocalError("");
    } catch {
      setStale(true);
      setLocalError("Saved in Fieldwork. The local draft was kept. Reload to compare it.");
    }
  },[beforeWrite,id]);

  return {scope,recovery,damaged,stale,localError,beforeWrite,cache,clearSaved,
    removed:()=>{expected.current=null;setDamaged(undefined);}};
}
