"use client";

import { useState, useSyncExternalStore } from "react";
import { Check, Download, Minus } from "lucide-react";
import { advance, outcome, parsePilot, type Pilot, type Stage } from "@/lib/brief/pilot";
import { shift } from "@/lib/brief/week";
import { australian } from "@/lib/updates/model";
import styles from "./weekly.module.css";

const key="addr:private:brief-pilot:1",event="addr-brief-pilot";
function subscribe(listener:()=>void) {
  window.addEventListener("storage",listener);
  window.addEventListener(event,listener);
  return ()=>{window.removeEventListener("storage",listener);window.removeEventListener(event,listener);};
}
function read() {
  try {return localStorage.getItem(key);} catch {return null;}
}
function save(pilot:Pilot|null) {
  try {
    if (pilot) localStorage.setItem(key,JSON.stringify(pilot));
    else localStorage.removeItem(key);
    window.dispatchEvent(new Event(event));
    return true;
  } catch {return false;}
}

export function recordVisit(at:number|undefined,stage:Stage) {
  if (!at) return;
  const pilot=parsePilot(read());
  if (!pilot) return;
  const next=advance(pilot,australian.format(Date.now()),at,stage);
  if (next!==pilot) save(next);
}

export function Participation({today,ready}:{today:string;ready:boolean}) {
  const pilot=parsePilot(useSyncExternalStore(subscribe,read,()=>null));
  const [failed,setFailed]=useState(false);
  if (!today || (!ready && !pilot)) return null;
  const result=pilot && outcome(pilot,today);
  const finish=pilot && new Date(shift(pilot.start,30)).toLocaleDateString("en-AU",{timeZone:"Australia/Sydney",dateStyle:"medium"});
  function flag(done:boolean,label:string) {
    return <li>{done ? <Check size={16} aria-label="Yes"/> : <Minus size={16} aria-label="Not recorded"/>}{label}</li>;
  }
  return <details className={styles.pilot}>
    <summary>30-day pilot{result && (result.complete ? " · Complete" : " · Active")}</summary>
    {!result ? <>
      <p>Does your brief give you a reason to come back?</p>
      <p>For 30 days, this browser can remember if you return on a later day, see a change and open it. The pilot stores a start date and your progress. It sends nothing to addr.</p>
      <button type="button" className="su-text" onClick={()=>setFailed(!save({start:today,stage:"saved"}))}>Join on this device</button>
    </> : <>
      <p>{result.complete ? "Finished " : "Runs through "}{finish}. Only this browser has your result.</p>
      <ul>
        {flag(result.returned,"Returned on a later day")}
        {flag(result.shownChange,"Shown a new or updated item")}
        {flag(result.openedChange,"Opened a changed item")}
      </ul>
      <a className="su-text" download="addr-pilot.json" href={"data:application/json;charset=utf-8,"+encodeURIComponent(JSON.stringify(result,null,2))}>
        <Download size={15}/>Download my result
      </a>
      <p>The file contains yes or no answers only. No addresses, dates or account details.</p>
      <button type="button" className="su-text" onClick={()=>setFailed(!save(null))}>Leave pilot and erase result</button>
    </>}
    {failed && <p role="alert">Couldn’t update the pilot. Check this browser’s storage settings.</p>}
  </details>;
}
