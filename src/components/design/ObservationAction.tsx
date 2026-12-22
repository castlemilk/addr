import { useState } from "react";
import { MapPinned } from "lucide-react";
import { observationReference, readObservation, type CheckTarget } from "@/lib/design/observations";
import type { XY } from "@/lib/design/geometry";
import type { Shadow } from "@/lib/design/shadow";
import type { Landscape } from "@/lib/design/scene";
import type { DesignDetail } from "@/lib/design/types";
import styles from "./design.module.css";

export type CheckProps = {
  street:string; scene:Landscape; shadow:Shadow; points:XY[]; target:CheckTarget;
};
type Editor = typeof import("./SiteObservation").default;

// Load the Fieldwork editor only when requested. A failed chunk load must
// leave the plan usable, including its independent local design draft.
export function ObservationAction({data,...props}: CheckProps & {data:DesignDetail}) {
  const reference = observationReference(data,props.scene,props.target);
  const [open,setOpen] = useState<Editor | "loading" | "error">();
  const [saved,setSaved] = useState(()=>!!readObservation(reference.key).value);
  async function launch() {
    setOpen("loading");
    try {
      const {default:Editor} = await import("./SiteObservation");
      setOpen(()=>Editor);
    } catch { setOpen("error"); }
  }
  const Editor = typeof open==="function" ? open : undefined;
  return <>
    <button className={styles.checkSite} onClick={launch} disabled={open==="loading"}>
      <MapPinned size={16}/>{open==="loading" ? "Opening Fieldwork…" : saved ? "View site observation" : "Check on site"}
    </button>
    {open==="error" && <p role="alert">Fieldwork could not load. Try opening it again.</p>}
    {Editor && <Editor {...props} reference={reference} close={()=>{
      setSaved(!!readObservation(reference.key).value);
      setOpen(undefined);
    }}/>}
  </>;
}
