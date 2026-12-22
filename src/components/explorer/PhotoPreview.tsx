import { useState } from "react";
import { ChevronsLeftRight, Images, RefreshCw } from "lucide-react";
import { dateLabel, type History } from "@/lib/history/types";
import { camera, PhotoImage, usePhotoPair, type Comparison } from "./PhotoImages";
import ui from "./preview.module.css";

// The teaser is drawn from the exact same two dated frames and lot mask as the
// full viewer. The undated map and the illustrative home artwork are separate.
export default function PhotoPreview({panel,history}:{panel:Comparison;history:History}) {
  const pair=usePhotoPair(panel);
  const [position,setPosition]=useState(50);
  const [early,late]=history.captures.map(c=>dateLabel(c.acquired));
  const label=position+"% "+early+", "+(100-position)+"% "+late;
  const overlap=(history.coveragePercent??0)<35;
  return <div className={ui.preview} data-preview-pair={pair.state}>
    {pair.state==="ready" ? <>
      <PhotoImage panel={panel} camera={camera(panel,{zoom:1,overlap},660,408)} position={position}
        ready label={"Dated aerial photos. "+label} fail={pair.fail} shade/>
      <input type="range" aria-label="Preview aerial dates" min={0} max={100} value={position}
        aria-valuetext={label} onChange={e=>setPosition(e.currentTarget.valueAsNumber)}
        onDoubleClick={()=>setPosition(50)}/>
      <div className={ui.rule} aria-hidden style={{left:position+"%"}}>
        <ChevronsLeftRight size={19}/>
      </div>
      {position>24 && <span aria-hidden className={ui.early}>{early}</span>}
      {position<76 && <span aria-hidden className={ui.late}>{late}</span>}
      {overlap && <span className={ui.overlap}>Zoomed to overlap</span>}
    </> : pair.state==="error" ? <div className={ui.status} role="alert">
      <b>One or both photos couldn’t load</b>
      <button type="button" onClick={pair.retry}><RefreshCw size={16}/>Retry photos</button>
    </div> : <div className={ui.status} role="status"><Images size={25}/>Loading both dates…</div>}
  </div>;
}
