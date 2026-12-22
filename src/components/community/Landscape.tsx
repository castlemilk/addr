"use client";

import Image from "next/image";
import { useState } from "react";
import { Expand } from "lucide-react";
import { landscapeSrc, originalLandscape, printNotes } from "@/lib/community/landscapes";
import { framing } from "./PlaceThumbnail";
import { Modal } from "./client";

export default function Landscape({scene,sal,label}:{scene:string;sal?:string;label?:string}) {
  const [state,setState]=useState<"loading"|"ready"|"open"|"failed">("loading");
  const failed=state==="failed";
  const plate=failed ? originalLandscape : scene;
  const note=printNotes[plate];
  const style=sal && sal!==scene && !failed ? framing(scene,Number(sal)) : undefined;
  return <>
    <span className="co-landscape" data-scene={plate} aria-hidden>
      <Image alt="" src={landscapeSrc(plate)} fill style={style}
        unoptimized loading="eager" fetchPriority="high"
        onLoad={state==="loading" ? ()=>setState("ready") : undefined}
        onError={failed ? undefined : ()=>setState("failed")}/>
    </span>
    {label && (state==="ready" || state==="open") && <button type="button" className="co-view-print"
      aria-label="View full illustration" title="View full illustration" aria-haspopup="dialog"
      onClick={()=>setState("open")}><Expand size={17}/></button>}
    {label && state==="open" && <Modal title={label} close={()=>setState("ready")}>
      <figure className="co-print">
        <Image alt={"Regional landscape illustration for "+label} src={landscapeSrc(plate)}
          unoptimized width={1536} height={512} onError={()=>setState("failed")}/>
        <figcaption className="co-fine">AI illustration inspired by the wider area. {note
          ? <>{note.text} <a href={note.url} target="_blank" rel="noopener noreferrer">{note.publisher}&nbsp;↗</a></>
          : "The buildings, terrain and distances may differ from the actual place."}</figcaption>
      </figure>
    </Modal>}
  </>;
}
