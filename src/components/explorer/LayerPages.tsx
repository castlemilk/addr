import { useEffect, useRef, useState } from "react";
import { ChevronLeft, ChevronRight, Download } from "lucide-react";
import { download } from "@/lib/explorer/display";
import { completeLayer, layerLimit, readLayerPage, useEvidence } from "@/lib/sites/client";

export type LayerCursor = {path:string; offset:number; layerVersion:string};

type Page = Awaited<ReturnType<typeof readLayerPage>>;

function Properties({data}:{data:Page}) {
  const [index,select] = useState(0);
  const first = data.page.offset+1;
  return <div className="ex-layer-properties">
    <select aria-label="Feature on this page" value={index} onChange={e=>select(Number(e.target.value))}>
      {data.features.map(({geometry},i)=><option value={i} key={i}>Feature {first+i} · {geometry.type}</option>)}
    </select>
    <pre role="region" aria-label="Feature properties" tabIndex={0}>{JSON.stringify(data.features[index].properties,null,2)}</pre>
  </div>;
}

export default function LayerPages({path,request,go}:{
  path:string; request:string; go:(next?:LayerCursor)=>void;
}) {
  const {data,error,retry} = useEvidence(request,readLayerPage);
  const [preview,setPreview] = useState(false);
  const [busy,setBusy] = useState(false);
  const [failure,setFailure] = useState("");
  const transfer = useRef<AbortController | null>(null);
  const navigation = useRef<HTMLDivElement>(null);
  const moving = useRef(false);
  // The loading state briefly removes the control that initiated the page change.
  useEffect(()=>{
    if (data && moving.current && document.activeElement===document.body) {
      navigation.current?.querySelector("select")?.focus({preventScroll:true});
    }
    if (data || error) moving.current=false;
  },[data,error]);
  useEffect(()=>()=>transfer.current?.abort(),[]);

  function restart() {
    setFailure("");
    if (request===path) retry();
    else go();
  }
  if (!data) return <div className="ex-layer-pages" role="status">
    {error || "Loading layer…"}
    {error && <button type="button" className="ex-text" onClick={restart}>{request===path ? "Retry" : "Start over"}</button>}
  </div>;

  const {page,features,layerVersion} = data;
  const {limit,offset,total,nextOffset} = page;
  const pages = Math.ceil(total/limit);
  const move = (offset:number) => {
    setFailure("");
    moving.current=true;
    go({path,offset,layerVersion});
  };
  const exportAll = async () => {
    setFailure("");
    setBusy(true);
    const controller = new AbortController();
    transfer.current = controller;
    try {
      const params = new URLSearchParams({limit:String(layerLimit),layerVersion});
      const full = features.length===total ? data : await completeLayer(path+"?"+params,controller.signal);
      if (controller.signal.aborted) return;
      if (full.features.length!==total) throw Error("The number of features changed. Refresh the layer.");
      download(JSON.stringify({...full,page:undefined}),"addr-"+full.uuid+"-"+full.layer+".geojson","application/geo+json");
    } catch (err) {
      if (!controller.signal.aborted) setFailure(err instanceof Error ? err.message : "Could not download the layer.");
    } finally {
      if (!controller.signal.aborted) setBusy(false);
    }
  };
  return <>
    <div className="ex-layer-pages">
      <b role="status">{pages>1 && <>{offset+1}–{offset+features.length} of </>}{total} {total===1 ? "feature" : "features"}</b>
      {pages>1 && <div ref={navigation} className="ex-layer-nav" role="group" aria-label="Layer pages">
        <button type="button" aria-label="Previous page" disabled={busy || !offset} onClick={()=>move(offset-limit)}><ChevronLeft size={17}/></button>
        <select aria-label="Layer page" disabled={busy} value={offset} onChange={e=>move(Number(e.target.value))}>
          {Array.from({length:pages},(_,i)=><option key={i} value={limit*i}>Page {i+1} of {pages}</option>)}
        </select>
        <button type="button" aria-label="Next page" disabled={busy || nextOffset===null} onClick={()=>nextOffset!==null && move(nextOffset)}><ChevronRight size={17}/></button>
      </div>}
      {total>0 && <button type="button" className="ex-text" aria-expanded={preview} onClick={()=>setPreview(!preview)}>
        {preview ? "Hide properties" : "Preview properties"}
      </button>}
      <button type="button" className="ex-text" disabled={busy} onClick={exportAll}>
        <Download size={15}/>{busy ? "Preparing file…" : "Download full GeoJSON"}
      </button>
    </div>
    {failure && <div className="ex-layer-pages" role="alert">{failure}
      <button type="button" className="ex-text" onClick={restart}>Refresh layer</button>
    </div>}
    {preview && total>0 && <Properties key={offset} data={data}/>}
  </>;
}
