import { useState } from "react";
import { ArrowUpRight, CodeXml, Copy } from "lucide-react";
import { layers, root } from "@/lib/property-api/contract";
import { scenarioQuery, type Settings } from "@/lib/scenarios/types";

/** Generate requests for the exact displayed identity. Never put a credential or a
 * caller-supplied server URL in a snippet. The stdio server chooses its own origin. */
export default function DataAccess({uuid,input}:{uuid:string;input?:Settings}) {
  const [origin,setOrigin]=useState("");
  const [mode,setMode]=useState<"HTTP"|"MCP">("HTTP");
  const [choice,setChoice]=useState(input ? "scenario" : "property");
  const [copied,setCopied]=useState("");
  const key={key:uuid};
  const options=[
    ...(input ? [{id:"scenario",label:"Current scenario",
      path:"/scenarios/"+input.scenario+"?"+scenarioQuery(input)+"&series=true",name:"explore_property_scenario",args:{...key,...input,series:true}}] : []),
    {id:"property",label:"Property summary",path:"",name:"get_property",args:key},
    {id:"model",label:"3D building mesh",path:"/model",name:"get_property_model",args:key},
    {id:"terrain",label:"Ground heights",path:"/terrain",name:"get_property_terrain",args:key},
    ...Object.entries(layers).map(([layer,label])=>({id:"layer/"+layer,label:label+" · GeoJSON",
      path:"/layers/"+layer,name:"get_property_layer",args:{...key,layer}})),
  ];
  const current=options.find(o=>o.id===choice) ?? options[0];
  const url=origin+root+"/properties/"+encodeURIComponent(uuid)+current.path;
  const snippet=mode==="HTTP" ? url : JSON.stringify({name:current.name,arguments:current.args},null,2);
  const copy=async()=>{
    try { await navigator.clipboard.writeText(snippet); setCopied("Copied"); }
    catch { setCopied("Select text to copy"); }
    setTimeout(()=>setCopied(""),2200);
  };
  return <details className="ex-access" onToggle={e=>{if(e.currentTarget.open) setOrigin(window.location.origin);}}>
    <summary>Use this data via API or MCP</summary>
    <div>
      <div className="ex-connections">
        <div className="ex-switch" role="group" aria-label="Data access method">
          {(["HTTP","MCP"] as const).map(m=><button type="button" key={m} aria-pressed={m===mode}
            onClick={()=>{setCopied("");setMode(m);}}>{m}</button>)}
        </div>
        <select aria-label="Property data" value={current.id} onChange={e=>{setCopied("");setChoice(e.target.value);}}>
          {options.map(o=><option key={o.id} value={o.id}>{o.label}</option>)}
        </select>
        <button type="button" className="ex-text" onClick={copy}><Copy size={15}/>{copied || (mode==="HTTP" ? "Copy URL" : "Copy tool call")}</button>
      </div>
      <pre><code>{snippet}</code></pre>
      <p>{mode==="MCP" ? "Use these tools/call parameters with the local addr-properties or addr-review server. " :
        "Send a GET request. GeoJSON uses WGS84 coordinates. "}
        Availability depends on the local register. Missing evidence stays unknown.</p>
      <div className="ex-connections">
        <a href={url} target="_blank" rel="noreferrer"><CodeXml size={16}/>Open JSON</a>
        <a href={root+"/openapi.json"} target="_blank" rel="noreferrer">OpenAPI <ArrowUpRight size={14}/></a>
        <a href="https://github.com/castlemilk/addr/blob/main/docs/design/property-api.md" target="_blank" rel="noreferrer">Setup guide <ArrowUpRight size={14}/></a>
      </div>
    </div>
  </details>;
}
