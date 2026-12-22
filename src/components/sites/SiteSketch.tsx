import { useId, useMemo } from "react";
import { localMercator } from "@/lib/local-mercator";
import type { SiteLayers } from "@/lib/sites/client";
import { format } from "@/lib/explorer/display";
import type { Terrain } from "@/lib/sites/export";
import type { SiteGeometry, SiteRecordJson } from "@/lib/sites/types";
import type { Transect } from "@/lib/elevation";
import styles from "./sites.module.css";

type Project=(point:number[])=>[number,number];
const rings=(g:SiteGeometry)=>g.type==="Polygon" ? g.coordinates : g.coordinates.flat();
const line=(points:number[][],project:Project)=>"M"+points.map(p=>project(p).join(",")).join("L");
const outline=(geometry:SiteGeometry,project:Project)=>rings(geometry).map(r=>line(r,project)+"Z").join("");

function Ground({grid,project}:{grid:Terrain["grid"];project:Project}) {
  const {origin,cols,west,north,step,values}=grid;
  const valid=values.filter(v=>v!=null);
  const low=Math.min(...valid),high=Math.max(...valid);
  const colours=["#a2e4dd","#81d6c2","#74c096","#a3c967","#d9cc61","#e8b258","#d9884b","#c4593e"];
  const paths=colours.map(()=>"");
  const [x,y]=project([origin.lon,origin.lat]);
  const {unproject}=localMercator(origin);
  const sx=project(unproject(1,0))[0]-x;
  const sy=project(unproject(0,-1))[1]-y;
  for (const [i,v] of values.entries()) {
    if (v==null) continue;
    const band=Math.round((colours.length-1)*(v-low)/Math.max(.01,high-low));
    paths[band]+="M"+(west+i%cols*step)+" "+(Math.floor(i/cols)*step-north)+"h"+step+"v"+step+"h-"+step+"Z";
  }
  return <g transform={"translate("+x+" "+y+") scale("+sx+" "+sy+")"}>{paths.map((d,i)=><path key={i} d={d} fill={colours[i]} stroke={colours[i]} strokeWidth=".035"/>)}</g>;
}

const colours:Record<string,string>={grid:"#006c63",planning:"#d72653",study:"#087fca",footprint:"#405d69",candidate:"#c5691c",roof:"#a50f88",
  strip:"#4ba888",path:"#b38c58",crossing:"#9e6d55",trail:"#213f66",trees:"#228446"};
const labels:Record<string,string>={grid:"Ground grid",planning:"Planning",study:"1% AEP study",footprint:"Building",candidate:"Unconfirmed",
  roof:"Roof",strip:"Strip",path:"Path",crossing:"Crossing",trail:"Trail",trees:"Crowns"};

function Extras({layers,project}:{layers:SiteLayers;project:Project}) {
  const {site,show,tab,overlays}=layers;
  const street=tab==="street";
  return <>
    {street && show("trail") && site?.trails.map((l,i)=><path key={i} d={line(l.coordinates,project)} fill="none"
      data-shape="trail" stroke={colours.trail} strokeWidth="2.4" vectorEffect="non-scaling-stroke" strokeDasharray="4 3"/>)}
    {overlays?.map((f,i)=><path key={i} data-shape={street ? "trees" : "roof"} d={outline(f.geometry,project)}
      fill={street ? colours.trees : "none"} fillOpacity=".22" fillRule="evenodd"
      stroke={street ? colours.trees : colours.roof} strokeWidth="1.5" vectorEffect="non-scaling-stroke"
      strokeDasharray={street ? undefined : "5 2"}/>)}
  </>;
}

/** The district and inset use identical geometry and one set of layer switches. */
export function SelectedDetail({layers,project}:{layers:SiteLayers;project:Project}) {
  const id=useId();
  const {site,tab,terrain,show}=layers;
  if (!site?.lot) return null;
  const grid=tab==="terrain" && show("grid") && terrain.data?.grid;
  return <g data-map-detail={tab}>
    {grid && <>
      <clipPath id={id}><path d={outline(site.lot,project)} clipRule="evenodd"/></clipPath>
      <g clipPath={"url(#"+id+")"} data-shape="grid"><Ground grid={grid} project={project}/></g>
      {show("footprint") && site.layers.filter(l=>l.kind==="footprint").map((f,i)=><path key={i}
        d={outline(f.geometry,project)} fill="#16393c29" fillRule="evenodd" stroke="#15383c" strokeWidth="1.25"/>)}
      <path d={outline(site.lot,project)} fill="none" stroke="#0c3038" strokeWidth="2"/>
    </>}
    {tab==="flood" && show("candidate") && site.layers.filter(l=>l.kind==="candidate").map((f,i)=><path key={i}
      d={outline(f.geometry,project)} fill="#bd531b25" fillRule="evenodd" stroke={colours.candidate}
      strokeDasharray="5 3" strokeWidth="2" data-shape="candidate"/>)}
    <Extras layers={layers} project={project}/>
  </g>;
}

export default function SiteSketch({site,layers,profile}:{
  site:SiteRecordJson;layers:SiteLayers;profile?:Transect;
}) {
  const pattern=useId(),clip=useId();
  const {tab,extra,overlays,show,toggle}=layers;
  const terrain=layers.terrain.data;
  const street=tab==="street",ground=tab==="terrain";
  const shapes=useMemo(()=>{
    if (!site.lot) return;
    const origin=terrain?.grid.origin??site.addresses[0];
    const frame=localMercator(origin);
    const project:Project=([x,y])=>{
      const [east,north]=frame.project(x,y);
      return [east,-north];
    };
    const items=site.layers.filter(l=>street ? ["footprint","strip","path","crossing"].includes(l.kind) :
      ground ? l.kind==="footprint" : ["planning","study","footprint","candidate"].includes(l.kind));
    const coords=[site.lot,...items.map(i=>i.geometry)].flatMap(g=>rings(g).flat().map(project));
    const xs=coords.map(p=>p[0]),ys=coords.map(p=>p[1]);
    const minX=Math.min(...xs),maxX=Math.max(...xs),minY=Math.min(...ys),maxY=Math.max(...ys);
    const h=Math.max(10,maxY-minY,(maxX-minX)/1.6)*1.25,w=h*1.6;
    const x=(maxX+minX-w)/2,y=(maxY+minY-h)/2;
    return {lot:outline(site.lot,project),items,project,x,y,w,h};
  },[site,terrain,street,ground]);
  if (!shapes) return null;
  const {lot,items,project,x,y,w,h}=shapes;
  const d=(kind:string)=>items.filter(i=>i.kind===kind).map(i=>outline(i.geometry,project)).join("");
  const keys=street ? ["strip","path","crossing","trail","trees"] : ground ? ["grid","footprint"] :
    ["planning","study","footprint","candidate","roof"];
  const options=keys.filter(k=>(k==="grid" && !!terrain) || k==="roof" || k==="trees" || (k==="trail" ? !!site.trails.length : !!d(k)));
  const scale=[1,2,5,10,20,50,100,200].filter(n=>n<w*.24).at(-1)??1;
  const values=terrain?.grid.values.filter(v=>v!=null);
  return <>
    <div className={styles.sketch}>
      <svg viewBox={[x,y,w,h].join(" ")} role="img" aria-label={"North-up site plan with "+options.filter(show).map(k=>labels[k]).join(", ")}>
        <defs>
          <pattern id={pattern} width={w/50} height={w/50} patternUnits="userSpaceOnUse">
            <path d={"M0 "+w/50+"L"+w/50+" 0"} stroke={colours.planning} strokeWidth={w/240}/>
          </pattern>
          <clipPath id={clip}><path d={lot} clipRule="evenodd"/></clipPath>
        </defs>
        <path d={lot} fill="#fffefa" fillRule="evenodd"/>
        {terrain && show("grid") && <g clipPath={"url(#"+clip+")"}><Ground grid={terrain.grid} project={project}/></g>}
        {["strip","path","crossing","study","planning","footprint","candidate"].filter(k=>show(k)&&d(k)).map(k=>
          <path key={k} data-shape={k} d={d(k)} fill={k==="planning" ? "url(#"+pattern+")" : colours[k]}
            fillRule="evenodd" fillOpacity={k==="planning" ? 1 : k==="footprint" ? .22 : k==="candidate" ? .12 : .62}
            stroke={colours[k]} strokeWidth="1.35" strokeDasharray={k==="candidate" ? "5 3" : undefined} vectorEffect="non-scaling-stroke"/>)}
        <Extras layers={layers} project={project}/>
        <path d={lot} fill="none" stroke="#11343e" strokeWidth="1.6" vectorEffect="non-scaling-stroke"/>
        {profile && <g><path d={line(profile.ends,project)} stroke="#16313c" strokeWidth="2" vectorEffect="non-scaling-stroke"/>
          {profile.ends.map((p,i)=><g key={i} transform={"translate("+project(p).join(" ")+")"}>
            <circle r={w*.028} fill="#153338"/><text textAnchor="middle" y={w*.01} fontSize={w*.029} fill="white">{i?"B":"A"}</text>
          </g>)}</g>}
      </svg>
      <span className={styles.north}>N<span>➤</span></span>
      <span className={styles.scale}>{scale} m<i style={{width:100*scale/w+"cqw"}}/></span>
    </div>
    {values?.length ? <div className={styles.ramp}><span>{format(Math.min(...values),"m",2)}</span><i/>
      <span>{format(Math.max(...values),"m AHD",2)}</span></div> : null}
    <div className={styles.toggles}>{options.map(k=><label key={k}>
      <input type="checkbox" checked={show(k)} style={{accentColor:colours[k]}}
        onChange={()=>toggle(k)}/>{labels[k]}
    </label>)}</div>
    {extra.pending && <p role="status">Loading {street ? "crowns" : "roof"}…</p>}
    {extra.error && <p role="alert">{extra.error} <button onClick={extra.retry}>Retry</button></p>}
    {extra.data && !overlays?.length && <p>No {street ? "crown outlines" : "selected roof"} available.</p>}
  </>;
}
