"use client";

import { Loading } from "../suburbs/MapNotice";
import { useMemo, useRef, useState, type ReactElement } from "react";
import dynamic from "next/dynamic";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { ArrowLeft, ArrowUpRight, ChevronDown, CloudRain, DraftingCompass, LandPlot, Network, RotateCcw, Waves } from "lucide-react";
import { addressParts, changeQuery, download, format, nice } from "@/lib/explorer/display";
import { designLink, districtIdentity, explorerLink, sitesLink } from "@/lib/explorer/street";
import { scenarioLink } from "@/lib/scenarios/types";
import { propertyPath } from "@/lib/property-links";
import { selectedAddress, sitePolygons, useEvidence } from "@/lib/sites/client";
import Feasibility from "./Feasibility";
import { asPolygon, designQuery, designUrl, earlierDrafts, readDraft, storeDraft, type Draft } from "@/lib/design/draft";
import { exampleSketch } from "@/lib/design/example";
import { footprint, roofOutlet, screenProposal, siteFrame, worldGeometry, type XY } from "@/lib/design/geometry";
import { checkSketch } from "@/lib/design/planning";
import { designCells, cellFeatures } from "@/lib/design/cells";
import { communityKeys, firstRecord, flowKeys, flowLayers, insideLine, isCommunity, layers, planningKeys, recordKey, serviceKeys, shadeKeys, type Layer, type Panel } from "@/lib/design/layers";
import { addedCover, prepareGround, prepareSurface, rainReport, runEvent } from "@/lib/design/runoff";
import { groundSection } from "@/lib/design/section";
import { proposalShadow } from "@/lib/design/shadow";
import { crownModels, fitSketch, home, landscape, roofFaces, type Model, type View } from "@/lib/design/scene";
import type { DesignDetail, GroundInput, RecordLine, Setbacks } from "@/lib/design/types";
import { gaugeURL, rainFields } from "@/lib/design/gauge-display";
import { observation, recordedRain, recordParts, type Rainfall } from "@/lib/design/rainfall";
import { GaugeInput } from "./GaugeInput";
import { GroundEditor, groundExample, ProposalPanel, RainPanel } from "./Panels";
import { Services } from "./ServicesPanel";
import { ObservationAction } from "./ObservationAction";
import type { CheckTarget } from "@/lib/design/observations";
import { PlanningPanel } from "./PlanningPanel";
import { noSetbacks, usePlanning } from "./usePlanning";
import DataAccess from "../explorer/DataAccess";
import GroundSection from "./GroundSection";
import SiteViewer from "./SiteViewer";
import styles from "./design.module.css";

const StormView=dynamic(()=>import("./StormView"),{loading:()=> <div className="ex-message"><Loading text="Opening recorded rain…"/></div>});
const closeStorm={rainDate:null,gauge:null,through:null,rainVersion:null,creek:null};
const WaterView=dynamic(()=>import("./WaterView"),{loading:()=> <div className="ex-message"><Loading text="Opening drainage map…"/></div>});

const examples = [
  {id:28374,uuid:"0c468866-98ef-44ed-b2d5-8a5efc4e425b",label:"34 Kipling Avenue · Crossings"},
  {id:29790,uuid:"32db808e-1bd3-454c-a020-8512ee05b6e5",label:"27 Cambridge Road · Hillside"},
  {id:28434,uuid:"75914ea4-2c14-4153-b3d2-a95f299d002a",label:"18 Kipling Avenue · Plan only"},
];
const communityExample = {...districtIdentity(424921909),label:"1 Starboard Close · Community mapping"};
const panels = [
  {id:"services",title:"Services",Icon:Network},
  {id:"planning",title:"Planning",Icon:LandPlot},
  {id:"rain",title:"Rain",Icon:CloudRain},
  {id:"proposal",title:"Proposal",Icon:DraftingCompass},
] as const;

function Examples({panel,community,levels}:{panel:Panel;community:boolean;levels:boolean}) {
  const choices = [...examples,...(community ? [communityExample] : []),...(panel==="services" && levels ? [
    {...districtIdentity(420854224),label:"448A Hull Road · Conflicting fields"},
    {...districtIdentity(50998938),label:"131 Cambridge Road · Ground difference"},
  ] : [])];
  const router = useRouter();
  return <label className={styles.examples}>
    <select value="" aria-label="Site design examples" onChange={e=>{
      const site = choices.find(a=>a.uuid===e.target.value);
      if (site) router.push(designLink(site)+"&tool="+panel);
    }}>
      <option value="" disabled>Examples</option>
      {choices.map(site=><option value={site.uuid} key={site.id}>{site.label}</option>)}
    </select><ChevronDown size={14}/>
  </label>;
}

function Workspace({data}:{data:DesignDetail}) {
  const {assessment,terrain,shade} = data;
  // During a rolling upgrade an older reader can still return provider
  // records without the optional local inventory.
  const utilities = useMemo(()=>({
    ...data.utilities, sources:data.utilities.sources??[], observations:data.utilities.observations??[],
  }),[data.utilities]);
  const {release,site} = assessment;
  const {record,chosen} = selectedAddress(assessment);
  const {street,place} = addressParts(record.name);
  const frame = useMemo(()=>siteFrame(assessment),[assessment]);
  const scene = useMemo(()=>landscape(frame,terrain),[frame,terrain]);
  const surface = useMemo(()=>prepareSurface(frame,terrain),[frame,terrain]);
  const params = useSearchParams();
  const tool = params.get("tool");
  const roof = useEvidence<Model>(scene.grid || tool==="storms" ? propertyPath("model",chosen.uuid) : undefined);
  const trees = useEvidence(propertyPath("layer",chosen.uuid,"trees")+"?limit=100",sitePolygons);
  const roofs = useMemo(()=>roofFaces(scene,roof.data),[scene,roof.data]);
  const crowns = useMemo(()=>crownModels(scene,trees.data??[]),[scene,trees.data]);

  const [draft,setDraft] = useState(()=>readDraft(data,frame));
  const [previous] = useState(()=>earlierDrafts(data,frame));
  const [stored,setStored] = useState(true);
  const [history,setHistory] = useState<Pick<Draft,"points"|"outletPercent">[]>([]);
  const [groundHistory,setGroundHistory] = useState<(GroundInput|undefined)[]>([]);
  const [warning,setWarning] = useState("");
  const [report,setReport] = useState<ReactElement|"loading"|"error">();
  const [fitNote,setFitNote] = useState("");
  const [sketch,setSketch] = useState<XY[]>();
  const [showSection,setSection] = useState(false);
  const [offset,setOffset] = useState(50);
  const [baseline,compare] = useState(false);
  const [panel,setPanel] = useState<Panel>(()=>tool==="storms" ? "rain" : panels.find(p=>p.id===tool)?.id ??
    (draft.ground ? "rain" : draft.points.length ? "proposal" : utilities.available ? "services" : "rain"));
  const map = useRef<HTMLDivElement>(null);
  const requestedCode = params.get("code");
  const focus = requestedCode ? data.planning.controls.findIndex(c=>c.code===requestedCode) : 0;
  const [line,setLine] = useState<string>();
  const [hidden,setHidden] = useState<Layer[]>(["trees","planning","study",...communityKeys]);
  const [nearby,setNearby] = useState(true);
  const [communityRecord,chooseCommunity]=useState<RecordLine>();
  const requestedService=params.get("service");
  const selected=requestedService ? utilities.records.find(r=>recordKey(r)===requestedService) :
    communityRecord??firstRecord(utilities.records);
  const lineLayer=params.get("utilityLayer");
  const [camera,setCamera] = useState(()=>{
    if (panel==="services" && requestedService && selected && lineLayer===selected.layer && insideLine(selected) &&
      (!scene.grid || scene.span>180)) return {...home(scene,"plan"),fitLine:true};
    return home(scene,!scene.grid || panel==="planning" ? "plan" : panel==="services" ? "cut" : "model");
  });
  // A recorded event lives in the link. It must never replace the manual
  // depth in a saved draft, including when other model settings change.
  const reference=params.get("rainRecord");
  const parts=reference && recordParts(reference);
  const series=useEvidence<Rainfall>(parts ? gaugeURL(data.uuid,parts) : undefined);
  const {points,ground,event:manual,sun,setbacks=noSetbacks} = draft;
  const hours=parts ? parts.hours : undefined;
  const {applied,event}=useMemo(()=>{
    const applied=series.data?.snapshot===data.snapshot && hours && reference ?
      observation(series.data,hours,reference) : undefined;
    return {applied,event:applied ? {...manual,rainMm:applied.rainMm} : manual};
  },[manual,reference,hours,series.data,data.snapshot]);
  const planning = panel==="planning";
  const result = usePlanning(frame,data.planning,setbacks,points,planning || !!ground);
  const patchPoints = ground?.points;
  const coverage = useMemo(()=>{
    if (!patchPoints || !result.calculate) return;
    try { return prepareGround(frame,surface,patchPoints,points,result.calculate); }
    catch { return null; }
  },[frame,surface,patchPoints,points,result.calculate]);
  const groundError = !result.calculate && result.error ? "Surface geometry could not load." :
    coverage===null ? "Check the surface outline." : "";
  const patch = useMemo(()=>ground && coverage ? {...coverage,type:ground.type,retentionMm:ground.retentionMm} : undefined,
    [ground,coverage]);
  const {area,envelope,measured} = result;
  const current = data.planning.controls[focus];
  const showArea = planning || (panel==="proposal" && area.changed);
  const mapPlan = showArea ? {
    area, focus:planning?focus:-1, code:current?.code??"", boundaries:planning?data.planning.boundaries:[], line,
  } : undefined;
  const proposal = useMemo(()=>points.length ? screenProposal(frame,utilities,points) : undefined,[frame,utilities,points]);
  const extra = useMemo(()=>surface && points.length ? addedCover(surface,points) : undefined,[points,surface]);
  const shadow = useMemo(()=>proposalShadow(frame,terrain,surface,points,extra,sun,shade),[frame,terrain,surface,points,extra,sun,shade]);
  const existing = useMemo(()=>runEvent(frame,surface,event),[frame,surface,event]);
  const outlet = useMemo(()=>roofOutlet(points,draft.outletPercent),[points,draft.outletPercent]);
  const proposed = useMemo(()=>{
    if (ground && !patch) return;
    if (proposal || patch) return runEvent(frame,surface,event,proposal,extra,outlet,patch);
  },[frame,surface,event,proposal,extra,outlet,ground,patch]);
  const waitingForSurface = !!ground && !patch;
  const rain = {
    ...rainReport(frame,event,existing,proposed,patch),
    recorded:applied && recordedRain(applied,frame,event,waitingForSurface ? undefined : proposal,patch),
  };
  const before = panel==="rain" && baseline;
  const visibleFlow = (before || (!proposal && !ground) ? existing : proposed)?.flow;
  const mappedFlow = useMemo(()=>panel==="rain" ? flowLayers(surface,visibleFlow) : [],[panel,surface,visibleFlow]);
  const editGround = panel==="rain" && !before && (!!ground || !!sketch);
  const contacts = proposal?.contacts.map(recordKey)??[];
  const records = useMemo(()=>{
    if (panel==="rain" || panel==="planning") return [];
    const visible = (r:RecordLine)=>!hidden.includes(r.group as Layer);
    const provider = utilities.records.filter(r=>visible(r) && (nearby || r.relation!=="nearby"));
    return panel==="services" ? [...provider,...utilities.observations.filter(visible)] : provider;
  },[panel,utilities,hidden,nearby]);
  const active = selected && records.includes(selected) ? selected : undefined;
  const source = active && utilities.sources.find(s=>s.available && s.layer===active.layer);
  const checkSite = (target:CheckTarget)=><ObservationAction key={"record" in target ? recordKey(target.record) : "outlet"}
    target={target} data={data} street={street} scene={scene} shadow={shadow} points={points}/>;
  const section = showSection && !sketch && panel==="services" ?
    groundSection(scene,offset,records.filter(r=>!isCommunity(r))) : undefined;
  const disabled: Layer[] = flowKeys.filter(k=>!mappedFlow.includes(k));
  if (!roofs.length) disabled.push("roof");
  if (!crowns.length) disabled.push("trees");
  if (!frame.buildings.length) disabled.push("buildings");
  if (!scene.grid) disabled.push("contours");
  if (!frame.strip.length) disabled.push("street");
  if (!frame.planning.length) disabled.push("planning");
  if (!frame.study.length) disabled.push("study");
  const compareShade = panel==="proposal" && !!shadow.sun.impact && !sketch;
  if (!compareShade) disabled.push(...shadeKeys);
  if (!planning || !current) disabled.push("control");
  if (!showArea || !area.changed) disabled.push("setbacks");
  if (!planning || !data.planning.boundaries.length) disabled.push("parcel");
  if (!showArea || !area.streets.length) disabled.push("streetEdge");
  const quickLayers:Layer[] = planning ? planningKeys.filter(k=>!disabled.includes(k)) :
    [...(compareShade?shadeKeys:[]),...(showArea?["setbacks" as const]:[]),...(utilities.available?serviceKeys:[])];
  const toggle = (key:Layer) => setHidden(old=>old.includes(key)?old.filter(k=>k!==key):[...old,key]);

  function persist(next:Draft) {
    setDraft(next);
    setFitNote("");
    setStored(storeDraft(data,frame,next));
    compare(false);
    setWarning("");
  }
  function copyDraft(previous:Draft) {
    const latest=readDraft(data,frame);
    if (latest.points.length || latest.ground || latest.setbacks || latest.budget) {
      setWarning("A draft already exists for this release. Reload the property to open it.");
      return;
    }
    persist(previous);
    open(previous.points.length ? "proposal" : previous.ground ? "rain" : "planning");
  }
  function configure(next:Setbacks) {
    const changed = next.setbackM || next.streetSetbackM || next.avoidCodes.length;
    persist({...draft,staleSetbacks:undefined,setbacks:changed?next:undefined});
    if (changed) setHidden(old=>old.filter(k=>k!=="setbacks"));
  }
  function highlight(index:number) {
    if (index===focus) toggle("control");
    else {
      changeQuery({code:data.planning.controls[index]?.code??null},true);
      setHidden(old=>old.filter(k=>k!=="control"));
    }
  }
  function pickLine(id?:string) {
    setLine(id);
    if (id) setHidden(old=>old.filter(k=>k!=="parcel"));
  }
  function placeOutlet(outletPercent?:number) {
    persist({...draft,outletPercent});
  }
  function view(mode:View) {
    setCamera(home(scene,scene.grid?mode:"plan"));
  }
  function open(next:Panel) {
    if (next===panel) return;
    setPanel(next);
    changeQuery({tool:next},true);
    setWarning("");
    if (camera.fitLine || (next==="planning" && camera.view==="cut")) view("plan");
    else if (scene.grid && next!=="services" && camera.view==="cut") setCamera({...camera,view:"model"});
  }
  function pick(r:RecordLine,focusLine=false) {
    if (sketch) return;
    open("services");
    if (focusLine || camera.fitLine) setCamera({...home(scene,"plan"),fitLine:insideLine(r)});
    chooseCommunity(isCommunity(r) ? r : undefined);
    changeQuery({service:isCommunity(r) ? null : recordKey(r),tool:"services"},true);
    setHidden(old=>old.filter(key=>key!==r.group));
    if (!isCommunity(r) && r.relation==="nearby") setNearby(true);
  }
  function locate(points?:XY[],record?:RecordLine) {
    const canvas = map.current?.querySelector("canvas");
    if (record && insideLine(record)) setCamera({...home(scene,"plan"),fitLine:true});
    else if (canvas && points) setCamera(fitSketch(scene,canvas.getBoundingClientRect(),points));
    else setCamera(current=>({...current,zoom:1,x:0,y:0,fitLine:false}));
    canvas?.focus({preventScroll:true});
    canvas?.scrollIntoView({block:"center"});
  }
  function changeGround(next?:GroundInput,undo=false) {
    if (next?.points!==ground?.points) {
      setGroundHistory(old=>undo ? old.slice(0,-1) : [...old.slice(-19),ground]);
    }
    persist({...draft,ground:next});
    setSketch(undefined);
  }
  function editArea(draw=false,focus=false) {
    compare(false);
    view("plan");
    if (draw) onSketch([]);
    locate(focus ? ground?.points : undefined);
  }
  function tryArea() {
    const next = exampleSketch(frame,utilities,true,points);
    if (!next) { setWarning("No open 6 × 4 m area found. Draw a smaller area."); return; }
    changeGround(groundExample(next));
    editArea();
  }
  function validate(next:XY[]) {
    try { footprint(frame,asPolygon(frame,next),editGround ? "surface" : "footprint"); return ""; }
    catch (error) { return error instanceof Error ? error.message : "Check the outline."; }
  }
  function finishArea(next:XY[]) {
    const issue = validate(next);
    if (issue || next.length<3) { setWarning(issue || "Mark three or more corners."); return; }
    changeGround(ground ? {...ground,points:next} : groundExample(next));
  }
  function save(next:XY[],action:"edit"|"new"|"undo"="edit") {
    const issue = validate(next);
    if (issue) { setWarning(issue); return; }
    const previous = {points,outletPercent:draft.outletPercent};
    const outletPercent = action==="undo" ? history.at(-1)?.outletPercent :
      action==="new" || !next.length ? undefined : draft.outletPercent;
    setHistory(old=>action==="undo" ? old.slice(0,-1) : [...old.slice(-19),previous]);
    persist({...draft,points:next,outletPercent});
    setSketch(undefined);
    if (!planning) open("proposal");
  }
  function moveInside() {
    if (!result.fit || !points.length || !area.changed) return;
    try {
      const next = result.fit(area.remaining,points);
      if (!next || validate(next) || (checkSketch(frame,data.planning,area,next).envelope.proposalOutsideM2??1)>1e-6) {
        setFitNote("No fit found in this orientation. The sketch is unchanged.");
        return;
      }
      const distance = Math.hypot(points[0][0]-next[0][0],points[0][1]-next[0][1]);
      save(next);
      view("plan");
      setFitNote("Moved "+format(distance,"m",2)+" without resizing. Check buildings and services in Proposal.");
    } catch { setFitNote("Could not check the new position. Your sketch is unchanged."); }
  }
  const undo = history.length ? ()=>save(history[history.length-1].points,"undo") : undefined;
  function example(alternate = false) {
    const next = (ground && exampleSketch(frame,utilities,alternate,ground.points)) ?? exampleSketch(frame,utilities,alternate);
    if (!next) { setWarning("No example fits. Draw a smaller footprint."); return; }
    save(next,"new");
    view("plan");
  }
  function onSketch(next?: XY[]) {
    setSketch(next);
    setWarning("");
  }
  function start() {
    view("plan");
    if (!planning) open("proposal");
    onSketch([]);
  }
  function queryFor(ref?:string) {
    return designQuery(data.snapshot,draft,asPolygon(frame,points),data.planning.version,
      ground && asPolygon(frame,ground.points),ref);
  }
  const query=queryFor(applied?.rainRecord);
  function browseRain() {
    changeQuery({tool:"storms",...closeStorm,...(applied && {rainDate:applied.data.date,gauge:applied.data.gauge,
      through:String(applied.hours),rainVersion:applied.data.version})});
    window.scrollTo(0,0);
  }
  function applyReading(ref?:string) {
    setPanel("rain");
    view("model");
    compare(false);
    setWarning("");
    changeQuery({...closeStorm,tool:"rain",rainRecord:ref??null},true);
    window.scrollTo(0,0);
  }
  function exportCells() {
    if (!surface || waitingForSurface || sketch) return;
    const cells = designCells(release,surface,existing,proposed,shadow,extra);
    const collection = cellFeatures(cells,data.sitePfi,query,rain.recorded);
    download(JSON.stringify(collection),"addr-"+data.sitePfi+"-cells.geojson","application/geo+json");
  }
  function sketchGeoJSON() {
    if (!ground && !proposal) return;
    const geometry = proposal && worldGeometry(frame,[[points]]);
    const properties = {uuid:data.uuid,sitePfi:data.sitePfi,snapshot:data.snapshot,planningVersion:data.planning.version,
      credit:data.assessment.release.credit,planningCredit:data.planning.credit||undefined,
      ...(measured && {...setbacks,remainingM2:envelope.remainingM2,proposalOutsideM2:envelope.proposalOutsideM2,
        repairedSourceIds:[...new Set(data.planning.controls.filter(c=>setbacks.avoidCodes.includes(c.code))
          .flatMap(c=>c.repairedSourceIds??[]))],
        nearestEdgeM:envelope.nearestEdgeM,nearestStreetM:envelope.nearestStreetM}),
      ...sun,...event,...rainFields(rain.recorded),outletPercent:draft.outletPercent,releasedL:rain.outlet?.releasedL,
      areaM2:proposal?.areaM2,newCoverM2:proposal?.newCoverM2,shadowM2:shadow.sun.shadowM2,
      addedShadeM2:shadow.sun.impact?.addedM2,shadeOverlapM2:shadow.sun.impact?.overlapM2,
      treeOnlyOverlapM2:shadow.sun.impact?.treeM2,runoffChangeL:rain.changeL,
      description:"User sketch for local comparison. Distances and exclusions are assumptions. Remaining area includes existing buildings."};
    const feature = {type:"Feature",geometry,properties};
    if (ground && coverage && rain.surface) {
      const {appliedM2,excludedM2,retainedL,excessL,changeL,capacityL,drawnM2} = rain.surface;
      const settings = {
        ...properties, surfaceType:ground.type, surfaceRetentionMm:ground.retentionMm,
        drawnM2,appliedM2,excludedM2,retainedL,excessL,capacityL,surfaceChangeL:changeL,
      };
      const exposed = worldGeometry(frame,coverage.shapes);
      const features = [
        ...(geometry ? [{type:"Feature",geometry,properties:{...settings,kind:"roof"}}] : []),
        {type:"Feature",properties:{...settings,kind:"surface"},geometry:worldGeometry(frame,[[ground.points]])},
        ...(exposed ? [{type:"Feature",properties:{...settings,kind:"openGround"},geometry:exposed}] : []),
      ];
      return {type:"FeatureCollection",features};
    }
    return feature;
  }
  function exportSketch() {
    download(JSON.stringify(sketchGeoJSON(),null,2),"addr-"+data.sitePfi+"-sketch.geojson","application/geo+json");
  }
  async function previewReport() {
    setReport("loading");
    try {
      const {siteReport} = await import("./SiteReport");
      setReport(await siteReport({
        data, street, place, query, envelope, scene, shadow, points, surface, rain, proposal,
        existing:existing?.flow, proposed:proposed?.flow, outlet:outlet?.point,
        ground:ground && coverage ? {...ground,shapes:coverage.shapes} : undefined,
        sketch:sketchGeoJSON(), stale:draft.staleSetbacks,
      },()=>setReport(undefined)));
    } catch { setReport("error"); }
  }

  if (tool==="storms" && !sketch) return <StormView data={data} frame={frame} event={manual} roof={roof.data}
    proposal={proposal} patch={patch} waiting={waitingForSurface} queryFor={queryFor}
    close={()=>{ changeQuery({tool:panel,...closeStorm},true); window.scrollTo(0,0); }}
    apply={applyReading}/>;
  if ((tool==="water" || tool==="hydro") && !sketch) return <WaterView data={data} frame={frame} browseRain={browseRain}
    close={()=>changeQuery({tool:panel},true)}/>;
  if (reference!==null && !applied) {
    if (series.pending) return <div className="ex-busy" role="status">Checking the selected rainfall…<section/></div>;
    return <section className="ex-message" role="alert">
      <h2>Recorded rain unavailable</h2>
      <p>{series.error || "This reading does not match the current records. Your draft is unchanged."}</p>
      <div className={styles.row}>
        {series.error && <button onClick={series.retry}><RotateCcw size={15}/>Retry</button>}
        <button onClick={browseRain}>Choose another reading</button>
        <button onClick={()=>applyReading()}>Use manual rain</button>
      </div>
    </section>;
  }

  return <section className={styles.design}>
    <header className={styles.heading}>
      <div>
        <Link href={explorerLink(chosen)}><ArrowLeft size={14}/>Property</Link>
        <h1>{street}</h1>
        <p>{place} · {format(site.lotM2,"m²",0)}{site.gradePercent!=null && " · "+format(site.gradePercent,"%",2)+" grade"}</p>
      </div>
      <div className={styles.row}>
        <Examples panel={panel} levels={utilities.available && utilities.sources.some(s=>s.layer==="yvw_sewer_pipes" && s.available)} community={utilities.sources.some(s=>s.community && s.available)}/>
        {utilities.available && <button disabled={!!sketch || report==="loading"}
          onClick={()=>changeQuery({tool:"water"},true)}><Waves size={16} aria-hidden/>Drainage map</button>}
        {data.hydroVersion && <button disabled={!!sketch || report==="loading"}
          onClick={()=>changeQuery({tool:"hydro"},true)}><Waves size={16} aria-hidden/>Vicmap Hydro</button>}
        {panel==="rain" && !sketch && site.gradePercent!=null &&
          <Link href={explorerLink(chosen,"elevation")+"&runoff=1"}>Surrounding runoff <ArrowUpRight size={14}/></Link>}
        {(ground || proposal) && <button disabled={waitingForSurface || !!sketch} onClick={exportSketch}>Export sketch</button>}
        {(panel==="rain" || panel==="proposal") && surface && <button onClick={exportCells}
          disabled={waitingForSurface || !!sketch} title="GeoJSON of runoff and available proposal shade by cell">Export cells</button>}
        <button disabled={waitingForSurface || !measured || !!sketch || report==="loading"}
          aria-busy={report==="loading"} onClick={previewReport} aria-haspopup="dialog">Report</button>
      </div>
    </header>
    {!!previous.length && !proposal && !ground && !draft.setbacks && !sketch && !history.length && !groundHistory.length &&
      <details className={styles.recover} data-earlier-drafts="">
        <summary>Drafts from earlier map releases ({previous.length})</summary>
        <p>Copy a draft for this address to recalculate it on the current map. Only inputs that still fit are listed.
          The original stays in this browser.</p>
        {previous.map(({release,draft:old})=><div key={release} className={styles.row}>
          <span>Release {release.slice(0,8)} · {[old.points.length ? "Building" : "", old.ground?.type,
            old.setbacks ? "setbacks" : "", old.staleSetbacks ? "check planning again" : ""].filter(Boolean).join(" · ")}</span>
          <button type="button" onClick={()=>copyDraft(old)}>Copy draft</button>
        </div>)}
      </details>}
    {report==="error" ? <p role="alert">The report could not load. Your design is unchanged. Choose Report to retry.</p>
      : report!=="loading" && report}
    <div className={styles.workspace}>
      <div ref={map} className={showSection && panel==="services" ? styles.extended : styles.left} data-planning={planning}>
        <SiteViewer scene={scene} camera={camera} onCamera={setCamera} sketch={sketch} onSketch={onSketch}
          roofStatus={roof.pending ? "Loading roof geometry…" : roofs.length ? "" : frame.buildings.length ?
            "Roof unavailable · Footprint only" : site.footprintM2==null ? "Building outline unavailable" : "No mapped buildings"}
          transect={section?.line} hasServices={utilities.available && panel!=="rain" && !planning} planning={mapPlan}
          onError={setWarning} warning={warning} onStart={start} onSave={editGround ? finishArea : next=>save(next,sketch?"new":"edit")} onExample={()=>example()}
          validate={validate} disabled={disabled} panel={panel} records={records}
          nearby={nearby} onNearby={()=>setNearby(!nearby)} selected={active && panel==="services" ? recordKey(active) : undefined}
          onPick={pick} hidden={hidden} onLayer={toggle} roofs={roofs} crowns={crowns}
          footprint={before ? [] : points} height={sun.heightM} shadow={shadow} surface={surface}
          ground={editGround ? {points:ground?.points??[],shapes:coverage?.shapes??[],type:ground?.type??"paving"} : undefined}
          flow={visibleFlow} contacts={contacts} onOutlet={placeOutlet}
          showProposal={before ? ()=>compare(false) : undefined}
          outlet={panel==="rain" && !sketch && !before && rain.outlet ? outlet?.point : undefined}/>
        {panel==="rain" ? <div className={styles.legend}>
          {editGround && ground && <span><i style={{background:"#007c69"}}/>{ground.type==="garden"?"Rain garden":"Permeable paving"}</span>}
          {[...mappedFlow,...(roofs.length ? ["roof" as const] : [])].map(key=>
            <button key={key} aria-pressed={!hidden.includes(key)} onClick={()=>toggle(key)}>
              <i style={{background:layers[key].colour}}/>{layers[key].label}
            </button>)}
          {!before && rain.outlet && <span><i style={{background:"#073e60"}}/>Roof outlet</span>}
        </div> : <div className={styles.legend}>
          {quickLayers.map(key=><button key={key} aria-pressed={!hidden.includes(key)}
            onClick={()=>toggle(key)}><i style={{background:layers[key].colour}}/>{key==="control"?current?.code:layers[key].label}</button>)}
          {proposal && <span><i style={{background:"#d6893d"}}/>Proposal</span>}
        </div>}
        {scene.grid && panel==="services" && <GroundSection section={section} offset={offset} open={showSection}
          toggle={()=>setSection(!showSection)} change={setOffset} pick={pick}/>}
      </div>
      <aside className={styles.inspector}>
        <div role="group" aria-label="Design tools" className={styles.tabs}>
          {panels.map(({id,title,Icon})=><button disabled={!!sketch && panel!==id} key={id} aria-pressed={panel===id}
            onClick={()=>open(id)}><Icon size={16} aria-hidden/>{title}</button>)}
        </div>
        {panel==="services" ? <Services utilities={utilities} hidden={hidden} selected={active}
          lineLayer={lineLayer} missingSelection={!!requestedService && !selected}
          pick={pick} toggle={toggle} locate={()=>locate(undefined,active)}
          check={active && source && !!active.paths.length && checkSite({record:active,source})}/> :
          planning ? <PlanningPanel data={data} result={result} settings={setbacks} focus={focus} line={line} stale={draft.staleSetbacks}
            highlight={!hidden.includes("control")} choose={highlight} change={configure} pickLine={pickLine}
            move={moveInside} fitNote={fitNote} undo={undo} drawing={!!sketch} proposal={proposal} review={()=>open("proposal")}/> :
          panel==="rain" ? <RainPanel rain={rain} proposal={proposal} baseline={baseline} compare={compare} onOutlet={placeOutlet}
            drawing={!!sketch} waitingForSurface={waitingForSurface}
            outletCheck={outlet && checkSite({outlet:outlet.point})}
            gauges={<GaugeInput drawing={!!sketch} data={applied?.data} hours={applied?.hours} browse={browseRain}
              change={ref=>changeQuery({rainRecord:ref??null},true)}/>}
            change={next=>persist({...draft,event:{...next,rainMm:applied ? manual.rainMm : next.rainMm}})}>
            <GroundEditor ground={ground} result={rain.surface} issue={groundError} retry={result.retry}
              onChange={changeGround} onDraw={()=>editArea(true)} onExample={tryArea} onEdit={()=>editArea(false,true)}
              undo={groundHistory.length ? ()=>changeGround(groundHistory.at(-1),true) : undefined}
              drawing={!!sketch} baseline={baseline}/>
          </RainPanel> :
          <ProposalPanel proposal={proposal} utilities={utilities} rain={rain} pick={pick}
            onDraw={start} onTry={()=>example()} onMove={()=>example(true)} onRain={()=>open("rain")} onEdit={()=>view("plan")}
            onUndo={undo} onClear={()=>save([])}
            sun={shadow.sun} shadeIssue={shade?.unavailable} canShowHeight={!!scene.grid} onSun={sun=>persist({...draft,sun})} drawing={!!sketch}/>}
      </aside>
    </div>

    <div className={styles.summary} aria-live="polite">
      <span>{draft.staleSetbacks && "Check Planning to reapply your setback settings. "}
        {(proposal || ground || draft.setbacks) && (stored?"Draft saved in this browser. ":"Draft is in memory only. ")}
        {scene.grid ? "Ground estimated from historical contours. " : "Ground routing unavailable. "}
        {utilityNotice(panel,utilities.available)}</span>
      <Link href={sitesLink(record.uuid,"flood")}>Mapped flood layers <ArrowUpRight size={14}/></Link>
    </div>
    <Feasibility proposal={proposal} envelope={envelope} budget={draft.budget} stored={stored}
      stale={!!draft.staleSetbacks || !measured} setBudget={budget=>persist({...draft,budget})}/>
    <details className={styles.sources}>
      <summary>Sources and model assumptions</summary>
      <div>
        <div><h3>Site evidence</h3>
          <p>PFI {record.id} · District release {release.version}</p>
          <p>{site.footprintM2==null ? "Building coverage is unknown." :
            "Rain uses the "+format(site.footprintM2,"m²",1)+" mapped building footprint."}
            {roof.data && " The separate "+format(roof.data.measurements.planM2,"m²",1)+" estimated roof is shown for context."}</p>
          {roof.error && <p>Roof mesh unavailable. <button onClick={roof.retry}>Retry</button></p>}
          {trees.error && <p>Tree scan unavailable. <button onClick={trees.retry}>Retry</button></p>}
          {scene.grid && <p>Grid spacing {scene.grid.step} m · Contour interval {scene.interval} m. Crown shapes and heights are estimates.</p>}
          {surface && <p>Export cells in Rain or Proposal saves {surface.cells.length.toLocaleString("en-AU")} GeoJSON points.
            Each centre represents the portion of that cell inside the lot. Edge centres can fall outside.</p>}
          {rain.recorded && <p>Recorded rain · {rain.recorded.name} · {rain.recorded.gauge}.{" "}
            <a href={rain.recorded.source}>{rain.recorded.credit}</a> · <a href={rain.recorded.licence}>CC BY 4.0</a>.
            Hourly totals are calculated from interval observations.</p>}
          <p>{utilities.retrieved && "Retrieved "+utilities.retrieved+". "}{utilities.note}</p>
          {utilities.available && <>
            <p>{utilities.sewerBasin && nice(utilities.sewerBasin)+" sewer basin. "}{utilities.electricityArea && nice(utilities.electricityArea)+" electricity area."}</p>
            <p>Vicmap © State of Victoria · Yarra Valley Water · Melbourne Water · Geoscience Australia. Local inspection only.</p>
          </>}
        </div>
        <div><h3>Model limits</h3>
          {data.notes.map(note=><p key={note}>{note}</p>)}
          {shade?.unavailable ? <p>{shade.unavailable}</p> : shade?.evidence && <>
            <p>Shade uses {shade.evidence.roofs} roofs and {shade.evidence.crowns} crowns on the surrounding grid.
              Hiding an object changes only the view.</p>
            {shade.evidence.warnings.map((w,i)=><p key={i}>{w}</p>)}
          </>}
          <div className={styles.row}>
            <Link href={scenarioLink(chosen,"heat")}>Sun and shade <ArrowUpRight size={14}/></Link>
          </div>
        </div>
      </div>
    </details>
    <DataAccess uuid={data.uuid} roofUuid={chosen.uuid} design={query}/>
  </section>;
}

function utilityNotice(panel:Panel,available:boolean) {
  if (panel==="planning") return "Sketch distances use the mapped site outline. Verify current controls and legal boundaries.";
  if (panel==="rain") return "Arrows follow the ground, including beneath buildings. They do not predict flood depth.";
  return available ? "Routes can be offset. Verify on site." : "Service coverage is unknown.";
}

export default function DesignView({addressKey}:{addressKey:string}) {
  const params=useSearchParams();
  // Direct links need a single request. Keep the workspace and unsaved
  // edits mounted when opening or closing the map within this address.
  const [water]=useState(()=>params.get("tool")==="water");
  const result = useEvidence<DesignDetail>(designUrl(addressKey)+(water ? "&waterContext=map" : ""));
  if (result.data) return <Workspace key={result.data.uuid+result.data.snapshot} data={result.data}/>;
  if (result.error) return <section className="ex-message" role="alert">
    <h2>Site design unavailable</h2><p>{result.error}</p>
    <div className={styles.row}><button onClick={result.retry}><RotateCcw size={15}/>Retry</button>
      <Link href={designLink(examples[0])}>Open 34 Kipling Avenue</Link></div>
  </section>;
  return <div className="ex-busy" role="status"><h1>Reading site evidence…</h1><div/><section/></div>;
}
