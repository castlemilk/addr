"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Box, Check, ChevronDown, Download, Focus, Map, Minus, Mountain, Pause, Play, Plus, RotateCcw, RotateCw, ScanLine, X } from "lucide-react";
import { isDistrictAddress } from "@/lib/explorer/street";
import { loadAddressRoofs } from "@/lib/address-roofs";
import { addressLabel, readAddress } from "@/lib/location-lookup";
import { siteMeshes, siteObjects, siteSurvey } from "@/lib/map-estimates/site";
import { DEFAULT_DISPLAY, type LayerDisplay, type MapKind, type Neighbourhood } from "@/lib/map-estimates/types";
import { CLASS_NAMES } from "@/lib/scene-types";
import { TreeHeights } from "./property/TreeHeights";
import { RELIEF_COLOURS, type Deep3DBuildingData, type Deep3DModelOutput } from "@/lib/deep-3d-model";
import type { SatelliteVintage } from "@/lib/google-maps-style";
import { downhill, ELEVATION_SOURCE } from "@/lib/elevation";
import { DEFAULT_RELIEF, DEFAULT_SUN, GRID_SIZE, studioFrame, type Site } from "@/lib/studio-site";
import { buildingSurface, planArea, previewBuilding, replacementTest } from "@/lib/roof-surface";
import { aerialName, propertyRoof } from "@/lib/property-roof";
import { createViewport, type RenderMode } from "./studio/viewport";
import type { ModelSelection } from "./studio/exportModel";
import { useSurface } from "./studio/useSurface";
import { daylightFonts } from "@/lib/daylight-fonts";
import "./studio/studio.css";

type Viewport = ReturnType<typeof createViewport>;
type Preview = Pick<Deep3DBuildingData, "roofType" | "eaveHeight" | "ridgeHeight">;
type MapContext = { neighbourhood?: Neighbourhood | null; mapDisplay?: LayerDisplay };
type StudioProps = MapContext & { site: Site | null; initialVintage: SatelliteVintage; onClose: () => void };

const ramp = `linear-gradient(90deg, ${RELIEF_COLOURS.map(rgb => `rgb(${rgb.join(" ")})`).join(", ")})`;
const MODES: { id: RenderMode; name: string }[] = [
  { id: "textured", name: "Aerial" }, { id: "clay", name: "Clay" }, { id: "wireframe", name: "Wireframe" },
  { id: "hybrid", name: "Overlay" }, { id: "heatmap", name: "Relief" },
];

export default function Deep3DStudio({ site, initialVintage, onClose, neighbourhood, mapDisplay }: StudioProps) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [activeView, setActiveView] = useState<Viewport | null>(null);
  const [samples, setSamples] = useState<Site[]>([]);
  const [sample, setSample] = useState("");
  const current = samples.find(s => s.title === sample) ?? site;
  useEffect(() => {
    const element = dialog.current!;
    element.showModal();
    return () => element.close();
  }, []);
  useEffect(() => {
    const request = new AbortController();
    void loadAddressRoofs().then(async records => {
      if (request.signal.aborted) return;
      const examples: Site[] = [];
      for (const id of [29790, 25138, 30286, 30296]) {
        const record = records.find(r => r.address_id === id);
        if (record?.full_address === site?.title || request.signal.aborted) continue;
        const example = await readAddress(id, undefined, request.signal).catch(() => null);
        if (!example || example.address.full_address === site?.title) continue;
        const { address, mapping } = example;
        const match = propertyRoof(address, records, mapping?.aerialRoof, mapping?.outlines);
        if (match) examples.push({ lat: address.lat, lon: address.lon, title: address.full_address,
          ...match, outlines: mapping?.outlines });
      }
      if (!request.signal.aborted) setSamples(examples);
    });
    return () => request.abort();
  }, [site]);

  return <dialog ref={dialog} className={`studio ${daylightFonts}`} aria-labelledby="studio-title" onCancel={event => {
    event.preventDefault();
    onClose();
  }}>
    <header className="studio-header">
            <div>
        <span>3D Studio</span>
        <h2 id="studio-title" title={current?.title}>{current ? addressLabel(current.title) : "Opening the site…"}</h2>
      </div>
      {!!samples.length && <select aria-label="Studio property" value={sample} onChange={event => setSample(event.target.value)}>
        <option value="">Selected property</option>
        <optgroup label="Example properties">
          {samples.map(s => <option key={s.title} value={s.title}>{s.title.split(",")[0]}</option>)}
        </optgroup>
      </select>}
      <button type="button" className="studio-download" title="Download 3D Snapshot" aria-label="Download 3D snapshot"
        disabled={!activeView} onClick={() => activeView?.snapshot()}>
        <Download size={17} /><span>Snapshot</span>
      </button>
      <button className="studio-close" title="Close Deep 3D Studio" aria-label="Close Deep 3D Studio" onClick={onClose}><X size={21} /></button>
    </header>
    {current ? <SiteView key={current.title + "/" + current.lat + "/" + current.lon}
      site={current} initialVintage={initialVintage} onViewport={setActiveView}
      neighbourhood={current === site ? neighbourhood : null} mapDisplay={mapDisplay} />
      : <p className="studio-wait" role="status">Looking for a matching building footprint…</p>}
  </dialog>;
}

function SiteView({ site: selected, initialVintage, onViewport, neighbourhood, mapDisplay = DEFAULT_DISPLAY }: MapContext & {
  site: Site; initialVintage: SatelliteVintage; onViewport: (value: Viewport | null) => void;
}) {
  const viewport = useRef<Viewport | null>(null);
  const [useOutline, setUseOutline] = useState(!!selected.aerial && selected.building === selected.aerial.building);
  const site = useMemo(() => {
    const { aerial, correction } = selected;
    if (!aerial || !correction) return selected;
    return { ...selected, building: useOutline ? aerial.building : correction,
      source: useOutline ? aerialName(aerial) : "Saved correction" };
  }, [selected, useOutline]);
  const [plan, setPlan] = useState(!!selected.inspectPhoto);
  const [trace, setTrace] = useState(true);
  const [projectPhoto, setProjectPhoto] = useState(true);
  const [failed, setFailed] = useState(false);
  const [mode, setMode] = useState<RenderMode>("textured");
  const [orbit, setOrbit] = useState(false);
  const [showBuilding, setShowBuilding] = useState(true);
  const [showParcel, setShowParcel] = useState(true);
  const [contours, setContours] = useState(true);
  const [showCrowns, setShowCrowns] = useState(site.showCrowns ?? false);
  const [layers, setLayers] = useState<LayerDisplay>(() => ({
    ...mapDisplay, kinds: mapDisplay.kinds.filter(kind => kind === "tree_survey" || (kind === "tree" && selected.showCrowns)),
    texture: false, fadeForeground: false,
  }));
  const [sun, setSun] = useState(DEFAULT_SUN);
  const [edges, setEdges] = useState(true);
  const [vegetation, setVegetation] = useState(false);
  const [terrainMode, setTerrainMode] = useState<"ground"|"depth"|"flat">(site.elevation ? "ground" : "flat");
  const depth=terrainMode==="depth";
  const mapped=terrainMode==="ground";
  const [gain, setGain] = useState(1);
  const [vintage, setVintage] = useState<SatelliteVintage | "source">(site.aerial ? "source" : initialVintage);
  const [expanded, setExpanded] = useState(false);
  const [preview, setPreview] = useState<Preview | null>(null);
  const frame = useMemo(() => studioFrame(site), [site]);
  const separate = useMemo(() => {
    const [other, ...holes] = frame.comparison;
    const building = site.building;
    return !!(other && building && !replacementTest(building.ringMeters, building.holesMeters ?? [])(other, holes));
  }, [frame, site.building]);
  const [compare, setCompare] = useState(separate);
  const bld = useMemo(() => site.building && preview
    ? previewBuilding(site.building, preview) : site.building, [site, preview]);
  const { aerial, loading, missing, partial, relief, ground, waitingForGround, groundUnavailable, waitingForDepth, depthUnavailable, retryImage, retryGround } =
    useSurface(frame, vintage, depth, vegetation,mapped ? site.elevation?.version : undefined,bld?.eaveHeight);
  const drop = 1 + (relief?.metrics.groundReliefMeters ?? 0);
  const sections = useMemo(() => bld ? buildingSurface(bld, drop) : null, [bld, drop]);
  const objects = useMemo(() => siteObjects(frame, site.outlines, neighbourhood), [frame, site.outlines, neighbourhood]);
  const survey = useMemo(() => siteSurvey(frame,neighbourhood), [frame,neighbourhood]);
  const models = useMemo(() => siteMeshes(frame, objects, bld, sections,ground,survey), [frame, objects, bld, sections,ground,survey]);
  const kinds = (Object.keys(models?.counts ?? {}) as MapKind[]).sort((a,b) =>
    Number(b === "tree") - Number(a === "tree") || a.localeCompare(b));
  const showing = !depth && !vegetation && kinds.some(kind => layers.kinds.includes(kind));
  const massing = useOutline && !preview && !bld?.rooflineParts?.length;
  const otherName = useOutline ? "saved correction" : "aerial outline";
  const difference = sections && frame.comparison.length
    ? sections.measurements.plan - planArea(frame.comparison[0], frame.comparison.slice(1)) : 0;

  const attach = useCallback((canvas: HTMLCanvasElement | null) => {
    if (!canvas) return;
    let view: Viewport;
    try {
      view = createViewport(canvas, frame, site.building?.ridgeHeight ?? 0);
    } catch {
      setFailed(true);
      return;
    }
    viewport.current = view;
    onViewport(view);
    return () => {
      view.dispose();
      viewport.current = null;
      onViewport(null);
    };
  }, [frame, site, onViewport]);

  useEffect(() => {
    viewport.current?.update(bld, { aerial, relief, sections }, gain * DEFAULT_RELIEF);
  }, [bld, aerial, relief, sections, gain, frame]);
  useEffect(() => {
    viewport.current?.display({ mode, building: showBuilding, parcel: showParcel, crowns: showCrowns, edges, orbit, plan, trace, compare, projectPhoto, contours });
  }, [mode, showBuilding, showParcel, showCrowns, edges, orbit, plan, trace, compare, projectPhoto, contours, frame]);
  useEffect(() => {
    viewport.current?.light(sun);
  }, [sun, frame]);
  useEffect(() => {
    viewport.current?.siteLayers(models, showing ? layers : { ...layers, kinds: [] });
  }, [frame, models, layers, showing]);

  const slope=ground && site.elevation?.bearing;
  function view(overhead: boolean, bearing?:number) {
    setOrbit(false);
    viewport.current?.reset(overhead,bearing);
  }
  const crownOutlines = !!frame.crowns.length && <>
    <label><input type="checkbox" checked={showCrowns} onChange={event => setShowCrowns(event.target.checked)} />Tree crown outlines</label>
    {showCrowns && <p>Green lines show crowns that overlap the lot. Some trees may be rooted outside it.</p>}
  </>;
  const sitePanel = !plan && !!kinds.length && <section className="studio-site-layers" aria-label="Site estimates">
    <h3>3D site layers</h3>
    {kinds.map(kind => {
      const name = kind === "tree_survey" ? "Historical tree heights" : kind === "roof_fixture" ? "Possible roof fixtures" : kind === "vegetation" ? "Low vegetation" : CLASS_NAMES[kind];
      const checked = layers.kinds.includes(kind);
      return <label key={kind}>
        <input type="checkbox" aria-label={name} disabled={depth || vegetation} checked={checked}
          onChange={() => setLayers({ ...layers, kinds: checked ? layers.kinds.filter(k => k !== kind) : [...layers.kinds, kind] })}/>
        {name}<span>{models?.counts[kind]}</span>
      </label>;
    })}
    {crownOutlines}
    {vegetation || depth ? <p>Turn off vegetation relief and surface depth to see these models.</p> : <>
      <p>Estimates from the map, not measured on site. The GLB includes only the building.</p>
      {layers.kinds.includes("tree") && !!models?.counts.tree && <>
        <label><input type="checkbox" checked={layers.treePhotos} disabled={!aerial || (mode !== "textured" && mode !== "hybrid")}
          onChange={event => setLayers({ ...layers, treePhotos: event.target.checked })}/>Project photo onto crowns</label>
        <Slider title="Crown opacity" value={layers.canopyOpacity} min={15} max={100} step={1} unit="%"
          set={canopyOpacity => setLayers({ ...layers, canopyOpacity })}/>
      </>}
      <TreeHeights matched={layers.kinds.includes("tree") ? objects.filter(o => o.vicmap).length : 0}
        markers={layers.kinds.includes("tree_survey") && !!models?.counts.tree_survey}
        checked={layers.historicalHeights} onChange={historicalHeights => setLayers({ ...layers, historicalHeights })}/>
    </>}
  </section>;
  const summary = sections ? `${format(sections.measurements.plan)} m² footprint · ${massing ? "Outline only" : format(sections.measurements.peak) + " m high"}` : "Imagery and site details";
  const attribution = vintage === "source" ? frame.photo?.provider : vintage.startsWith("esri") ? "esri" : vintage.startsWith("apple") ? "apple" : "google";
  return <div className="studio-layout" data-expanded={expanded}>
    <div className="studio-view" data-daylight="night" data-compare={plan} data-ground={ground ? "mapped" : depth ? "depth" : "level"} aria-busy={!failed && (loading || waitingForDepth || waitingForGround)}>
      <canvas ref={attach} aria-label={plan ? "Roof outline on the overhead photograph. Drag to pan or scroll to zoom."
        : "3D property model. Drag to orbit, right-drag to pan or scroll to zoom."} />
      {failed ? <div className="studio-failure" role="alert">The 3D view needs WebGL. Check hardware acceleration or return to the property map.</div>
        : <>
          {bld && <div className="studio-switch" role="group" aria-label="Inspect roof alignment">
            <button aria-pressed={!plan} onClick={() => setPlan(false)}><Box size={16}/>3D model</button>
            <button aria-pressed={plan} onClick={() => { setOrbit(false); setPlan(true); }}><ScanLine size={16}/>Photo check</button>
          </div>}
          <div className="studio-status" role="status">
            {site.notice && <span>{site.notice}</span>}
            {preview && <span>Local preview. The saved roof is unchanged.</span>}
            {loading && <span>Loading aerial imagery…</span>}
            {(missing || partial) && <span>{partial ? "Some imagery tiles are missing." : "Aerial imagery is unavailable."}
              <button onClick={retryImage}>Retry</button></span>}
            {!plan && waitingForGround && <span>Loading ground elevation…</span>}
            {!plan && groundUnavailable && <span>Incomplete terrain. Showing level ground.
              <button onClick={retryGround}>Retry</button></span>}
            {waitingForDepth && <span>Estimating surface relief…</span>}
            {depthUnavailable && <span>Depth is unavailable for this site.</span>}
          </div>
          {!plan && ground && site.elevation && <div className="studio-key studio-terrain">
            <Mountain size={16} aria-hidden/>
            {site.elevation.grade.toFixed(1)}% slope{downhill(site.elevation.bearing) && " down "+downhill(site.elevation.bearing)}
            {gain!==1 && " · "+gain+"× vertical"}
          </div>}
          {plan && trace && <div className="studio-key">
            <span>{compare ? useOutline ? "Aerial" : "Saved" : "Outline"}</span>
            {!massing && <span className="studio-folds">Roof edges</span>}
            {compare && <span className="studio-other">{useOutline ? "Saved" : "Aerial"}</span>}
          </div>}
          <div className="studio-camera" role="group" aria-label="Camera controls">
            <button aria-label="Zoom out" title="Zoom out" onClick={() => viewport.current?.move(0, 1.22)}><Minus size={17}/></button>
            <button aria-label="Zoom in" title="Zoom in" onClick={() => viewport.current?.move(0, .82)}><Plus size={17}/></button>
            {plan ? <>
              <button className="studio-trace" aria-pressed={trace} onClick={() => setTrace(!trace)}>{trace ? "Hide lines" : "Show lines"}</button>
              <button aria-label="Reset photo" title="Reset photo" onClick={() => viewport.current?.resetPlan()}><Focus size={17}/><span>Reset</span></button>
            </> : <>
            <button aria-label="Rotate left" title="Orbit 45° counter-clockwise" onClick={() => viewport.current?.move(Math.PI / 4)}><RotateCcw size={17}/></button>
            <button aria-label="Rotate right" title="Orbit 45° clockwise" onClick={() => viewport.current?.move(-Math.PI / 4)}><RotateCw size={17}/></button>
            <button aria-label="Auto-orbit" aria-pressed={orbit} title="Auto-orbit" onClick={() => setOrbit(!orbit)}>
              {orbit ? <Pause size={17}/> : <Play size={17}/>}<span>Orbit</span>
            </button>
            {slope!=null && <button aria-label="Slope view" title="View from the side with downhill to the right"
              onClick={() => view(false,slope)}><Mountain size={17}/><span>Slope</span></button>}
            <button aria-label="Top view" title="Top view" onClick={() => view(true)}><Map size={17}/><span>Top</span></button>
            <button aria-label="Reset camera" title="Reset camera" onClick={() => view(false)}><Focus size={17}/><span>Reset</span></button>
            </>}
          </div>
          <div className="studio-attribution">
            {!plan && ground && <a href={ELEVATION_SOURCE} target="_blank" rel="noreferrer">Vicmap Elevation · 1970s–80s</a>}
            {aerial && (plan || mode === "textured" || mode === "hybrid") &&
              <>{vintage === "source" && "Source photo · "}{attribution === "esri" ? "© Esri, Maxar, Earthstar" : attribution === "google" ? "© Google" : attribution === "apple" ? "© Apple" : "Saved aerial"}</>}
          </div>
        </>}
    </div>

    <aside className="studio-inspector" aria-label="3D model settings">
      <button aria-expanded={expanded} aria-controls="studio-controls" className="studio-handle" onClick={() => setExpanded(!expanded)}>
        <span><strong>{preview ? "Preview" : site.source}</strong><small>{summary}</small></span>
        <span>{expanded ? "Collapse" : "Controls"}<ChevronDown size={16}/></span>
      </button>
      <div className="studio-controls" id="studio-controls">
        {selected.showCrowns && sitePanel}
        <section>
          <div className="studio-heading"><h3>{preview ? "Preview dimensions" : site.source}</h3>{bld && <span>{preview ? "Local only" : "Estimates"}</span>}</div>
          {site.correction && site.aerial && <label className="studio-select">Roof outline
            <select aria-label="Roof outline" value={useOutline ? "aerial" : "correction"} onChange={event => {
              setPreview(null); setUseOutline(event.target.value === "aerial");
            }}>
              <option value="correction">Saved correction</option>
              <option value="aerial">{aerialName(site.aerial)}</option>
            </select>
          </label>}
          {separate && <p className="studio-warning">
            {site.mappedSupport
              ? `The mapped building covers ${Math.round(site.mappedSupport.aerial * 100)}% of the aerial trace and ${Math.round(site.mappedSupport.correction * 100)}% of the saved correction.`
              : "Less than half of the smaller outline overlaps the other."} Check which roof belongs to this address.
          </p>}
          {plan && !!frame.comparison.length && <>
            <label className="studio-compare"><input type="checkbox" checked={compare && trace} onChange={event => {
              setTrace(true); setCompare(event.target.checked);
            }} />Compare with {otherName}</label>
            {compare && trace && <p className="studio-difference" role="status">
              {Math.abs(difference) < .05 ? "Both footprints have the same area to 0.1 m²."
                : `This footprint covers ${format(Math.abs(difference))} m² ${difference > 0 ? "more" : "less"} than the ${otherName}.`}
            </p>}
          </>}
          {bld && sections ? <>
            <dl className="studio-metrics">
              <div><dt>Footprint</dt><dd>{format(sections.measurements.plan)} m²</dd></div>
              <div><dt>Roof shape</dt><dd>{massing ? "Unknown" : bld.roofType.charAt(0).toUpperCase() + bld.roofType.slice(1)}</dd></div>
              <div><dt>Eave height</dt><dd>{format(bld.eaveHeight)} m</dd></div>
              <div><dt>Peak height</dt><dd>{massing ? "Unknown" : format(sections.measurements.peak) + " m"}</dd></div>
              {!massing && <>
                <div><dt>Roof surface</dt><dd>{format(sections.measurements.surface)} m²</dd></div>
                <div><dt>Mean pitch</dt><dd>{format(sections.measurements.pitch)}°</dd></div>
              </>}
            </dl>
            <p>{massing ? "The photo supports an outline only. A level cap shows the estimated wall height."
              : sections.registered ? `${bld.rooflineParts?.length} roof faces on the ${useOutline ? "2D aerial" : "saved"} outline.`
              : bld.rooflineParts?.length ? "The source faces did not fit. This shape is estimated from the outline."
              : "A fitted shape follows the outline."}
              {useOutline && site.aerial?.reconciledSeam && !preview && " This view joins two overlapping faces where their slopes meet."}
              {!massing && useOutline && site.aerial?.uncertain && !preview && " Roof form is uncertain."}
              {!preview && useOutline && site.aerial?.heightSource === "class-prior"
                ? ` Eaves use a ${format(bld.eaveHeight)} m default.${massing ? "" : " Pitch and peak height are estimates."}`
                : !massing && " Heights and pitch are estimates."}</p>
            <div className="studio-model-actions">
              <ModelDownload building={bld} address={site.title} source={site.source} outlineOnly={massing}
                preview={!!preview} defaultEaves={useOutline && site.aerial?.heightSource === "class-prior" && bld.eaveHeight === site.building?.eaveHeight}
                joined={useOutline && !!site.aerial?.reconciledSeam} />
              {useOutline && site.aerial && <a className="studio-source-link" href={`/scenes?scene=${encodeURIComponent(site.aerial.photo.scene)}&object=${encodeURIComponent(site.aerial.objectId)}${isDistrictAddress(site.aerial.addressUuid) ? "" : "&address=" + site.aerial.addressId}&kind=building&status=all&layer=model`}>Inspect the 2D source</a>}
            </div>
          </> : <p>Building estimates require a matching roof model. You can still inspect the available aerial imagery.</p>}
        </section>

        <section>
          <h3>{plan ? "Photo check" : "How it’s drawn"}</h3>
          {!plan && <div className="studio-modes" role="group" aria-label="Render mode">
            {MODES.map(({ id, name }) => <button key={id} aria-pressed={mode === id} onClick={() => {
              setPlan(false);
              if (id === "heatmap" && !depth && !mapped && bld && aerial) setVegetation(true);
              setMode(id);
            }}>
              {mode === id && <Check size={14}/>}{name}
            </button>)}
          </div>}
          {!plan && mode === "heatmap" && (relief && relief.maxHeight > .12
            ? <div className="studio-ramp"><span>{ground ? ground.datum+" m" : "Ground"}</span><i style={{ background: ramp }}/><span>{format((ground?.datum ?? 0)+Math.max(1, relief.maxHeight))} m{ground && " AHD"}</span></div>
            : <p>{vegetation || depth || mapped ? "No surface relief to display yet." : "Enable a surface estimate below to see relief."}</p>)}
          <label className="studio-select">Imagery
            <select value={vintage} onChange={event => { setVintage(event.target.value as typeof vintage); setMode("textured"); }}>
              {frame.photo && <option value="source">Source photograph</option>}
              <option value="google-latest">Google aerial</option>
              <option value="google-hybrid">Google with roads</option>
              <option value="esri-recent">Esri World Imagery</option>
              <option value="esri-wayback">Esri Wayback</option>
            </select>
          </label>
          {plan ? <p>Drag to pan and scroll to zoom. Hide lines to check the photograph. Other flights can show different roof positions and shadows.</p> : <>
          <Slider title="Vertical scale" value={gain} min={.5} max={3} unit="×" set={setGain} />
          </>}
        </section>
        {!plan && <section>
          <h3>What’s on it</h3>
          {bld && <>
            <label><input type="checkbox" disabled={!showBuilding || !aerial || (mode !== "textured" && mode !== "hybrid")}
              checked={projectPhoto} onChange={event => setProjectPhoto(event.target.checked)} />Project photo onto roof</label>
            <label><input type="checkbox" checked={showBuilding} onChange={event => setShowBuilding(event.target.checked)} />Building model</label>
            <label><input type="checkbox" disabled={!showBuilding || mode === "wireframe"} checked={edges} onChange={event => setEdges(event.target.checked)} />Roof and wall edges</label>
          </>}
          {!!frame.parcel.length && <label><input type="checkbox" checked={showParcel} onChange={event => setShowParcel(event.target.checked)} />Lot boundary</label>}
          {!kinds.length && crownOutlines}
          {bld && <label><input type="checkbox" disabled={!aerial} checked={vegetation} onChange={event => setVegetation(event.target.checked)} />Vegetation relief</label>}
          {site.elevation && <>
            <label><input type="checkbox" checked={mapped} onChange={event=>setTerrainMode(event.target.checked ? "ground":"flat")}/>Mapped terrain</label>
            {ground && frame.contours.length>0 && <label><input type="checkbox" checked={contours}
              onChange={event=>setContours(event.target.checked)}/>Ground contours</label>}
            {mapped && <p>{site.elevation.low.toFixed(1)}–{site.elevation.high.toFixed(1)} m AHD on lot · {site.elevation.grade.toFixed(1)}% grade
              {downhill(site.elevation.bearing) && " down "+downhill(site.elevation.bearing)}.
              {" "}<a href={ELEVATION_SOURCE} target="_blank" rel="noreferrer">Vicmap</a> · 1970s–80s. Building base is estimated.</p>}
          </>}
          <label><input type="checkbox" checked={depth} onChange={event => setTerrainMode(event.target.checked ? "depth" : "flat")} />Estimate surface depth</label>
          {vegetation && <p>Vegetation relief is estimated from image colour. Green surfaces can include lawns.</p>}
          {depth && <p>Relative image depth is scaled to 8 m for display. Values beyond the centre tile use its edges.</p>}
        </section>}
        {!selected.showCrowns && sitePanel}
        {!plan && bld && <details className="studio-lighting">
          <summary>Sun and shadows</summary>
          <p>Try different sun angles. Use Clay to remove shadows in the photo. Only visible models cast simulated shadows.</p>
          <label><input type="checkbox" disabled={!showBuilding && !showing} checked={sun.shadows} onChange={event => setSun({ ...sun, shadows: event.target.checked })} />{showing ? "Cast model shadows" : "Cast building shadow"}</label>
          <Slider title="Sun direction" value={sun.azimuth} min={0} max={360} step={1} unit="°" set={azimuth => setSun({ ...sun, azimuth })} />
          <p>0° north, 90° east, 180° south, 270° west.</p>
          <Slider title="Sun elevation" value={sun.elevation} min={10} max={85} step={1} unit="°" set={elevation => setSun({ ...sun, elevation })} />
          <button disabled={sun === DEFAULT_SUN} onClick={() => setSun(DEFAULT_SUN)}>Reset lighting</button>
        </details>}
        {!plan && bld && <RoofPreview building={bld} preview={preview} set={setPreview} />}
        <section>
          <h3>Site details</h3>
          <p>{site.lat.toFixed(6)}, {site.lon.toFixed(6)}</p>
          {sections && !massing && <p>Estimated enclosed volume {format(Math.round(sections.measurements.volume))} m³. Mean pitch is weighted by area in plan.</p>}
          {!plan && relief && <Profile model={relief} />}
          {!plan && <p>Drag to orbit, right-drag to pan and scroll to zoom. Lighting is illustrative.</p>}
        </section>
      </div>
    </aside>
  </div>;
}

function ModelDownload(selection: ModelSelection) {
  const [working, setWorking] = useState(false);
  const [error, setError] = useState<{ building: Deep3DBuildingData; message: string }>();
  const { building } = selection;
  async function download() {
    setWorking(true);
    setError(undefined);
    try {
      const { exportModel } = await import("./studio/exportModel");
      const file = await exportModel(selection);
      if (!file) {
        setError({ building, message: "The faces could not form a closed model. Check the outline or try another roof shape." });
        return;
      }
      const link = document.createElement("a");
      const url = URL.createObjectURL(file.blob);
      link.href = url;
      link.download = file.name;
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 30000);
    } catch {
      setError({ building, message: "The model download failed. Please try again." });
    } finally {
      setWorking(false);
    }
  }
  const subject = selection.outlineOnly ? "outline with a level cap" : selection.preview ? "preview" : "building";
  return <>
    <button className="studio-glb" type="button" disabled={working} aria-busy={working} onClick={download}
      title={`Download the ${subject} in metres, without imagery or terrain.`}>
      <Download size={15}/>{working ? "Preparing…" : "Download GLB"}
    </button>
    {error?.building === building && <p role="alert">{error.message}</p>}
  </>;
}

function format(n: number) {
  return n.toLocaleString("en-AU", { maximumFractionDigits: 1 });
}

function Slider({ title, value, min, max, unit, step = .1, set }: {
  title: string; value: number; min: number; max: number; unit: string; step?: number; set: (value: number) => void;
}) {
  return <label className="studio-slider">{title}<output>{format(value)}{unit}</output>
    <input aria-label={title} aria-valuetext={format(value) + unit} type="range" min={min} max={max} step={step} value={value} onChange={event => set(Number(event.target.value))}/>
  </label>;
}

function RoofPreview({ building, preview, set }: {
  building: Deep3DBuildingData; preview: Preview | null; set: (value: Preview | null) => void;
}) {
  const { roofType, eaveHeight, ridgeHeight } = building;
  function edit(next: Partial<Preview>) {
    const trial = { roofType, eaveHeight, ridgeHeight, ...next };
    trial.ridgeHeight = trial.roofType === "flat" ? trial.eaveHeight : Math.max(trial.eaveHeight + .4, trial.ridgeHeight);
    set(trial);
  }
  return <details className="studio-preview">
    <summary>Try a different roof</summary>
    <p>Only you see this. The saved roof stays as it is, and changes last until you close Studio or switch properties.</p>
    <label className="studio-select">Shape
      <select value={roofType} onChange={event => edit({ roofType: event.target.value as Preview["roofType"] })}>
        {roofType === "mixed" && <option value="mixed">Mixed pitches</option>}
        <option value="gabled">Gabled</option><option value="hipped">Hipped</option><option value="flat">Flat</option>
      </select>
    </label>
    <Slider title="Eave height" value={eaveHeight} min={1} max={Math.max(16, eaveHeight)} unit=" m" set={height => edit({ eaveHeight: height })}/>
    {roofType !== "flat" && <Slider title="Ridge height" value={ridgeHeight} min={eaveHeight + .4} max={Math.max(25, ridgeHeight)} unit=" m" set={height => edit({ ridgeHeight: height })}/>}
    <button disabled={!preview} onClick={() => set(null)}>Restore extracted model</button>
  </details>;
}

function Profile({ model }: { model: Deep3DModelOutput }) {
  const row = Math.floor(GRID_SIZE / 2) * GRID_SIZE;
  const slice = Array.from(model.heightfield.slice(row, row + GRID_SIZE));
  const peak = Math.max(...slice);
  if (peak < .2) return null;
  const points = slice.map((h, i) => `${i * 260 / (GRID_SIZE - 1)},${52 - h * 48 / peak}`).join(" ");
  return <figure className="studio-profile">
    <figcaption>Surface profile, west to east</figcaption>
    <svg viewBox="0 0 260 54" role="img" aria-label="Ground profile across the middle of the site, excluding the building model">
      <polygon points={`0,52 ${points} 260,52`} fill="var(--addr-building)" />
      <polyline points={points} fill="none" stroke="var(--addr-action)" strokeWidth={1.6} />
    </svg>
    <p>{model.datum==null ? "Peak relative relief "+format(peak)+" m."
      : "Surface "+format(model.datum+Math.min(...slice))+"–"+format(model.datum+peak)+" m AHD."} The profile excludes the building mesh.</p>
  </figure>;
}
