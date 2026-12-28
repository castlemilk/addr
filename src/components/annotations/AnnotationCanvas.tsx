"use client";

import { useCallback, useEffect, useEffectEvent, useRef, useState, type CSSProperties, type PointerEvent as ReactPointerEvent } from "react";
import type { Map as LeafletMap } from "leaflet";
import { Check, Crop as CropIcon, Eye, EyeOff, Focus, Keyboard, Layers, Tags, Undo2, Hand, LocateFixed, MapPin, Minus, MousePointer2, Pentagon, Plus, Scan, Spline, Square, X } from "lucide-react";
import { insertVertex, makeGeometry, moveEdge, removeVertex, replaceVertex, vertices, type Crop, type Geometry, type Item, type Label, type Position, type Tool } from "../../lib/annotations/model";
import { focusView, keepVisible, zoomAt, type ViewBox } from "../../lib/annotations/viewport";
import { nearestHandle } from "../../lib/annotations/nearest-handle";
import PointEditor from "./PointEditor";
import { useImagePinch } from "./useImagePinch";
import { useAnnotationImage } from "../../lib/annotations/assets";
import { mapTiles } from "../../lib/map-tiles";

const TOOLS = [
  { id: "select", name: "Select", shortcut: "V", icon: MousePointer2 },
  { id: "pan", name: "Move view", shortcut: "H", icon: Hand },
  { id: "point", name: "Point", shortcut: "P", icon: MapPin },
  { id: "line", name: "Line", shortcut: "L", icon: Spline },
  { id: "rectangle", name: "Rectangle", shortcut: "R", icon: Square },
  { id: "polygon", name: "Polygon", shortcut: "G", icon: Pentagon },
  { id: "crop", name: "Crop", shortcut: "C", icon: CropIcon },
] as const;

export interface AnnotationEditorProps {
  item: Item;
  labels: Label[];
  selectedId: string | null;
  activeLabelId: string;
  tool: Tool;
  disabled: boolean;
  onToolChange: (tool: Tool) => void;
  onSelect: (id: string | null) => void;
  onAdd: (geometry: Geometry, shape?: string) => void | boolean;
  onUpdate: (id: string, geometry: Geometry) => void;
  onCrop: (crop?: Crop) => void;
  onMapView: (center: Position, zoom: number) => void;
  onPendingChange: (pending: boolean) => void;
  onItemChange?: (item: Item) => void;
  onNavigateItem?: (itemId: string, annotationId?: string) => void;
  allowedTools?: Tool[];
  viewState?: Record<string, unknown>;
  onViewStateChange?: (state: Record<string, unknown>) => void;
  readOnly?: boolean;
  showAnnotationLabels?: boolean;
  /** A read-only reference on the normalised image. Never added to the item. */
  imageGuide?: { target: Position; from?: Position; color: string };
  /** The host may provide coordinate fields in a different projection. */
  showPointEditor?: boolean;
  /** A scene can suspend review actions during a clean-image comparison. */
  markVisibility?: [boolean, (visible: boolean) => void];
  /** The last server copy of the item; adapters compare it with `item` to know what is unsaved. */
  savedItem?: Item;
  /** Commits `draft` to the session and saves it in one step; resolves true when the server accepted it. */
  onSaveItem?: (draft: Item) => Promise<boolean>;
  /** Opens the next queue item; undefined on the last item. */
  onNextItem?: () => void;
}

/** Screen pixels a point handle must travel before a press becomes a drag (an outline edit). */
const VERTEX_DRAG_PX = 3;
/** Edges shorter than this on screen get no "add point" handle (it would sit on top of the two point handles). */
const EDGE_HANDLE_MIN_PX = 28;

export default function AnnotationCanvas({ item, labels, selectedId, activeLabelId, tool, disabled, onToolChange, onSelect, onAdd, onUpdate, onCrop, onMapView, onPendingChange, allowedTools, readOnly, markVisibility, showAnnotationLabels = true, imageGuide, showPointEditor = true }: AnnotationEditorProps) {
  const stageRef = useRef<HTMLDivElement>(null);
  const mapContainerRef = useRef<HTMLDivElement>(null);
  const svgRef = useRef<SVGSVGElement>(null);
  const [map, setMap] = useState<LeafletMap | null>(null);
  const [size, setSize] = useState({ width: 800, height: 600 });
  const [imageSize, setImageSize] = useState({ width: item.source.width || 1200, height: item.source.height || 800 });
  const image = useAnnotationImage(item.adapter === "image" ? item.source : undefined);
  const [decoded, setDecoded] = useState<{ url: string; ok: boolean }>();
  const imageState = image.error || !item.source.url ? "error"
    : decoded && decoded.url === image.url ? (decoded.ok ? "ready" : "error") : "loading";
  const [mapError, setMapError] = useState("");
  const [, setMapVersion] = useState(0);
  const [view, setView] = useState<ViewBox | null>(null);
  const [points, setPoints] = useState<Position[]>([]);
  const [hover, setHover] = useState<Position | null>(null);
  const [boxStart, setBoxStart] = useState<{ point: Position; screen: Position } | null>(null);
  // `moved` turns true once the pointer has travelled VERTEX_DRAG_PX screen pixels: a click on a point handle (select, focus) is
  // not an outline edit and never reaches onUpdate.
  // mode "vertex" moves one point; "insert" drags a new point added on an edge (a click alone still adds it at the
  // midpoint); "edge" (Shift on an edge handle) slides the whole side along its normal from `start`.
  const [vertexDrag, setVertexDrag] = useState<{ id: string; index: number; geometry: Geometry; original: Geometry; screen: [number, number]; moved: boolean; mode: "vertex" | "insert" | "edge"; start?: Position } | null>(null);
  const [vertex, setVertex] = useState<{ id: string; index: number } | null>(null);
  const [panStart, setPanStart] = useState<{ screen: Position; view: ViewBox } | null>(null);
  const [wholeImage, setWholeImage] = useState(false);
  const localVisibility = useState(true);
  const [showMarks, setShowMarks] = markVisibility ?? localVisibility;
  const [labelsVisible, setLabelsVisible] = useState(showAnnotationLabels);
  const [isolate, setIsolate] = useState(false);
  const [shortcuts, setShortcuts] = useState(false);
  const [spacePan, setSpacePan] = useState(false);
  const pointerId = useRef<number | null>(null);
  const tapSelection = useRef<string | null | undefined>(undefined);
  const selected = item.annotations.find(a => a.id === selectedId);
  const visibleMarks = isolate && selected ? [selected] : selected
    ? [...item.annotations.filter(a => a.id !== selectedId), selected] : item.annotations;
  const isMap = item.adapter === "map";
  const supported = isMap || item.adapter === "image";
  const imageCrop = !wholeImage && tool !== "crop" ? item.crop : undefined;
  const baseView: ViewBox = imageCrop
    ? { x: imageCrop.x * imageSize.width, y: imageCrop.y * imageSize.height, width: imageCrop.width * imageSize.width, height: imageCrop.height * imageSize.height }
    : { x: 0, y: 0, ...imageSize };
  const imageView = view ?? baseView;
  const scale = isMap ? 1 : Math.max(imageView.width / size.width, imageView.height / size.height);
  const color = labels.find((label) => label.id === activeLabelId)?.color || "#2563eb";
  const pending = points.length > 0 || boxStart !== null || vertexDrag !== null;

  useEffect(() => { onPendingChange(pending); }, [pending, onPendingChange]);

  useEffect(() => {
    const element = stageRef.current;
    if (!element) return;
    const observer = new ResizeObserver(([entry]) => {
      if (entry.contentRect.width && entry.contentRect.height) setSize({ width: entry.contentRect.width, height: entry.contentRect.height });
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const url = image.url;
    if (!url) return;
    let cancelled = false;
    const img = new Image();
    img.onload = () => {
      if (!cancelled) {
        setImageSize({ width: img.naturalWidth, height: img.naturalHeight });
        setDecoded({ url, ok: true });
      }
    };
    img.onerror = () => { if (!cancelled) setDecoded({ url, ok: false }); };
    img.src = url;
    return () => { cancelled = true; };
  }, [image.url]);

  useEffect(() => {
    if (!isMap || !mapContainerRef.current) return;
    let cancelled = false;
    let instance: LeafletMap | undefined;
    import("leaflet").then((leaflet) => {
      if (cancelled || !mapContainerRef.current) return;
      const center = item.source.center ?? [0, 20];
      instance = leaflet.map(mapContainerRef.current, {
        center: [center[1], center[0]], zoom: item.source.zoom ?? 3,
        zoomControl: false, attributionControl: true, worldCopyJump: true,
        maxBounds: [[-85.0511, -540], [85.0511, 540]],
      });
      const layer = leaflet.tileLayer(mapTiles("https://tile.openstreetmap.org/{z}/{x}/{y}.png","street"), {
        maxZoom: 19, attribution: '&copy; <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noreferrer">OpenStreetMap contributors</a>',
      }).addTo(instance);
      layer.on("tileerror", () => setMapError("Some map tiles could not load. Check your connection."));
      layer.on("load", () => setMapError(""));
      instance.on("move zoom resize", () => setMapVersion((version) => version + 1));
      setMap(instance);
    }).catch(() => setMapError("The map could not start. Reload this page to try again."));
    return () => { cancelled = true; instance?.remove(); };
    // A canvas is keyed by item id. View changes never replace geographic geometry.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isMap, item.id]);

  useEffect(() => { map?.invalidateSize({ animate: false }); }, [map, size]);

  useEffect(() => {
    // Tool changes cancel transient pointer state; no document edit is made.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    setPoints([]); setHover(null); setBoxStart(null); setVertexDrag(null); setVertex(null);
    setPanStart(null);
    pointerId.current = null;
    tapSelection.current = undefined;
    if (tool === "crop") setView(null);
    if (tool !== "pan" && tool !== "select") { setShowMarks(true); setIsolate(false); }
  }, [tool, setShowMarks]);

  function project(point: Position): Position {
    if (!isMap) return [point[0] * imageSize.width, point[1] * imageSize.height];
    if (!map) return [0, 0];
    // Display the nearest wrapped copy while preserving canonical WGS84 storage.
    const longitude = point[0] + Math.round((map.getCenter().lng - point[0]) / 360) * 360;
    const value = map.latLngToContainerPoint([point[1], longitude]);
    return [value.x, value.y];
  }

  // Measured against the drawing surface (not the event's own element), so handle groups inside it can call this too.
  function position(event: { clientX: number; clientY: number }, clamp = false): Position | null {
    return surfacePoint(event, clamp);
  }
  function surfacePoint(event: { clientX: number; clientY: number }, clamp = false): Position | null {
    const surface = svgRef.current;
    if (!surface) return null;
    if (isMap) {
      if (!map) return null;
      const rect = surface.getBoundingClientRect();
      const result = map.containerPointToLatLng([event.clientX - rect.left, event.clientY - rect.top]).wrap();
      return [Math.max(-180, Math.min(180, result.lng)), Math.max(-85.0511, Math.min(85.0511, result.lat))];
    }
    const matrix = surface.getScreenCTM();
    if (!matrix) return null;
    const result = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse());
    const bounds = imageCrop ? baseView : { x: 0, y: 0, ...imageSize };
    if (!clamp && (result.x < bounds.x || result.y < bounds.y || result.x > bounds.x + bounds.width || result.y > bounds.y + bounds.height)) return null;
    return [
      Math.max(bounds.x, Math.min(bounds.x + bounds.width, result.x)) / imageSize.width,
      Math.max(bounds.y, Math.min(bounds.y + bounds.height, result.y)) / imageSize.height,
    ];
  }

  // The SVG survives the hidden midpoint handle and the transient replacement outline.
  function capture(event: ReactPointerEvent<SVGElement>) {
    const surface = svgRef.current;
    if (!surface || pointerId.current !== null || !event.isPrimary || event.button !== 0) return false;
    pointerId.current = event.pointerId;
    surface.setPointerCapture(event.pointerId);
    surface.focus({ preventScroll: true });
    return true;
  }

  function startHandleDrag(event: ReactPointerEvent<SVGGElement>, id: string, geometry: Geometry) {
    if (disabled || spacePan || !capture(event)) return;
    event.stopPropagation();
    event.preventDefault();
    const { handle, index } = nearestHandle(event);
    const screen: Position = [event.clientX, event.clientY];
    const drag = { id, index, geometry, original: geometry, screen, moved: false };
    if (!handle.classList.contains("fw-edge-handle")) {
      handle.focus({ preventScroll: true });
      setVertexDrag({ ...drag, mode: "vertex" });
      return;
    }
    const list = vertices(geometry);
    const point = list[index], other = list[(index + 1) % list.length];
    const mid: Position = [(point[0] + other[0]) / 2, (point[1] + other[1]) / 2];
    if (event.shiftKey) {
      setVertexDrag({ ...drag, mode: "edge", start: surfacePoint(event, true) ?? mid });
    } else {
      const inserted = insertVertex(geometry, index, mid);
      setVertexDrag({ ...drag, mode: "insert", index: index + 1, geometry: inserted, original: inserted });
    }
  }

  const cancelPointer = useCallback(() => {
    pointerId.current = null;
    tapSelection.current = undefined;
    setVertexDrag(null); setPanStart(null); setBoxStart(null); setHover(null);
  }, []);
  const cancel = useCallback(() => {
    pointerId.current = null;
    tapSelection.current = undefined;
    setPoints([]); setHover(null); setBoxStart(null); setVertexDrag(null); setPanStart(null);
  }, []);

  const pinch = useImagePinch(!isMap && !disabled && imageState === "ready", imageView, baseView, scale, setView, cancelPointer);

  function finish(nextPoints = points) {
    if (disabled || readOnly) return;
    if (tool === "crop" && nextPoints.length === 2) {
      const [a, b] = nextPoints;
      if (Math.abs(a[0] - b[0]) < 0.002 || Math.abs(a[1] - b[1]) < 0.002) return;
      onCrop({ x: Math.min(a[0], b[0]), y: Math.min(a[1], b[1]), width: Math.abs(a[0] - b[0]), height: Math.abs(a[1] - b[1]) });
      setView(null); setWholeImage(false); onToolChange("select");
    } else {
      const geometry = makeGeometry(tool, nextPoints);
      if (!geometry) return;
      if (onAdd(geometry, tool === "rectangle" ? "rectangle" : undefined) === false) return;
      onToolChange("select");
    }
    cancel();
  }

  function pointerDown(event: ReactPointerEvent<SVGSVGElement>) {
    if (disabled || (readOnly && tool !== "select" && tool !== "pan") || event.button !== 0 || (item.adapter === "image" && imageState !== "ready")) return;
    if (spacePan || (tool === "pan" && !isMap)) {
      if (capture(event)) setPanStart({ screen: [event.clientX, event.clientY], view: imageView });
      return;
    }
    const point = position(event);
    if (!point || !capture(event)) return;
    if (tool === "select") {
      if (showMarks && !isMap && event.pointerType === "touch") tapSelection.current = null;
      else if (showMarks) { onSelect(null); setIsolate(false); setVertex(null); }
    } else if (tool === "rectangle" || tool === "crop") {
      setBoxStart({ point: points[0] ?? point, screen: [event.clientX, event.clientY] });
      setHover(point);
    }
  }

  function dragged(event: ReactPointerEvent<SVGSVGElement>) {
    if (!vertexDrag) return null;
    const point = position(event, true);
    if (!point || (!vertexDrag.moved && Math.hypot(event.clientX - vertexDrag.screen[0], event.clientY - vertexDrag.screen[1]) < VERTEX_DRAG_PX)) return vertexDrag;
    const geometry = vertexDrag.mode === "edge" && vertexDrag.start
      ? moveEdge(vertexDrag.original, vertexDrag.index, [point[0] - vertexDrag.start[0], point[1] - vertexDrag.start[1]],
        isMap ? undefined : [imageSize.width, imageSize.height])
      : replaceVertex(vertexDrag.original, vertexDrag.index, point);
    return { ...vertexDrag, moved: true, geometry };
  }

  function pointerMove(event: ReactPointerEvent<SVGSVGElement>) {
    if (disabled || !event.isPrimary || (pointerId.current !== null && pointerId.current !== event.pointerId)) return;
    if (vertexDrag) setVertexDrag(dragged(event));
    else if (panStart) {
      setView(keepVisible({
        ...panStart.view,
        x: panStart.view.x - (event.clientX - panStart.screen[0]) * scale,
        y: panStart.view.y - (event.clientY - panStart.screen[1]) * scale,
      }, baseView));
    } else if (boxStart || points.length) setHover(position(event, !!boxStart));
  }

  function pointerUp(event: ReactPointerEvent<SVGSVGElement>) {
    if (pointerId.current !== event.pointerId) return;
    pointerId.current = null;
    if (disabled) { cancelPointer(); return; }
    if (tapSelection.current !== undefined) {
      if (tapSelection.current === null) setIsolate(false);
      onSelect(tapSelection.current);
      setVertex(null);
      tapSelection.current = undefined;
      return;
    }
    if (vertexDrag) {
      // Use the release position too. A quick drag may not deliver an intermediate move.
      const result = dragged(event);
      if (result && !readOnly && (result.moved || result.mode === "insert")) {
        onUpdate(result.id, result.geometry);
      }
      if (result && result.mode !== "edge") setVertex({ id: result.id, index: result.index });
      setVertexDrag(null);
      return;
    }
    if (panStart) { setPanStart(null); return; }
    if (readOnly || (item.adapter === "image" && imageState !== "ready")) return;
    const point = position(event, !!boxStart);
    if (!point) return;
    if (tool === "point") finish([point]);
    else if (tool === "line" || tool === "polygon") {
      const [x, y] = project(point);
      const closeTo = (p: Position) => {
        const [px, py] = project(p);
        return Math.hypot(px - x, py - y) / scale;
      };
      if (tool === "polygon" && points.length >= 3 && closeTo(points[0]) <= 10) finish();
      else if (!points.length || closeTo(points[points.length - 1]) > 1) setPoints([...points, point]);
    } else if (tool === "rectangle" || tool === "crop") {
      if (!boxStart) return;
      const moved = Math.hypot(event.clientX - boxStart.screen[0], event.clientY - boxStart.screen[1]) > 5;
      if (points.length || moved) finish([boxStart.point, point]);
      else setPoints([boxStart.point]);
      setBoxStart(null);
    }
  }

  function zoom(factor: number) {
    if (isMap) { if (factor < 1) map?.zoomIn(); else map?.zoomOut(); return; }
    setView(current => zoomAt(current ?? baseView, factor, baseView));
  }

  function focusSelected() {
    if (!selected) return;
    setShowMarks(true);
    const points = vertices(selected.geometry);
    if (isMap) {
      map?.fitBounds(points.map(([x, y]) => [y, x] as [number, number]), { padding: [60, 60], maxZoom: 19 });
    } else {
      const frame = { x: 0, y: 0, ...imageSize };
      const pixels = points.map(project);
      const outsideCrop = imageCrop && pixels.some(([x, y]) =>
        x < baseView.x || x > baseView.x + baseView.width || y < baseView.y || y > baseView.y + baseView.height);
      if (outsideCrop) setWholeImage(true);
      setView(focusView(pixels, outsideCrop ? frame : baseView));
    }
  }

  const wheel = useEffectEvent((event: WheelEvent) => {
    const surface = svgRef.current;
    if (!surface || pointerId.current !== null || !event.deltaY || disabled) return;
    if (isMap) {
      if (!map || tool === "pan") return;
      event.preventDefault();
      const rect = surface.getBoundingClientRect();
      map.setZoomAround([event.clientX - rect.left, event.clientY - rect.top], map.getZoom() + (event.deltaY < 0 ? 1 : -1));
      return;
    }
    const matrix = surface.getScreenCTM();
    if (!matrix || imageState !== "ready") return;
    event.preventDefault();
    const anchor = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse());
    const delta = event.deltaY * (event.deltaMode === 0 ? 1 : 16);
    const factor = Math.exp(Math.max(-.55, Math.min(.55, delta * .002)));
    setView(current => zoomAt(current ?? baseView, factor, baseView, [anchor.x, anchor.y]));
  });

  useEffect(() => {
    const surface = svgRef.current;
    if (!surface) return;
    const handleWheel = (event: WheelEvent) => wheel(event);
    const release = () => setSpacePan(false);
    const blur = () => { release(); cancelPointer(); };
    const keyup = (event: KeyboardEvent) => { if (event.code === "Space") release(); };
    surface.addEventListener("wheel", handleWheel, { passive: false });
    window.addEventListener("keyup", keyup);
    window.addEventListener("blur", blur);
    return () => {
      surface.removeEventListener("wheel", handleWheel);
      window.removeEventListener("keyup", keyup);
      window.removeEventListener("blur", blur);
    };
  }, [cancelPointer]);

  function pathFor(geometry: Geometry) {
    if (geometry.type === "Point") return "";
    const rings = geometry.type === "Polygon" ? geometry.coordinates : [geometry.coordinates];
    return rings.map((ring) => ring.map((point, index) => `${index ? "L" : "M"}${project(point).join(",")}`).join(" ") + (geometry.type === "Polygon" ? " Z" : "")).join(" ");
  }

  const previewPoints: Position[] = (tool === "rectangle" || tool === "crop")
    ? ((boxStart || points.length) && hover ? [boxStart?.point ?? points[0], hover] : [])
    : [...points, ...(hover && points.length ? [hover] : [])];
  const preview = makeGeometry(tool === "crop" ? "rectangle" : tool, previewPoints);
  const canFinish = tool === "line" ? points.length >= 2 : tool === "polygon" ? points.length >= 3 : false;
  const hint = !showMarks ? "Outlines hidden. Show annotations to edit." : readOnly ? "Read-only source. Select a mark or inspect the image."
    : tool === "pan" ? "Drag to explore. Pinch or scroll to zoom."
    : tool === "select" && (selected?.geometry.type === "Point" || allowedTools?.every(t => t === "point" || t === "pan" || t === "select"))
      ? "Select a point and drag it to move it."
    : tool === "select" ? "Drag a point to edit. Drag + to add a point. Shift-drag + to move an edge."
      : tool === "point" ? "Tap the canvas to place a point."
        : tool === "rectangle" || tool === "crop" ? "Drag a box, or tap two opposite corners."
          : tool === "polygon" ? "Click the first point to close, or press Enter. Backspace undoes a point." : "Click to place points. Enter finishes, Backspace undoes a point.";

  const availableTools = TOOLS.filter(entry => (!isMap || entry.id !== "crop") && (!allowedTools || allowedTools.includes(entry.id)));
  const zoomLabel = isMap ? `z${map?.getZoom() ?? item.source.zoom ?? 3}` : `${Math.round(100 * baseView.width / imageView.width)}%`;
  const changing = Boolean(boxStart || panStart || vertexDrag);
  const target = !isMap && imageGuide && imageState === "ready" ? project(imageGuide.target) : undefined;
  const from = target && imageGuide?.from && showMarks && !vertexDrag ? project(imageGuide.from) : undefined;
  const activePoint = showPointEditor && selected && showMarks && vertex?.id === selected.id && !readOnly && !disabled
    && tool === "select" && vertices(selected.geometry)[vertex.index] ? vertex.index : null;

  return <div className="fw-canvas-wrap" onKeyDown={event => {
    if (event.defaultPrevented) return;
    if (event.key === "Escape" && shortcuts) { event.preventDefault(); setShortcuts(false); }
    else if (event.key === "Escape" && pending) { event.preventDefault(); cancel(); }
  }}>
    {supported && <div className="fw-canvas-controls" role="group" aria-label="Canvas view">
      <button aria-label="Show annotations" title={showMarks ? "Hide annotations" : "Show annotations"}
        aria-pressed={showMarks} disabled={pending} onClick={() => {
          if (showMarks && tool !== "select" && tool !== "pan") onToolChange("select");
          setShowMarks(!showMarks);
        }}>
        {showMarks ? <Eye size={16} /> : <EyeOff size={16} />}<span>Marks</span>
      </button>
      <button aria-label="Show annotation labels" title="Show annotation labels" aria-pressed={labelsVisible}
        disabled={!showMarks} onClick={() => setLabelsVisible(!labelsVisible)}><Tags size={16} /><span>Labels</span></button>
      <button aria-label="Show only selected annotation" title="Show only selected annotation"
        disabled={!selected || pending || !showMarks} aria-pressed={!!selected && isolate}
        onClick={() => setIsolate(!isolate)}><Layers size={16} /><span>Isolate</span></button>
      <button aria-label="Focus selected annotation" title="Focus selected annotation (F)" disabled={!selected || pending}
        onClick={focusSelected}><Focus size={16} /><span>Focus</span></button>
      <div className="fw-canvas-scale">
        <button aria-label="Zoom out" title="Zoom out (−)" disabled={changing} onClick={() => zoom(1.25)}><Minus size={16} /></button>
        <output aria-label="Zoom level">{zoomLabel}</output>
        <button aria-label="Zoom in" title="Zoom in (+)" disabled={changing} onClick={() => zoom(.8)}><Plus size={16} /></button>
        <button aria-label="Fit view" title="Fit view" disabled={changing} onClick={() => {
          setView(null);
          const [lon, lat] = item.source.center ?? [0, 20];
          map?.setView([lat, lon], item.source.zoom ?? 3);
        }}><Scan size={16} /></button>
        <button aria-label="Canvas shortcuts" title="Canvas shortcuts" aria-expanded={shortcuts}
          onClick={() => setShortcuts(!shortcuts)}><Keyboard size={17} /></button>
      </div>
    </div>}
    {shortcuts && <div className="fw-shortcuts" role="region" aria-label="Canvas shortcuts">
      <div className="fw-section-heading"><h3>Canvas shortcuts</h3><button className="fw-icon-button" aria-label="Close shortcuts" onClick={() => setShortcuts(false)}><X size={16} /></button></div>
      <dl>
        {availableTools.map(entry => <div key={entry.id}><dt>{entry.name}</dt><dd><kbd>{entry.shortcut}</kbd></dd></div>)}
        {!isMap && <div><dt>Pan while drawing</dt><dd>Space + drag</dd></div>}
        <div><dt>Focus selection</dt><dd>F</dd></div>
        <div><dt>Zoom</dt><dd>Pinch, scroll or + / −</dd></div>
        {!readOnly && <>
          <div><dt>Finish shape</dt><dd>Enter</dd></div>
          <div><dt>Cancel drawing</dt><dd>Esc</dd></div>
          <div><dt>Remove a point</dt><dd>Backspace</dd></div>
          <div><dt>Previous / next point</dt><dd>Page Up / Page Down</dd></div>
          <div><dt>First / last point</dt><dd>Home / End</dd></div>
          <div><dt>Move a point</dt><dd>Arrows, Shift for 5 px</dd></div>
          <div><dt>Slide an edge</dt><dd>Shift + drag midpoint</dd></div>
          <div><dt>Undo / redo</dt><dd>⌘ or Ctrl + Z / Shift + Z</dd></div>
          <div><dt>Save changes</dt><dd>⌘ or Ctrl + S</dd></div>
        </>}
      </dl>
    </div>}
    <div className="fw-canvas-body">
      {supported && <div className="fw-tools" role="toolbar" aria-label="Drawing tools">
          {availableTools.map((entry) => <button key={entry.id} type="button" className={`fw-tool ${tool === entry.id ? "is-active" : ""}`} aria-label={`${entry.name} (${entry.shortcut})`} title={`${entry.name} (${entry.shortcut})`} aria-pressed={tool === entry.id} disabled={disabled || pending} onClick={() => { onToolChange(entry.id); svgRef.current?.focus({ preventScroll: true }); }}><entry.icon size={19} strokeWidth={1.7} /><span>{entry.name === "Move view" ? "Move" : entry.name === "Rectangle" ? "Box" : entry.name}</span></button>)}
        </div>}
    <div className={`fw-canvas ${isMap ? "fw-map-canvas" : "fw-image-canvas"}`} ref={stageRef}>
      {isMap && <div ref={mapContainerRef} className="fw-map" aria-label="OpenStreetMap world map" />}
      {!supported ? <div className="fw-canvas-message"><Scan size={30} /><h2>Viewer unavailable</h2><p>The “{item.adapter}” adapter has no editor installed. Its saved data is preserved.</p></div> : <>
        {!isMap && imageState === "loading" && <div className="fw-canvas-message" role="status"><span className="fw-spinner" /><p>Loading image…</p></div>}
        {!isMap && imageState === "error" && <div className="fw-canvas-message" role="alert"><Scan size={30} /><h2>Image could not load</h2><p>{image.error || "Check the source image and reload the item."}</p>{image.url && <a href={image.url} target="_blank" rel="noreferrer" className="fw-button">Open source image</a>}</div>}
        <svg ref={svgRef} {...pinch}
          className={`fw-drawing-surface fw-tool-${spacePan ? "pan" : tool} ${isMap && tool === "pan" ? "fw-pass-through" : ""}`}
          viewBox={isMap ? `0 0 ${size.width} ${size.height}` : `${imageView.x} ${imageView.y} ${imageView.width} ${imageView.height}`}
          style={{ "--fw-scale": scale } as CSSProperties}
          tabIndex={0} role="application" aria-label={`${item.adapter === "map" ? "Map" : "Image"} annotation canvas. ${hint} Keyboard editing is available in the inspector.`}
          onPointerDown={pointerDown} onPointerMove={pointerMove} onPointerUp={pointerUp}
          onPointerCancel={event => { if (pointerId.current === event.pointerId) cancelPointer(); }}
          onLostPointerCapture={event => { if (pointerId.current === event.pointerId && event.target === svgRef.current) cancelPointer(); }}
          onKeyDown={(event) => {
            if (event.defaultPrevented || disabled) return;
            const handled = () => { event.preventDefault(); event.stopPropagation(); };
            if (event.key === "Escape" && (pending || vertex || panStart)) {
              handled(); cancel(); setVertex(null);
              svgRef.current?.focus({ preventScroll: true });
              return;
            }
            if (event.key === "Enter" && canFinish) { handled(); finish(); return; }
            if (points.length && (event.key === "Backspace" || event.key === "Delete" ||
              ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "z"))) {
              handled(); setPoints(points.slice(0, -1)); return;
            }
            if (event.code === "Space" && !isMap && !vertexDrag && !boxStart) { handled(); setSpacePan(true); }
            if (event.ctrlKey || event.metaKey || event.altKey || pointerId.current !== null) return;
            if (event.key === "+" || event.key === "=" || event.key === "-") { handled(); zoom(event.key === "-" ? 1.25 : .8); }
            if (event.key.toLowerCase() === "f" && selected) { handled(); focusSelected(); }
          }}>
          {!isMap && <defs><clipPath id={`fw-image-clip-${item.id}`}><rect x={imageCrop ? baseView.x : 0} y={imageCrop ? baseView.y : 0} width={imageCrop ? baseView.width : imageSize.width} height={imageCrop ? baseView.height : imageSize.height} /></clipPath></defs>}
          <g clipPath={imageCrop && !isMap ? `url(#fw-image-clip-${item.id})` : undefined}>
          {!isMap && imageState === "ready" && <image href={image.url} width={imageSize.width} height={imageSize.height} preserveAspectRatio="none" />}
          {target && imageGuide && <g pointerEvents="none" aria-hidden="true" stroke="white">
            {from && <g transform={`translate(${target[0]} ${target[1]})`}>
              <line x2={from[0]-target[0]} y2={from[1]-target[1]} strokeWidth={4*scale} />
              <line x2={from[0]-target[0]} y2={from[1]-target[1]} stroke="#1c1a45" strokeWidth={2*scale} strokeDasharray={`${5*scale} ${4*scale}`} />
            </g>}
            <circle cx={target[0]} cy={target[1]} r={5.5*scale} fill={imageGuide.color} strokeWidth={2*scale} />
          </g>}
          {(isMap ? !!map : imageState === "ready") && showMarks && visibleMarks.map(annotation => {
            const geometry = vertexDrag?.id === annotation.id ? vertexDrag.geometry : annotation.geometry;
            const label = labels.find((entry) => entry.id === annotation.labelId);
            const selected = selectedId === annotation.id;
            const stroke = label?.color || "#2563eb";
            const position = project(vertices(geometry)[0]);
            return <g key={annotation.id} onPointerDown={(event) => {
              if (disabled || tool !== "select" || spacePan || !event.isPrimary || event.button !== 0) return;
              event.stopPropagation();
              if (!isMap && event.pointerType === "touch") {
                if (capture(event)) tapSelection.current = annotation.id;
                return;
              }
              svgRef.current?.focus({ preventScroll: true });
              setVertex(null);
              onSelect(annotation.id);
            }}>
              {geometry.type === "Point" ? <>
                <circle cx={position[0]} cy={position[1]} r={(selected ? 10 : 8) * scale} fill="white" stroke={stroke} strokeWidth={3 * scale} />
                <circle cx={position[0]} cy={position[1]} r={3 * scale} fill={stroke} />
              </> : <>
                <path d={pathFor(geometry)} fill={geometry.type === "Polygon" ? stroke : "none"} fillOpacity={selected ? .14 : selectedId ? .03 : .07} fillRule="evenodd" stroke="white" strokeWidth={(selected ? 4.5 : 2.8) * scale} strokeLinejoin="round" />
                <path d={pathFor(geometry)} fill="none" stroke={stroke} strokeWidth={(selected ? 2.4 : 1.6) * scale} strokeLinejoin="round" />
                <path d={pathFor(geometry)} fill={geometry.type === "Polygon" ? "transparent" : "none"} stroke="transparent" strokeWidth={18 * scale} className={tool === "select" ? "fw-shape-hit" : ""} />
              </>}
              {labelsVisible && <g transform={`translate(${position[0] + 10 * scale},${position[1] - 25 * scale}) scale(${scale})`} pointerEvents="none">
                <rect x={0} y={0} width={Math.min(211, (label?.name.length || 8) * 7.2 + 18)} height={23} rx={4} fill="#1c1a45" stroke={stroke} />
                <text x={8} y={15.7} fill="white" fontSize={11.5} fontWeight={600}>{label?.name ? (label.name.length > 26 ? label.name.slice(0, 25) + "…" : label.name) : `Mark ${item.annotations.indexOf(annotation) + 1}`}</text>
              </g>}
              {/* Vertex handles match the scene editor: a focusable <g> with a 24 px touch disc, a 7 px dot that grows
                  to 10 px with inverted fill when selected, arrow keys nudge 1 image px (Shift 5), Backspace removes.
                  Enter and Escape without a drag bubble to the adapter (decision bar) and the canvas (cancel). */}
              {selected && !readOnly && tool === "select" && vertices(geometry).map((point, index, list) => {
                const [x, y] = project(point);
                const sel = vertexDrag ? vertexDrag.id === annotation.id && vertexDrag.index === index : vertex?.id === annotation.id && vertex.index === index;
                // Only the active point and its following midpoint belong in the Tab order.
                return <g key={index} className={`fw-vertex-handle${sel ? " is-selected" : ""}`}
                  tabIndex={!disabled && (activePoint ?? 0) === index ? 0 : -1} role="button" aria-label={`Outline point ${index + 1}`}
                  aria-keyshortcuts="PageUp PageDown Home End"
                  onFocus={() => { if (pointerId.current === null) setVertex({ id: annotation.id, index }); }}
                  data-point-index={index} onPointerDown={event => startHandleDrag(event, annotation.id, geometry)}
                  onKeyDown={(event) => {
                    if (disabled) return;
                    if (event.key === "Escape") {
                      // Abandon an in-progress drag: the original geometry is still in the document, nothing is updated.
                      if (vertexDrag) { event.preventDefault(); event.stopPropagation(); cancelPointer(); }
                      return;
                    }
                    if (!vertexDrag && !event.altKey && !event.ctrlKey && !event.metaKey
                        && ["PageUp", "PageDown", "Home", "End"].includes(event.key)) {
                      event.preventDefault(); event.stopPropagation();
                      const next = event.key === "Home" ? 0 : event.key === "End" ? list.length - 1
                        : (index + (event.key === "PageUp" ? -1 : 1) + list.length) % list.length;
                      svgRef.current?.querySelector<SVGGElement>(`.fw-vertex-handle:not(.fw-edge-handle)[data-point-index="${next}"]`)?.focus({ preventScroll: true });
                      return;
                    }
                    if (event.key === "Backspace" || event.key === "Delete") {
                      event.preventDefault(); event.stopPropagation();
                      if (geometry.type === "Point" || vertexDrag) return;
                      const next = removeVertex(geometry, index);
                      if (next !== geometry) { onUpdate(annotation.id, next); setVertex(null); }
                      return;
                    }
                    const moves: Record<string, Position> = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
                    const move = moves[event.key];
                    if (!move || vertexDrag) return;
                    event.preventDefault(); event.stopPropagation();
                    const step = event.shiftKey ? 5 : 1;
                    if (isMap && map) {
                      const shifted = map.containerPointToLatLng([x + move[0] * step, y + move[1] * step]).wrap();
                      onUpdate(annotation.id, replaceVertex(geometry, index, [shifted.lng, Math.max(-85.0511, Math.min(85.0511, shifted.lat))]));
                      return;
                    }
                    const clamp = (value: number) => Math.max(0, Math.min(1, value));
                    onUpdate(annotation.id, replaceVertex(geometry, index, [clamp((point[0] * imageSize.width + move[0] * step) / imageSize.width), clamp((point[1] * imageSize.height + move[1] * step) / imageSize.height)]));
                  }}>
                  <title>{`Point ${index + 1} · drag or arrow keys · Backspace removes`}</title>
                  <circle cx={x} cy={y} r={12 * scale} fill="transparent" className="fw-vertex-hit" />
                  <circle cx={x} cy={y} r={(sel ? 5 : 3.5) * scale} fill={sel ? stroke : "white"} stroke={sel ? "white" : stroke} strokeWidth={1.5 * scale} className="fw-vertex-dot" pointerEvents="none" />
                </g>;
              })}
              {/* Edge handles: a small + at each edge midpoint. Drag (or click, or Enter) adds a point there; Shift-drag slides
                  the whole edge along its normal so a right-angle outline stays right-angled. Hidden while any handle is
                  dragged and on edges too short on screen. Enter is marked handled so the decision bar does not answer. */}
              {selected && !readOnly && tool === "select" && geometry.type !== "Point" && !vertexDrag && vertices(geometry).map((point, index, list) => {
                if (geometry.type === "LineString" && index === list.length - 1) return null;
                const other = list[(index + 1) % list.length];
                const [ax, ay] = project(point), [bx, by] = project(other);
                if (Math.hypot(bx - ax, by - ay) / scale < EDGE_HANDLE_MIN_PX) return null;
                const mid: Position = [(point[0] + other[0]) / 2, (point[1] + other[1]) / 2];
                const [x, y] = [(ax + bx) / 2, (ay + by) / 2];
                const add = () => { onUpdate(annotation.id, insertVertex(geometry, index, mid)); setVertex({ id: annotation.id, index: index + 1 }); };
                const r = 4 * scale;
                return <g key={`edge-${index}`} className="fw-vertex-handle fw-edge-handle"
                  tabIndex={!disabled && (activePoint ?? 0) === index ? 0 : -1} role="button" aria-label={`Add a point on edge ${index + 1}`}
                  data-point-index={index} onPointerDown={event => startHandleDrag(event, annotation.id, geometry)}
                  onKeyDown={(event) => {
                    if (disabled || (event.key !== "Enter" && event.key !== " ")) return;
                    event.preventDefault(); event.stopPropagation(); add();
                  }}>
                  <title>{`Edge ${index + 1} · drag or Enter adds a point · Shift-drag moves the edge`}</title>
                  <circle cx={x} cy={y} r={11 * scale} fill="transparent" className="fw-edge-hit" />
                  <rect x={x - r} y={y - r} width={2 * r} height={2 * r} rx={1 * scale} fill="white" fillOpacity={.85} stroke={stroke} strokeWidth={1.2 * scale} className="fw-edge-dot" pointerEvents="none" />
                  <path d={`M${x - r * .6},${y}H${x + r * .6}M${x},${y - r * .6}V${y + r * .6}`} stroke={stroke} strokeWidth={1.2 * scale} pointerEvents="none" />
                </g>;
              })}
            </g>;
          })}
          {preview && preview.type !== "Point" && <path d={pathFor(preview)} stroke={tool === "crop" ? "#fff" : color} strokeWidth={2.5 * scale} strokeDasharray={`${7 * scale} ${4 * scale}`} fill={preview.type === "Polygon" ? color : "none"} fillOpacity={.13} pointerEvents="none" />}
          {points.map((point, index) => { const [x, y] = project(point); return <circle key={index} cx={x} cy={y} r={(index === 0 && canFinish && tool === "polygon" ? 7 : 4) * scale} fill="white" stroke={color} strokeWidth={2 * scale} pointerEvents="none" />; })}
          </g>
        </svg>
        {isMap && <button className="fw-button fw-save-view" disabled={!map || disabled || pending || readOnly} onClick={() => {
          if (!map) return;
          const center = map.getCenter().wrap(); onMapView([center.lng, center.lat], map.getZoom());
        }}><LocateFixed size={15} />Use this view</button>}
        {!isMap && item.crop && <button className="fw-button fw-save-view" disabled={pending} onClick={() => { setWholeImage(!wholeImage); setView(null); }}>{wholeImage ? "Show crop" : "Whole image"}</button>}
        {pending && !vertexDrag && <div className="fw-drawing-actions"><span>{points.length ? `${points.length} point${points.length === 1 ? "" : "s"}` : "Drawing"}</span>
          {points.length > 0 && <button className="fw-icon-button" aria-label="Undo last point" title="Undo last point (Backspace)"
            onClick={() => { setPoints(points.slice(0, -1)); svgRef.current?.focus({ preventScroll: true }); }}><Undo2 size={16} /></button>}
          {(tool === "line" || tool === "polygon") && <button className="fw-button fw-primary" disabled={!canFinish} onClick={() => finish()}><Check size={15} />Finish</button>}<button className="fw-icon-button" aria-label="Cancel drawing" title="Cancel drawing (Esc)" onClick={cancel}><X size={17} /></button></div>}
        {mapError && <div className="fw-map-error" role="status">{mapError}</div>}
      </>}
    </div>
    </div>
    {selected && activePoint !== null
      ? <PointEditor geometry={selected.geometry} index={activePoint} imageSize={isMap ? undefined : imageSize}
          onChange={geometry => onUpdate(selected.id, geometry)}
          onSelect={index => {
            setVertex(index === null ? null : { id: selected.id, index });
            if (index === null) svgRef.current?.focus({ preventScroll: true });
          }} />
      : <div className="fw-canvas-caption"><span>{hint}</span><span>{isMap ? "WGS84 · longitude, latitude" : imageState === "ready" ? `${imageSize.width} × ${imageSize.height} px${item.crop ? " · non-destructive crop" : ""}` : "Image coordinates"}</span></div>}
  </div>;
}
