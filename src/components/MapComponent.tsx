"use client";

import React, { useEffect, useEffectEvent, useRef, useState, useCallback } from "react";
import * as maplibregl from "maplibre-gl";
import { addressMapLabel } from "@/lib/address-matches";
import { boundaryIssue } from "@/lib/crm-boundary";
import { regionIssue } from "@/lib/scene-region";
import { usePinDistance } from "./property/usePinDistance";
import CheckLayer, { pickCheck } from "./records/CheckLayer";
import { mapRoof } from "@/lib/records/application";
import type { MapChecks } from "./records/useMapChecks";
import GroundLayer, { pickGround } from "./ground/GroundLayer";
import type { GroundControl } from "./ground/useGround";
import { useMeasurementView } from "./property/useMeasurementView";
import { useMapTerrain } from "./property/useMapTerrain";
import HomePins from "./property/HomePins";
import NearbyMarkers from "./property/NearbyMarkers";
import { outlinePopup } from "./property/outlinePopup";
import { modelPopup } from "./property/modelPopup";
import { QuickModels, ModelLayers } from "./property/ModelLayers";
import { propertyZoom, useMapDisplay, useNeighbourhood } from "./property/useNeighbourhood";
import { hydroPopup, useHydroLayer } from "./property/useHydroLayer";
import { pickDrain, useStormwaterLayer } from "./property/useStormwaterLayer";
import type { DrainControl } from "./property/useStormwater";
import { pickContext, useSurroundingsLayer } from "./property/useSurroundingsLayer";
import type { SurroundingsControl } from "./property/useSurroundings";
import { ServiceAreaKey } from "./property/ServiceAreas";
import { useServiceAreaLayer, type AreaControl } from "./property/useServiceAreas";
import { useSurveyLayer } from "./property/useSurveyLayer";
import type { MapMarks } from "./property/SurveyMarks";
import type { MapWater } from "./property/HydroLayers";
import { displayEvidence,FLOOD_LAYERS,PROPERTY_LAYERS, type PropertyLayer } from "@/lib/property-layers";
import type { Assessment } from "@/lib/sites/types";
import type { FeatureCollection } from "geojson";
import type { Place, Address, AddressSelection } from "@/lib/geo-engine";
import { createGoogleMapsStyle, MapLayerMode, SatelliteVintage } from "@/lib/google-maps-style";
import { registerAiSatelliteProtocol } from "@/lib/ml-satellite-enhancer";
import { RealRoofLayer, type MeshStatus } from "@/lib/real-roof-layer";
import {
  Layers,
  Box,
  Crosshair,
  X,
  Scan,
  Trees,
  RotateCw,
  RotateCcw,
  Utensils,
  Coffee,
  ShoppingBag,
  MapPin,
} from "lucide-react";
import SceneMapOverlay from "@/components/scenes/SceneMapOverlay";
import dynamic from "next/dynamic";
import type { Site } from "@/lib/studio-site";
import type { AerialRoof, Deep3DBuildingData } from "@/lib/deep-3d-model";
import { aerialName, propertyRoof, type SelectedRoof } from "@/lib/property-roof";
import { buildingSurface, planArea } from "@/lib/roof-surface";
import { findAddressRoof, loadAddressRoofs } from "@/lib/address-roofs";
import type { AddressRoofRecord } from "@/lib/address-roofs";
import { crmClient, ROOF_BOX_LABEL } from "@/lib/crm-client";
import type { CrmDrawKind } from "@/lib/crm-client";
import { FeatureKind } from "@/gen/crm/v1/crm_pb";

const BoundaryEditor = dynamic(() => import("./property/BoundaryEditor"), { ssr: false });
const Deep3DStudio = dynamic(() => import("@/components/Deep3DStudio"), { ssr: false });

interface MapComponentProps {
  selectedLocation: { lat: number; lon: number } | null;
  onLocationSelect: AddressSelection;
  selectedAddress?: Address | null;
  explicitId?: number;
  sharedPin?: boolean;
  unitAddress?: Address;
  propertyOutlines?: FeatureCollection;
  pinCheck?: import("@/lib/pin-check").SitePinCheck;
  comparison?: Assessment;
  waterMap?: MapWater;
  marks?: MapMarks;
  serviceAreas?: AreaControl;
  drains?: DrainControl;
  surroundings?: SurroundingsControl;
  ground?: GroundControl;
  checks?: MapChecks;
  elevation?: import("@/lib/elevation").SiteElevation;
  aerialRoof?: AerialRoof;
  canopyScene?: string;
  currentRoof?: SelectedRoof | null;
  onRoofReady?: (roof: SelectedRoof | null) => void;
  hiddenLayers?: PropertyLayer[];
  lookupPending?: boolean;
  nearbyPlaces: Place[];
  nearbyAddresses: Address[];
  showPois: boolean;
  showAddresses: boolean;
  showHomes?: boolean;
  isDarkMode?: boolean;
  onToggleTheme?: () => void;
  onQuickFilter?: (category: string) => void;
  isDeep3DStudioOpen?: boolean;
  inspectPhoto?: boolean;
  setIsDeep3DStudioOpen?: (open: boolean) => void;
  crmDraw?: { kind: CrmDrawKind | "scene" } | null;
  onRequestScene?: () => void;
  crmEdit?: { id: bigint; geojson: string } | null;
  onCrmEditSave?: (geojson: string) => Promise<void>;
  onCrmEditCancel?: () => void;
  onCrmDrawComplete?: (ring: [number, number][]) => void;
  onCrmDrawCancel?: () => void;
  /** CRM target address whose saved roof-box proposals render persistently. */
  proposalAddressId?: bigint | null;
  /** Bump to refetch proposals after saves/deletes. */
  proposalRefresh?: number;
}

function ringContains(lon: number, lat: number, ring: [number, number][]): boolean {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [xi, yi] = ring[i];
    const [xj, yj] = ring[j];
    if (
      yi > lat !== yj > lat &&
      lon < ((xj - xi) * (lat - yi)) / (yj - yi || 1e-12) + xi
    ) {
      inside = !inside;
    }
  }
  return inside;
}

function lngLatToMetres(lon: number, lat: number, refLon: number, refLat: number) {
  const cosLat = Math.cos((refLat * Math.PI) / 180);
  return [(lon - refLon) * 111320 * cosLat, (lat - refLat) * 111320] as [number, number];
}

/** Axis-aligned rectangle corners (SW, SE, NE, NW) from two drag corners. */
export function rectCorners(
  a: [number, number],
  b: [number, number]
): [number, number][] {
  const minLon = Math.min(a[0], b[0]);
  const maxLon = Math.max(a[0], b[0]);
  const minLat = Math.min(a[1], b[1]);
  const maxLat = Math.max(a[1], b[1]);
  return [
    [minLon, minLat],
    [maxLon, minLat],
    [maxLon, maxLat],
    [minLon, maxLat],
  ];
}

/** Approximate ground area (m2) of a lng/lat rectangle. */
export function rectAreaM2(corners: [number, number][]): number {
  if (corners.length < 4) return 0;
  const lons = corners.map(([x]) => x);
  const lats = corners.map(([, y]) => y);
  const refLon = (Math.min(...lons) + Math.max(...lons)) / 2;
  const refLat = (Math.min(...lats) + Math.max(...lats)) / 2;
  const [x0] = lngLatToMetres(Math.min(...lons), refLat, refLon, refLat);
  const [x1] = lngLatToMetres(Math.max(...lons), refLat, refLon, refLat);
  const [, y0] = lngLatToMetres(refLon, Math.min(...lats), refLon, refLat);
  const [, y1] = lngLatToMetres(refLon, Math.max(...lats), refLon, refLat);
  return Math.max(0, (x1 - x0) * (y1 - y0));
}

function buildingFromFeature(
  polygon: [number, number][][],
  properties: Record<string, unknown>
): Deep3DBuildingData | null {
  const open = (r: [number, number][]) => r.length && r[0][0] === r.at(-1)?.[0] && r[0][1] === r.at(-1)?.[1] ? r.slice(0, -1) : r;
  const ring = open(polygon[0]);
  if (!ring || ring.length < 3) return null;
  const centroidLon = ring.reduce((sum, [x]) => sum + x / ring.length, 0);
  const centroidLat = ring.reduce((sum, [, y]) => sum + y / ring.length, 0);
  const ringMeters = ring.map(([x, y]) =>
    lngLatToMetres(x, y, centroidLon, centroidLat)
  );
  const holesMeters = polygon.slice(1).map(hole => open(hole).map(([x,y]) => lngLatToMetres(x, y, centroidLon, centroidLat)));
  const xs = ringMeters.map(([x]) => x);
  const ys = ringMeters.map(([, y]) => y);
  const widthMeters = Math.max(1, Math.max(...xs) - Math.min(...xs));
  const depthMeters = Math.max(1, Math.max(...ys) - Math.min(...ys));
  const numeric = (value: unknown, fallback = 0): number => {
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : fallback;
  };
  const height = numeric(properties.render_height ?? properties.height, 0);
  if (height < 2) return null;
  const roofTypeRaw = String(properties.roof_type ?? "hipped");
  const roofType =
    roofTypeRaw === "flat" || roofTypeRaw === "gabled" ? roofTypeRaw : "hipped";
  return {
    height,
    eaveHeight: numeric(properties.eave_height, height * 0.6),
    ridgeHeight: numeric(properties.ridge_height, height),
    roofType,
    ridgeAngle:
      properties.ridge_angle != null && Number.isFinite(Number(properties.ridge_angle))
        ? -Number(properties.ridge_angle)
        : null,
    areaM2: planArea(ringMeters, holesMeters),
    levels: properties.levels != null ? numeric(properties.levels, 0) || null : null,
    kind: properties.kind != null ? String(properties.kind) : null,
    centroid: { lat: centroidLat, lon: centroidLon },
    ringMeters,
    holesMeters,
    widthMeters,
    depthMeters,
  };
}

function findBuildingAt(
  map: maplibregl.Map,
  lon: number,
  lat: number
): Deep3DBuildingData | null {
  let features: maplibregl.GeoJSONFeature[] = [];
  try {
    features = map.querySourceFeatures("local-vector", { sourceLayer: "building" });
  } catch {
    return null;
  }
  let nearest: { distance: number; building: Deep3DBuildingData } | null = null;
  const seen = new Set<string>();
  for (const feature of features) {
    const geometry = feature.geometry as unknown as
      | { type: "Polygon"; coordinates: [number, number][][] }
      | { type: "MultiPolygon"; coordinates: [number, number][][][] };
    const polygons =
      geometry?.type === "Polygon"
        ? [geometry.coordinates]
        : geometry?.type === "MultiPolygon"
        ? geometry.coordinates
        : [];
    for (const polygon of polygons) {
      const ring = polygon[0] as unknown as [number, number][];
      if (!ring || ring.length < 3) continue;
      const cx = ring.reduce((sum, [x]) => sum + x / ring.length, 0);
      const cy = ring.reduce((sum, [, y]) => sum + y / ring.length, 0);
      const key = `${Math.round(cx * 1e5)},${Math.round(cy * 1e5)}`;
      if (seen.has(key)) continue;
      seen.add(key);
      const building = buildingFromFeature(
        polygon,
        feature.properties ?? {}
      );
      if (!building) continue;
      if (ringContains(lon, lat, ring) && !polygon.slice(1).some(hole => ringContains(lon, lat, hole))) {
        return building;
      }
      let minDistance = Infinity;
      for (const [x, y] of ring) {
        const [mx, my] = lngLatToMetres(x, y, lon, lat);
        minDistance = Math.min(minDistance, Math.hypot(mx, my));
      }
      if (!nearest || minDistance < nearest.distance) {
        nearest = { distance: minDistance, building };
      }
    }
  }
  if (nearest && nearest.distance < 35) return nearest.building;
  return null;
}

const propertyColours = ["match", ["get", "role"], ...[...PROPERTY_LAYERS,...FLOOD_LAYERS].flatMap(({ role, colour }) => [role, colour]),
  "elevation", ["to-color",["get","colour"],"#06768a"],
  "nature_strip", ["to-color", ["get", "colour"], "#009b88"], "#51627c"] as unknown as maplibregl.ExpressionSpecification;

function cameraParam(key: string, fallback: number, max: number) {
  if (typeof window === "undefined") return fallback;
  const raw = new URLSearchParams(window.location.search).get(key);
  const value = Number(raw);
  return raw && value >= 0 && value <= max ? value : fallback;
}

export default function MapComponent({
  selectedLocation,
  onLocationSelect,
  selectedAddress,
  explicitId,
  sharedPin = false,
  unitAddress,
  propertyOutlines,
  pinCheck,
  comparison,
  waterMap,
  marks,
  serviceAreas,
  drains,
  surroundings,
  ground,
  checks,
  elevation,
  aerialRoof,
  canopyScene,
  currentRoof,
  onRoofReady,
  hiddenLayers,
  lookupPending,
  nearbyPlaces,
  nearbyAddresses,
  showPois,
  showAddresses,
  showHomes,
  isDarkMode: externalDarkMode,
  onToggleTheme: externalToggleTheme,
  onQuickFilter,
  isDeep3DStudioOpen: externalDeep3DOpen,
  inspectPhoto = false,
  setIsDeep3DStudioOpen: externalSetDeep3DOpen,
  crmDraw,
  onRequestScene,
  crmEdit,
  onCrmEditSave,
  onCrmEditCancel,
  onCrmDrawComplete,
  onCrmDrawCancel,
  proposalAddressId,
  proposalRefresh,
}: MapComponentProps) {
  const mapContainerRef = useRef<HTMLDivElement>(null);
  const mapInstanceRef = useRef<maplibregl.Map | null>(null);
  const roofLayerRef = useRef<RealRoofLayer | null>(null);
  const [sceneMap, setSceneMap] = useState<maplibregl.Map | null>(null);
  const addressRecordsRef = useRef<AddressRoofRecord[]>([]);
  const crmDrawRef = useRef<{ kind: CrmDrawKind | "scene" } | null>(null);
  const crmEditRef = useRef(false);
  const draftRingRef = useRef<[number, number][]>([]);
  const onCrmDrawCompleteRef = useRef<((ring: [number, number][]) => void) | undefined>(undefined);
  const onCrmDrawCancelRef = useRef<(() => void) | undefined>(undefined);
  const clearDraftRef = useRef<(() => void) | null>(null);
  const finishDraftRef = useRef<(() => void) | null>(null);
  const undoPointRef = useRef<(() => void) | null>(null);
  const cancelBoxRef = useRef<(() => void) | null>(null);
  const lastClickRef = useRef<{ time: number; x: number; y: number } | null>(null);
  const [draftPoints, setDraftPoints] = useState(0);
  // Roof-box proposal drag state (draw kind "box"): anchor corner + live area.
  const boxAnchorRef = useRef<[number, number] | null>(null);
  const [boxAreaM2, setBoxAreaM2] = useState(0);
  const [boxIssue, setBoxIssue] = useState("");
  // Saved roof-box proposals (CRM OBJECT features) for the target address.
  const proposalsRef = useRef<
    {
      type: "Feature";
      properties: { label: string };
      geometry: { type: "Polygon"; coordinates: number[][][] };
    }[]
  >([]);
  const renderProposalsRef = useRef<(() => void) | null>(null);

  // A scene capture temporarily needs a flat aerial view. Keep the user's choices intact.
  const capturing = crmDraw?.kind === "scene";
  const [basemap, setLayerMode] = useState<MapLayerMode>("streets");
  const [editAerial, setEditAerial] = useState(true);
  const layerMode = capturing ? "satellite"
    : crmEdit ? editAerial ? "satellite" : externalDarkMode ? "dark" : "streets"
    : basemap === "satellite" || basemap === "topography" ? basemap
    : externalDarkMode === undefined ? basemap : externalDarkMode ? "dark" : "streets";
  const [satelliteVintage, setSatelliteVintage] = useState<SatelliteVintage>("google-latest");
  const controls = useMapDisplay();
  const { display } = controls;
  const [reviewing, setReviewing] = useState(false);
  const [meshes, setMeshes] = useState<MeshStatus>();
  const [override, setOverride] = useState<{ address: Address; source: "aerial" | "correction" }>();
  const roofSource = override && override.address === selectedAddress ? override.source : null;
  const [enableAiSatellite, setEnableAiSatellite] = useState(false);
  const [enableLoD2Houses, setEnableLoD2Houses] = useState(true);
  const [enableRooflines, setEnableRooflines] = useState(false);
  const [flatTrees, setFlatTrees] = useState(true);
  const [isLayersMenuOpen, setIsLayersMenuOpen] = useState(false);
  const [studioSite, setStudioSite] = useState<Site | null>(null);
  const [studioCrowns, setStudioCrowns] = useState(false);
  const [inspectAerial, setInspectAerial] = useState(false);

  // Deep 3D Studio modal state
  const [internalDeep3DOpen, setInternalDeep3DOpen] = useState(false);
  const isDeep3DOpen = externalDeep3DOpen !== undefined ? externalDeep3DOpen : internalDeep3DOpen;
  const setIsDeep3DOpen = externalSetDeep3DOpen || setInternalDeep3DOpen;

  // 3D Tilt state (Default to 3D perspective ON so buildings and trees are immediately visible)
  const [is3DMode, setIs3DMode] = useState(() => cameraParam("pitch", 50, 60) !== 0);
  const [mapUnavailable, setMapUnavailable] = useState(false);
  const [mapAttempt, setMapAttempt] = useState(0);
  const layerButton = useRef<HTMLButtonElement>(null);
  const layerMenu = useRef<HTMLElement>(null);
  const drawing = Boolean(crmDraw || crmEdit);
  const extrude = is3DMode && !drawing;
  const visibleElevation = !drawing && !reviewing && !lookupPending && !hiddenLayers?.includes("elevation")
    ? elevation : undefined;
  const groundLayer=!drawing && !reviewing && !lookupPending && ground?.data && ground.data.uuid===selectedAddress?.uuid ? ground : undefined;
  const checkLayer=!drawing && !reviewing && !lookupPending && checks?.data && checks.data.address.uuid === selectedAddress?.uuid ? checks : undefined;
  const streetSection=groundLayer?.options.section && groundLayer.data?.section;
  const focusGround=!!(streetSection || (groundLayer?.options.runoff && groundLayer.data?.runoff));
  const { status:terrain, retry:retryTerrain } = useMapTerrain(sceneMap, roofLayerRef, focusGround ? elevation : visibleElevation, extrude,
    !!visibleElevation && !streetSection);
  const area = useNeighbourhood(sceneMap, (extrude || isDeep3DOpen) && !reviewing && !drawing && !lookupPending,
    canopyScene, aerialRoof?.photo.scene);
  const data = reviewing || lookupPending ? null : area.data;
  const busy = !reviewing && (lookupPending || area.phase === "pending" || (!!data && meshes?.data !== data));
  const simpleBuildings = !enableLoD2Houses && display.kinds.includes("building");
  const simpleTrees = display.kinds.includes("tree") && (reviewing || area.phase === "overview" ||
    (area.phase === "error" && !data) || meshes?.failed || (area.phase === "ready" && !data?.captures.length));

  useEffect(() => {
    if (!isLayersMenuOpen) return;
    const outside = (event: PointerEvent) => {
      const element = event.target as Node;
      if (!layerMenu.current?.contains(element) && !layerButton.current?.contains(element)) setIsLayersMenuOpen(false);
    };
    const escape = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      setIsLayersMenuOpen(false);
      layerButton.current?.focus();
    };
    window.addEventListener("pointerdown", outside);
    window.addEventListener("keydown", escape);
    return () => {
      window.removeEventListener("pointerdown", outside);
      window.removeEventListener("keydown", escape);
    };
  }, [isLayersMenuOpen]);

  const tileServiceUrl = process.env.NEXT_PUBLIC_GEO_SERVICE_URL || "http://localhost:8085";

  // Register AI Satellite Protocol and a bundle-safe MapLibre worker once
  useEffect(() => {
    maplibregl.setWorkerUrl("/maplibre/maplibre-gl-worker.mjs");
    registerAiSatelliteProtocol(maplibregl);
  }, []);

  // Keep drawing refs in sync with props
  useEffect(() => {
    crmDrawRef.current = crmDraw ?? null;
    crmEditRef.current = Boolean(crmEdit);
    onCrmDrawCompleteRef.current = onCrmDrawComplete;
    onCrmDrawCancelRef.current = onCrmDrawCancel;
  }, [crmDraw, crmEdit, onCrmDrawComplete, onCrmDrawCancel]);

  // Ensure the real roof-mesh layer is attached and rebuilt from vector tiles
  const focusRoof = useRef<SelectedRoof | null>(null);
  const ensureRoofLayerRef = useRef<() => void>(() => {});
  const retryLayer = useCallback(() => ensureRoofLayerRef.current(), []);
  const ensureRoofLayer = useCallback(() => {
    const map = mapInstanceRef.current;
    if (!map) return;

    if (!roofLayerRef.current) {
      roofLayerRef.current = new RealRoofLayer();
      roofLayerRef.current.onModels = setMeshes;
    }
    roofLayerRef.current.setRooflines(enableRooflines);
    roofLayerRef.current.setAddressRecords(addressRecordsRef.current);
    roofLayerRef.current.setSelection(focusRoof.current);
    roofLayerRef.current.setNeighbourhood(data);
    roofLayerRef.current.setDisplay({
      ...display, texture: display.texture && layerMode === "satellite",
      treePhotos: display.treePhotos && layerMode === "satellite",
      sun: { ...display.sun, shadows: !reviewing && !!data?.captures.length &&
        (layerMode === "satellite" ? display.satelliteShadows : display.sun.shadows) },
      kinds: enableLoD2Houses ? display.kinds : display.kinds.filter(k => k !== "building"),
    });

    if (roofLayerRef.current.isVisible !== extrude) roofLayerRef.current.setVisible(extrude);
    map.off("idle", retryLayer);
    // The roof worker uses local property records. Waiting for isStyleLoaded
    // also waits for every base tile, which can hide an already available roof.
    const detached = !map.getLayer(roofLayerRef.current.id);
    if (detached && !map.getStyle()) return;
    if (detached) {
      try {
        map.addLayer(roofLayerRef.current);
      } catch (err) {
        console.warn("Could not attach real roof layer:", err);
        map.once("idle", retryLayer);
        return;
      }
    }

    if (detached && extrude) roofLayerRef.current.rebuild();
    for (const [id, enabled] of [["tree-3d-vector", simpleTrees], ["building-3d-vector", simpleBuildings]] as const) {
      const visibility = extrude && enabled ? "visible" : "none";
      if (map.getLayer(id) && map.getLayoutProperty(id, "visibility") !== visibility) {
        map.setLayoutProperty(id, "visibility", visibility);
      }
    }
  }, [extrude, reviewing, enableLoD2Houses, enableRooflines, data, display, layerMode, simpleBuildings, simpleTrees, retryLayer]);

  useEffect(() => {
    ensureRoofLayerRef.current = ensureRoofLayer;
  }, [ensureRoofLayer]);

  const evidence=React.useMemo(()=>displayEvidence(propertyOutlines,comparison),[propertyOutlines,comparison]);
  const waterControl=drawing || reviewing || lookupPending ? undefined : waterMap;
  const visibleWater=waterControl?.view;
  const visibleContext=drawing || reviewing || lookupPending ? undefined : surroundings;
  const visibleDrains=drawing || reviewing || lookupPending ? undefined : drains;
  const currentPopup = useRef<maplibregl.Popup | null>(null);
  useEffect(() => {
    // Survey popups are tied to their pin and UFI in useSurveyLayer.
    // A slower Hydro response must not dismiss a linked mark on arrival.
    if (currentPopup.current?.getElement()?.querySelector(".map-mark-info, .map-drain-info")) return;
    currentPopup.current?.remove();
    currentPopup.current = null;
  }, [selectedAddress, visibleWater, hiddenLayers, layerMode, drawing, extrude, display.kinds, display.historicalHeights, reviewing, roofSource]);
  const inspect = useEffectEvent((map: maplibregl.Map, event: maplibregl.MapMouseEvent) => {
    currentPopup.current?.remove();
    if(pickCheck(map,event,checkLayer) || pickGround(map,event,groundLayer) || pickDrain(map,event,visibleDrains) || pickContext(map,event,visibleContext))return true;
    const openStudio = (role: PropertyLayer) => {
      setStudioCrowns(role === "canopy");
      setInspectAerial(role === "aerial_roof");
      setIsDeep3DOpen(true);
    };
    const model = !reviewing && !lookupPending && roofLayerRef.current?.pick(event.point.x, event.point.y);
    if (model && model.canopyPatch && visibleWater && selectedAddress) {
      const water = hydroPopup(map,event,visibleWater,selectedAddress,waterControl?.select);
      if (water) { currentPopup.current = water; return true; }
    }
    if (model) {
      const crown = model.kind === "tree" && selectedAddress ? propertyOutlines?.features.find(({ properties: p }) =>
        p?.role === "canopy" && p.scene === model.scene && p.id === model.id)?.properties : null;
      currentPopup.current = modelPopup(map, event, model, () => {
        if (crown) openStudio("canopy");
        else if (model.selected) openStudio("building");
        else if (model.address && model.pin) onLocationSelect(model.pin.lat, model.pin.lon, model.address, model.pin);
      }, crown);
      return true;
    }
    if (!selectedAddress || !evidence || lookupPending) return false;
    currentPopup.current = (visibleWater && hydroPopup(map,event,visibleWater,selectedAddress,waterControl?.select)) ??
      outlinePopup(map, event, evidence, selectedAddress, openStudio, visibleElevation?.version);
    return Boolean(currentPopup.current);
  });

  const styleInitializedRef = useRef(false);
  const selectPoint = useEffectEvent((lat: number, lon: number) => onLocationSelect(lat, lon));
  // Snapshot the current camera and style when a WebGL context is actually created.
  // Later prop changes update that same map via the effects below.
  const mountMap = useEffectEvent((container: HTMLDivElement) => {

    const initialLat = selectedLocation?.lat ?? -37.79044; // Default: 27 Cambridge Rd, Mooroolbark VIC
    const initialLon = selectedLocation?.lon ?? 145.31252;

    const style = createGoogleMapsStyle(
      tileServiceUrl,
      layerMode,
      extrude,
      enableAiSatellite,
      satelliteVintage,
      !extrude && flatTrees,
      true
    );

    const pitch = cameraParam("pitch", 50, 60);
    let map: maplibregl.Map;
    try {
      map = new maplibregl.Map({
        container, style,
        center: [initialLon, initialLat],
        zoom: cameraParam("zoom", propertyZoom(container), 22),
        pitch,
        bearing: pitch ? -24 : 0,
        attributionControl: false,
        canvasContextAttributes: { antialias: true },
      });
    } catch {
      setMapUnavailable(true);
      return;
    }
    // Enabling several sources can wrap the attribution across multiple lines.
    // Keep the layer controls clear of the rendered credits at every map width.
    const resize = new ResizeObserver(entries => {
      for (const entry of entries) {
        if (entry.target === container) map.resize();
        else {
          const height = entry.borderBoxSize?.[0]?.blockSize ?? entry.target.getBoundingClientRect().height;
          container.parentElement?.style.setProperty("--map-credits", Math.ceil(height) + "px");
        }
      }
    });
    resize.observe(container);

    // Add navigation controls (Zoom + Bearing)
    map.addControl(new maplibregl.NavigationControl({ showCompass: true, visualizePitch: true }), "bottom-right");
    map.addControl(
      new maplibregl.AttributionControl({
        compact: true,
      }),
      "bottom-left"
    );

    const credits = container.querySelector(".maplibregl-ctrl-attrib");
    if (credits) resize.observe(credits);

    // Map click handler: show AI uplift metadata for buildings/trees, else reverse geocode
    map.on("click", (e) => {
      if (crmDrawRef.current || crmEditRef.current) return;
      if (map.getLayer("scene-review-fill") && map.queryRenderedFeatures(e.point, { layers: ["scene-review-fill"] }).length) return;
      if (inspect(map, e)) return;
      const upliftLayers = [
        "building-3d-vector",
        "building-2d",
        "tree-3d-vector",
        "tree-2d",
      ].filter((layerId) => map.getLayer(layerId));
      const features = upliftLayers.length
        ? map.queryRenderedFeatures(e.point, { layers: upliftLayers })
        : [];
      if (features.length > 0) {
        selectPoint(e.lngLat.lat, e.lngLat.lng);
        const props = features[0].properties ?? {};
        const isTree = String(props.kind ?? "") === "tree";
        const height = Number(props.render_height ?? props.height ?? 0);
        const area = Number(props.area_m2 ?? 0);
        const levels =
          Number(props.levels ?? 0) ||
          (height > 0 ? Math.max(1, Math.round(height / 3.1)) : 0);
        const source = String(props.source ?? "ai");
        const roofType = String(props.roof_type ?? "");
        const eaveHeight = Number(props.eave_height ?? 0);
        const ridgeHeightValue = Number(props.ridge_height ?? height);
        const sourceLabel =
          source === "osm"
            ? "OpenStreetMap"
            : source === "osm+ml"
            ? "OSM + AI height"
            : "AI (imagery + topography)";
        const content = document.createElement("div");
        content.className = "map-feature-info";
        const title = document.createElement("strong");
        title.textContent = isTree ? "Tree canopy" : "Building footprint";
        content.append(title);
        const measurements = [
          sourceLabel,
          height > 0 && `Estimated height ${height.toFixed(1)} m`,
          !isTree && roofType && `Roof model ${roofType}`,
          !isTree && eaveHeight > 0 && `Eave ${eaveHeight.toFixed(1)} m, ridge ${ridgeHeightValue.toFixed(1)} m`,
          !isTree && levels > 0 && `Estimated floors ${levels}`,
          area > 0 && `Footprint ${area.toFixed(0)} m²`,
          !isTree && area > 0 && height > 0 && `Estimated volume ${(area * height).toFixed(0)} m³`,
        ];
        for (const value of measurements) {
          if (!value) continue;
          const line = document.createElement("p");
          line.textContent = value;
          content.append(line);
        }
        new maplibregl.Popup({ offset: 14 })
          .setLngLat(e.lngLat)
          .setDOMContent(content)
          .addTo(map);
        return;
      }
      selectPoint(e.lngLat.lat, e.lngLat.lng);
    });

    // CRM boundary drawing mode: click adds vertices, double-click finishes
    const ensureDraftLayers = () => {
      if (map.getSource("crm-draft")) return;
      map.addSource("crm-draft", {
        type: "geojson",
        data: { type: "FeatureCollection", features: [] },
      });
      map.addLayer({
        id: "crm-draft-fill",
        type: "fill",
        source: "crm-draft",
        paint: { "fill-color": "#38bdf8", "fill-opacity": 0.25 },
      });
      map.addLayer({
        id: "crm-draft-line",
        type: "line",
        source: "crm-draft",
        paint: { "line-color": "#0284c7", "line-width": 2.5 },
      });
      map.addLayer({
        id: "crm-draft-points", source: "crm-draft", type: "circle",
        paint: { "circle-radius": 5, "circle-color": "#03657e", "circle-stroke-width": 2, "circle-stroke-color": "#fff" },
      });
    };
    const renderDraft = () => {
      const ring = draftRingRef.current;
      setDraftPoints(ring.length);
      if (!map.getStyle()) return;
      ensureDraftLayers();
      const features =
        ring.length >= 3
          ? [
              {
                type: "Feature" as const,
                properties: {},
                geometry: {
                  type: "Polygon" as const,
                  coordinates: [[...ring, ring[0]]],
                },
              },
            ]
          : ring.length >= 2
          ? [
              {
                type: "Feature" as const,
                properties: {},
                geometry: { type: "LineString" as const, coordinates: ring },
              },
            ]
          : [];
      const source = map.getSource("crm-draft") as maplibregl.GeoJSONSource | undefined;
      const data: FeatureCollection = { type: "FeatureCollection", features };
      if (ring.length) data.features.push({ type: "Feature", properties: {}, geometry: { type: "MultiPoint", coordinates: ring } });
      source?.setData(data);
    };
    const clearDraft = () => {
      draftRingRef.current = [];
      lastClickRef.current = null;
      setDraftPoints(0);
      const source = map.getSource("crm-draft") as maplibregl.GeoJSONSource | undefined;
      source?.setData({ type: "FeatureCollection", features: [] } as FeatureCollection);
    };
    clearDraftRef.current = clearDraft;
    const undoPoint = () => {
      lastClickRef.current = null;
      setBoxIssue("");
      draftRingRef.current = draftRingRef.current.slice(0, -1);
      renderDraft();
    };
    undoPointRef.current = undoPoint;
    const finishDraft = () => {
      const ring = draftRingRef.current;
      if (!ring.length) return;
      const issue = boundaryIssue({ type: "Polygon", parts: [[ring]] });
      if (issue) { setBoxIssue(issue); return; }
      clearDraft();
      onCrmDrawCompleteRef.current?.(ring);
    };
    finishDraftRef.current = finishDraft;
    map.on("click", e => {
      if (!crmDrawRef.current || ["box", "scene"].includes(crmDrawRef.current.kind)) return;
      const ring = draftRingRef.current;
      const previous = lastClickRef.current;
      const now = Date.now();
      // Preserve the first click of the final double-click. The second ends the ring.
      const doubleClick = previous && now - previous.time < 400 &&
        Math.hypot(e.point.x - previous.x, e.point.y - previous.y) < 10;
      if (doubleClick || (ring.length >= 3 && map.project(ring[0]).dist(e.point) < 10)) {
        finishDraft();
        return;
      }
      lastClickRef.current = { time: now, x: e.point.x, y: e.point.y };
      setBoxIssue("");
      draftRingRef.current = [...ring, [e.lngLat.lng, e.lngLat.lat]];
      renderDraft();
    });
    // Roof-box proposal mode: press-drag-release draws an axis-aligned
    // rectangle, completed as a 4-corner ring (SW, SE, NE, NW). Reuses the
    // crm-draft source for the live preview and the standard draw-complete
    // pipeline for saving.
    const inBoxMode = () => crmDrawRef.current?.kind === "box" || crmDrawRef.current?.kind === "scene";
    const cancelBox = () => {
      if (boxAnchorRef.current) map.dragPan.enable();
      boxAnchorRef.current = null;
      setBoxAreaM2(0);
      setBoxIssue("");
    };
    cancelBoxRef.current = cancelBox;
    const startBox = (event: maplibregl.MapMouseEvent | maplibregl.MapTouchEvent) => {
      if (!inBoxMode()) return;
      event.preventDefault();
      setBoxIssue("");
      boxAnchorRef.current = [event.lngLat.lng, event.lngLat.lat];
      map.dragPan.disable();
    };
    const previewBox = (event: maplibregl.MapMouseEvent | maplibregl.MapTouchEvent) => {
      const anchor = boxAnchorRef.current;
      if (!anchor || !inBoxMode()) return;
      const corners = rectCorners(anchor, [event.lngLat.lng, event.lngLat.lat]);
      draftRingRef.current = corners;
      renderDraft();
      setBoxAreaM2(rectAreaM2(corners));
    };
    const endBox = (event: maplibregl.MapMouseEvent | maplibregl.MapTouchEvent) => {
      const anchor = boxAnchorRef.current;
      if (!anchor || !inBoxMode()) return;
      if (event.type === "touchend" && event.originalEvent.cancelable) event.originalEvent.preventDefault();
      const corners = rectCorners(anchor, [event.lngLat.lng, event.lngLat.lat]);
      cancelBox();
      clearDraft();
      if (crmDrawRef.current?.kind === "scene") {
        const issue = regionIssue([...corners[0], ...corners[2]]);
        if (issue) { setBoxIssue(issue); return; }
      } else if (rectAreaM2(corners) < 4) {
        setBoxIssue("Drag a larger box to include the roof.");
        return;
      }
      onCrmDrawCompleteRef.current?.(corners);
    };
    const abandonBox = () => {
      if (!boxAnchorRef.current) return;
      cancelBox();
      clearDraft();
    };
    map.on("mousedown", event => {
      if (event.originalEvent.button === 0) startBox(event);
      if (crmDrawRef.current && event.originalEvent.button === 2) {
        cancelBox();
        clearDraft();
        onCrmDrawCancelRef.current?.();
      }
    });
    map.on("mousemove", previewBox);
    map.on("mouseup", endBox);
    map.on("touchstart", event => {
      if (event.points.length === 1) startBox(event);
      else abandonBox();
    });
    map.on("touchmove", previewBox);
    map.on("touchend", endBox);
    map.on("touchcancel", abandonBox);
    map.getCanvas().addEventListener("mouseleave", abandonBox);
    window.addEventListener("blur", abandonBox);
    const onDrawKeyDown = (event: KeyboardEvent) => {
      if (!crmDrawRef.current || event.defaultPrevented) return;
      if (event.key === "Escape") {
        cancelBox();
        clearDraft();
        onCrmDrawCancelRef.current?.();
      } else if (!inBoxMode()) {
        if (event.key === "Backspace" || ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z")) {
          event.preventDefault();
          undoPoint();
        } else if (event.key === "Enter" && !(event.target as HTMLElement).closest?.("button")) {
          event.preventDefault();
          finishDraft();
        }
      }
    };
    window.addEventListener("keydown", onDrawKeyDown);

    // Saved roof-box proposals: dashed magenta outlines from proposalsRef
    // (repainted on idle so style reloads don't drop them).
    const renderProposals = () => {
      if (!map.isStyleLoaded()) return;
      if (!map.getSource("crm-proposals")) {
        map.addSource("crm-proposals", {
          type: "geojson",
          data: { type: "FeatureCollection", features: [] },
        });
        map.addLayer({
          id: "crm-proposals-fill",
          type: "fill",
          source: "crm-proposals",
          paint: { "fill-color": "#f0abfc", "fill-opacity": 0.12 },
        });
        map.addLayer({
          id: "crm-proposals-line",
          type: "line",
          source: "crm-proposals",
          paint: {
            "line-color": "#e879f9",
            "line-width": 2.5,
            "line-dasharray": [2, 1.5],
          },
        });
      }
      const source = map.getSource("crm-proposals") as maplibregl.GeoJSONSource | undefined;
      source?.setData({
        type: "FeatureCollection",
        features: proposalsRef.current,
      } as FeatureCollection);
    };
    renderProposalsRef.current = renderProposals;

    // Load initial 3D layers and rebuild roof meshes after panning settles
    map.on("style.load", () => {
      ensureRoofLayerRef.current();
    });
    let roofsNeedRefresh = true;
    map.on("moveend", () => { roofsNeedRefresh = true; });
    map.on("pitchend", event => {
      if (event.originalEvent && !crmDrawRef.current && !crmEditRef.current) setIs3DMode(map.getPitch() > 0);
    });
    map.on("sourcedata", event => { if (event.sourceId === "local-vector" && event.isSourceLoaded) roofsNeedRefresh = true; });
    map.on("idle", () => {
      if (draftRingRef.current.length && !map.getSource("crm-draft")) renderDraft();
      const roofLayer = roofLayerRef.current;
      if (!roofLayer || !map.getLayer(roofLayer.id)) {
        ensureRoofLayerRef.current();
        return;
      }
      if (roofsNeedRefresh) { roofsNeedRefresh = false; roofLayer.rebuild(); }
      if (!map.getSource("crm-proposals")) renderProposals();
    });

    mapInstanceRef.current = map;
    setSceneMap(map);
    // Headless tooling hook (scripts/map-shot.mjs) for deterministic camera shots.
    (window as unknown as { __addrMap?: typeof map }).__addrMap = map;

    return () => {
      window.removeEventListener("keydown", onDrawKeyDown);
      window.removeEventListener("blur", abandonBox);
      map.getCanvas().removeEventListener("mouseleave", abandonBox);
      resize.disconnect();
      delete (window as Window & { __addrMap?: maplibregl.Map }).__addrMap;
      mapInstanceRef.current = null;
      // MapLibre removes the whole style on teardown. Release the custom
      // renderer and queued frames before the map loses its WebGL context.
      roofLayerRef.current?.onRemove();
      roofLayerRef.current = null;
      map.remove();
      styleInitializedRef.current = false;
    };
  });

  useEffect(() => {
    const container = mapContainerRef.current;
    if (!container) return;
    let dispose: (() => void) | undefined;
    const frame = requestAnimationFrame(() => { dispose = mountMap(container); });
    return () => {
      cancelAnimationFrame(frame);
      dispose?.();
    };
  }, [mapAttempt]);

  useEffect(() => {
    if (!sceneMap || !crmDraw) return;
    const pitch = sceneMap.getPitch(), bearing = sceneMap.getBearing();
    sceneMap.jumpTo({ pitch: 0, bearing: 0 });
    sceneMap.getCanvas().style.cursor = "crosshair";
    sceneMap.doubleClickZoom.disable();
    return () => {
      if (mapInstanceRef.current !== sceneMap) return;
      sceneMap.getCanvas().style.cursor = "";
      sceneMap.doubleClickZoom.enable();
      clearDraftRef.current?.();
      cancelBoxRef.current?.();
      sceneMap.jumpTo({ pitch, bearing });
    };
  }, [sceneMap, crmDraw]);

  // Fetch saved roof-box proposals for the CRM target address (rendered by
  // renderProposals; failures clear silently, e.g. CRM unreachable).
  useEffect(() => {
    if (proposalAddressId == null) {
      proposalsRef.current = [];
      renderProposalsRef.current?.();
      return;
    }
    let cancelled = false;
    crmClient
      .getAddressCrm({ addressId: proposalAddressId })
      .then((response) => {
        if (cancelled) return;
        const features: typeof proposalsRef.current = [];
        for (const feature of response.features) {
          if (feature.kind !== FeatureKind.OBJECT) continue;
          if (!(feature.label ?? "").startsWith(ROOF_BOX_LABEL)) continue;
          try {
            const geometry = JSON.parse(feature.geometryJson) as {
              type?: string;
              coordinates?: number[][][];
            };
            if (geometry?.type !== "Polygon" || !geometry.coordinates?.[0]) continue;
            features.push({
              type: "Feature",
              properties: { label: feature.label ?? "" },
              geometry: { type: "Polygon", coordinates: geometry.coordinates },
            });
          } catch {
            continue;
          }
        }
        proposalsRef.current = features;
        renderProposalsRef.current?.();
      })
      .catch(() => {
        if (!cancelled) {
          proposalsRef.current = [];
          renderProposalsRef.current?.();
        }
      });
    return () => {
      cancelled = true;
    };
  }, [proposalAddressId, proposalRefresh]);

  // Update style when layer mode, 3D toggles, or satellite settings change
  useEffect(() => {
    const map = mapInstanceRef.current;
    if (!map) return;
    if (!styleInitializedRef.current) {
      styleInitializedRef.current = true;
      return;
    }

    map.setStyle(
      createGoogleMapsStyle(
        tileServiceUrl,
        layerMode,
        extrude,
        enableAiSatellite,
        satelliteVintage,
        !extrude && flatTrees,
        true
      )
    );
    map.once("idle", () => {
      ensureRoofLayerRef.current();
    });
  }, [sceneMap, layerMode, extrude, enableAiSatellite, satelliteVintage, flatTrees, tileServiceUrl]);

  // Rebuild the roof mesh layer when visibility toggles
  useEffect(() => {
    ensureRoofLayer();
  }, [ensureRoofLayer]);

  useEffect(() => {
    if (!sceneMap) return;
    const data: FeatureCollection = {
      type: "FeatureCollection",
      features: drawing ? [] : evidence?.features.filter(f => !hiddenLayers?.includes(f.properties?.role) &&
        !(streetSection && f.properties?.id==="profile-0")) ?? [],
    };
    // Only the active elevation layer makes the lot interior inspectable.
    // A normal click elsewhere must still be able to select another address.
    if (visibleElevation) {
      data.features = data.features.map(f => f.properties?.role === "property"
        ? { ...f, properties: { ...f.properties, tapGround: true } } : f);
    }
    const sourceId = "selected-property-evidence";
    const layerId = "selected-property-lines";
    let updated: maplibregl.GeoJSONSource | undefined;
    let rendering = false;
    const render = () => {
      if (rendering) return;
      const source = sceneMap.getSource(sourceId) as maplibregl.GeoJSONSource | undefined;
      if (!source && !sceneMap.getStyle()) return;
      rendering = true;
      try {
        if (!source) {
          sceneMap.addSource(sourceId, { type: "geojson", data });
          updated = sceneMap.getSource(sourceId) as maplibregl.GeoJSONSource;
        } else if (source !== updated) {
          updated = source;
          source.setData(data);
        }
        const beforeRoof = sceneMap.getLayer("real-roof-3d") ? "real-roof-3d" : undefined;
        if (!sceneMap.getLayer("selected-property-fill")) {
          sceneMap.addLayer({
            id: "selected-property-fill", type: "fill", source: sourceId,
            filter: ["all", ["!=", ["get","role"], "elevation"],
              ["any", ["!=", ["get","role"], "property"], ["has", "tapGround"]]],
            paint: { "fill-color": propertyColours,
              "fill-opacity": ["case", ["==", ["get", "role"], "property"], 0,
                ["==",["get","role"],"flood_plan"], .42, ["==",["get","role"],"flood_extent"], .44,
                ["==", ["get", "role"], "nature_strip"], .29, .10] },
          }, beforeRoof);
        }
        if (!sceneMap.getLayer(layerId)) {
          sceneMap.addLayer({
            id: layerId, type: "line", source: sourceId,
            paint: {
              "line-color": propertyColours,
              "line-width": ["case", ["==", ["get", "role"], "property"], 3.5, ["==",["get","id"],"profile-0"],3,
                ["==",["get","role"],"flood_plan"],4.5,
                ["==", ["get","role"], "elevation"],1.7,2.5],
            },
          }, beforeRoof);
        }
        // White dashes on the planning edge tell it from the flood extent without relying on colour.
        if (!sceneMap.getLayer("selected-property-planning")) {
          sceneMap.addLayer({
            id: "selected-property-planning", type: "line", source: sourceId, filter: ["==", ["get","role"], "flood_plan"],
            paint: { "line-color": "#ffffff", "line-width": 1.8, "line-dasharray": [2.4, 2.4] },
          }, beforeRoof);
        }
      } finally {
        rendering = false;
      }
    };
    render();
    // A style change can discard custom layers. Property evidence is ready even while base tiles load.
    sceneMap.on("styledata", render);
    const pointer = () => { if (!crmDrawRef.current && !crmEditRef.current) sceneMap.getCanvas().style.cursor = "pointer"; };
    const leave = () => { if (sceneMap.getCanvas().style.cursor === "pointer") sceneMap.getCanvas().style.cursor = ""; };
    sceneMap.on("mouseenter", "selected-property-fill", pointer);
    sceneMap.on("mouseleave", "selected-property-fill", leave);
    return () => {
      sceneMap.off("styledata", render);
      sceneMap.off("mouseenter", "selected-property-fill", pointer);
      sceneMap.off("mouseleave", "selected-property-fill", leave);
      leave();
    };
  }, [sceneMap, evidence, hiddenLayers, drawing, visibleElevation, streetSection]);
  const activeArea=drawing || reviewing || lookupPending ? undefined : serviceAreas;
  useServiceAreaLayer(sceneMap,activeArea?.shapes);
  const focusPin=usePinDistance(sceneMap,selectedAddress,
    drawing || reviewing || lookupPending || hiddenLayers?.includes("pin_distance") ? undefined : pinCheck,
    visibleContext?.selected?.nearestPoint);
  const activeCheck=focusPin ? pinCheck : undefined;
  useMeasurementView(sceneMap,selectedAddress,activeCheck,
    visibleContext?.request.fit ? visibleContext.selected : undefined,
    visibleWater?.selected?.distanceLine,streetSection ? undefined : visibleElevation?.profiles[0],groundLayer?.bounds);
  const focusContext=useSurroundingsLayer(sceneMap,visibleContext,selectedAddress ?? undefined,activeCheck);
  const focusDrains=useStormwaterLayer(sceneMap,visibleDrains,selectedAddress ?? undefined,currentPopup);
  useHydroLayer(sceneMap,waterControl,selectedAddress,currentPopup);
  const focusWater=!!visibleWater?.selected;
  const focusSurvey = useSurveyLayer(sceneMap, drawing || reviewing || lookupPending ? undefined : marks, selectedAddress ?? undefined, currentPopup);

  // CRM-corrected roofs are rendered by the map layer, replacing the stale
  // extracted footprints they replaced.
  useEffect(() => {
    let cancelled = false;
    loadAddressRoofs().then((records) => {
      if (cancelled) return;
      addressRecordsRef.current = records;
      roofLayerRef.current?.setAddressRecords(records);
    });
    return () => {
      cancelled = true;
    };
  }, []);

  const appliedHeight=!roofSource && checks?.uuid===selectedAddress?.uuid ? checks?.height : undefined;
  // Only the resolved address may supply a selected mesh. A new lookup clears it immediately.
  useEffect(() => {
    let cancelled = false;
    focusRoof.current = null;
    roofLayerRef.current?.setSelection(null);
    if (!selectedAddress || sharedPin || lookupPending) return;
    void loadAddressRoofs().then(records => {
      if (cancelled) return;
      const match = mapRoof(propertyRoof(selectedAddress, records, aerialRoof, propertyOutlines), selectedAddress, appliedHeight);
      if (roofSource && match?.aerial && match.correction) {
        match.building = roofSource === "aerial" ? match.aerial.building : match.correction;
        match.source = roofSource === "aerial" ? aerialName(match.aerial) : "Saved correction";
      }
      focusRoof.current = match ? { ...match, address: selectedAddress, surface: buildingSurface(match.building) } : null;
      roofLayerRef.current?.setSelection(focusRoof.current);
      onRoofReady?.(focusRoof.current);
    });
    return () => { cancelled = true; };
  }, [selectedAddress, aerialRoof, propertyOutlines, sharedPin, lookupPending, onRoofReady, roofSource, appliedHeight]);

  const studioAddressId = lookupPending ? undefined : explicitId ?? selectedAddress?.id;

  // An exact unit must never inherit a neighbouring roof. Only an unlabelled pin
  // can fall back to a nearby roof, with the actual matched address identified.
  useEffect(() => {
    if (!isDeep3DOpen || lookupPending || !selectedLocation) return;
    const map = mapInstanceRef.current;
    const { lat, lon } = selectedAddress ?? selectedLocation;
    const title = selectedAddress?.full_address ?? "Selected map location";
    const outlines = selectedAddress && !sharedPin ? propertyOutlines : undefined;
    let cancelled = false;
    void loadAddressRoofs().then(records => {
      if (cancelled) return;
      const resolved = selectedAddress && !sharedPin && selectedAddress.id === studioAddressId
        ? mapRoof(propertyRoof(selectedAddress, records, aerialRoof, outlines), selectedAddress,
          inspectAerial || inspectPhoto ? undefined : appliedHeight) : null;
      if (resolved) {
        const { aerial, correction } = resolved;
        const selected = (inspectAerial || inspectPhoto || roofSource === "aerial") && aerial
          ? { building: aerial.building, source: aerialName(aerial) }
          : roofSource === "correction" && correction ? { building: correction, source: "Saved correction" } : resolved;
        setStudioSite({ lat, lon, title, building: selected.building, source: selected.source,
          outlines, elevation, showCrowns: studioCrowns, aerial, correction, mappedSupport: resolved.mappedSupport,
          inspectPhoto: inspectPhoto && !!aerial });
        return;
      }
      const nearby = studioAddressId === undefined && !sharedPin;
      const match = nearby ? findAddressRoof(records, lon, lat, 45) : null;
      if (match) {
        setStudioSite({
          lat, lon, title: match.record.full_address, source: "Nearby roof",
          notice: "Showing a nearby roof within 45 m of the pin.",
          building: match.building, outlines, showCrowns: studioCrowns,
        });
        return;
      }
      const building = nearby && map ? findBuildingAt(map, lon, lat) : null;
      setStudioSite({
        lat, lon, title, building, outlines, elevation: sharedPin ? undefined : elevation, showCrowns: studioCrowns,
        source: building ? "Map footprint" : "Site imagery",
        notice: building ? "The model uses the mapped footprint at the pin." : sharedPin
          ? "Select an individual address before inspecting a roof at this point."
          : studioAddressId !== undefined ? "This address has no extracted 3D roof record."
          : "No building footprint was found at this location.",
      });
    });
    return () => { cancelled = true; };
  }, [isDeep3DOpen, selectedLocation, selectedAddress, studioAddressId, sharedPin, lookupPending, propertyOutlines, elevation, studioCrowns, aerialRoof, inspectAerial, inspectPhoto, roofSource, appliedHeight]);

  // Toggle 3D building perspective
  const toggle3D = () => {
    const map = mapInstanceRef.current;
    if (!map) return;
    const next3D = !is3DMode;
    setIs3DMode(next3D);
    map.easeTo({
      pitch: next3D ? 50 : 0,
      bearing: next3D ? -24 : 0,
      duration: 480,
    });
  };

  // Rotate the camera bearing (works in both 2D and 3D modes)
  const rotateMap = (deltaDegrees: number) => {
    const map = mapInstanceRef.current;
    if (!map) return;
    map.easeTo({
      bearing: map.getBearing() + deltaDegrees,
      duration: 350,
    });
  };

  // Recenter map on selected location
  const recenterMap = () => {
    const map = mapInstanceRef.current;
    if (!map || !selectedLocation) return;
    map.easeTo({
      center: [selectedLocation.lon, selectedLocation.lat],
      zoom: propertyZoom(map.getContainer()),
      duration: 450,
    });
  };

  // A reverse lookup can be many metres from its match. Only label the actual pin.
  const pinNumber=showAddresses && selectedLocation && selectedAddress && !unitAddress && !sharedPin &&
    Math.abs(selectedAddress.lat-selectedLocation.lat)<0.00001 &&
    Math.abs(selectedAddress.lon-selectedLocation.lon)<0.00001 ? addressMapLabel(selectedAddress) : undefined;

  // Changing the camera target should never replace the address marker.
  useEffect(() => {
    if (!sceneMap || !selectedLocation || drawing) return;
    const element = document.createElement("div");
    element.className = "map-selected";
    element.setAttribute("aria-hidden", "true");
    if (pinNumber) {
      const label = document.createElement("span");
      label.className = "map-selected-number";
      label.textContent = pinNumber;
      element.append(label);
    }
    const marker = new maplibregl.Marker({ element }).setLngLat([selectedLocation.lon,selectedLocation.lat]).addTo(sceneMap);
    return () => { marker.remove(); };
  }, [sceneMap, selectedLocation, drawing, pinNumber]);

  useEffect(() => {
    if (!sceneMap || !selectedLocation || drawing) return;
    const centre: [number, number] = [selectedLocation.lon, selectedLocation.lat];
    const distance = sceneMap.getCenter().distanceTo(new maplibregl.LngLat(...centre));
    if (distance > 0.2 && !focusSurvey && !focusDrains && !focusPin && !focusContext && !focusWater && !focusGround) {
      const zoom = propertyZoom(sceneMap.getContainer());
      sceneMap.easeTo({
        center: centre, duration: distance > 1500 ? 0 : 420,
        zoom: explicitId !== undefined || distance > 500 ? zoom : sceneMap.getZoom(),
      });
    }
  }, [selectedLocation, explicitId, drawing, sceneMap, focusSurvey, focusDrains, focusPin, focusContext, focusWater, focusGround]);

  function setBasemap(value: MapLayerMode) {
    setLayerMode(value);
    if (value === "dark" && !externalDarkMode || value === "streets" && externalDarkMode) externalToggleTheme?.();
  }

  return (
    <div className="map-stage" data-terrain={terrain}>
      {terrain && terrain!=="ready" && <div className="terrain-status" role="status">
        {terrain==="loading" ? "Loading terrain…" : terrain==="zoom" ? "Zoom in for terrain" :
          <>Terrain unavailable here · Level map <button type="button" onClick={retryTerrain}>Retry</button></>}
      </div>}
      <div ref={mapContainerRef} className="w-full h-full" aria-label="Property map" />
      {!mapUnavailable && <GroundLayer map={sceneMap} control={groundLayer}/>}
      {!mapUnavailable && <CheckLayer map={sceneMap} control={checkLayer}/>}
      {mapUnavailable && <div className="map-unavailable" role="status">
        <strong>The map needs WebGL.</strong><p>Check hardware acceleration. Address search and property details are still available.</p>
        <button onClick={() => { setMapUnavailable(false); setMapAttempt(n => n + 1); }}>Retry map</button>
      </div>}

      {crmEdit && onCrmEditCancel && onCrmEditSave && (
        sceneMap && !mapUnavailable ? <BoundaryEditor key={crmEdit.id.toString()} map={sceneMap} geojson={crmEdit.geojson}
          onSave={onCrmEditSave} onCancel={onCrmEditCancel} aerial={editAerial} toggleAerial={() => setEditAerial(value => !value)} />
          : <div className="map-edit-toolbar"><button onClick={onCrmEditCancel}>Return to CRM</button></div>
      )}

      {!drawing && !mapUnavailable && <>
        {sceneMap && <NearbyMarkers map={sceneMap} addresses={showAddresses ? nearbyAddresses : undefined}
          unitAddress={showAddresses ? unitAddress : undefined}
          places={showPois ? nearbyPlaces : undefined} origin={selectedLocation} selectedUuid={selectedAddress?.uuid} onSelect={onLocationSelect} />}
        {sceneMap && showHomes && <HomePins map={sceneMap} chosen={selectedLocation}/>}
        <div className="map-toolbar" role="group" aria-label="Map view">
          <div className="map-segment">
            <button type="button" aria-pressed={layerMode !== "satellite"} onClick={() => setBasemap(externalDarkMode ? "dark" : "streets")}>Map</button>
            <button type="button" title="Toggle Satellite Imagery" aria-pressed={layerMode === "satellite"}
              onClick={() => setBasemap("satellite")}>Satellite</button>
          </div>
          <div className="map-segment">
            <button type="button" onClick={toggle3D} title="Toggle 3D Buildings & Tilt Perspective"
              aria-label={is3DMode ? "Switch to 2D" : "Switch to 3D"}>{is3DMode ? "2D" : "3D"}</button>
            <button type="button" ref={layerButton} aria-label="Layers" aria-expanded={isLayersMenuOpen}
              aria-controls="map-layers" title="Choose Map Layers & Styles" onClick={() => setIsLayersMenuOpen(open => !open)}>
              <Layers size={16} /><span>Layers</span>
            </button>
          </div>
          <button type="button" className="map-studio" disabled={lookupPending} onClick={() => setIsDeep3DOpen(true)}
            title="Launch Deep 3D Satellite Studio" aria-label="Open 3D Studio">
            <Box size={16} />3D<span>Studio</span>
          </button>
        </div>
        {extrude && !reviewing && <QuickModels {...controls} busy={!!busy} overview={area.phase==="overview"}
          counts={!busy && meshes?.data === data ? meshes?.counts : undefined} />}
        {sceneMap && activeArea?.mode && selectedAddress &&
          <ServiceAreaKey key={selectedAddress.uuid} map={sceneMap} control={activeArea}
            pin={selectedAddress} pinZoom={propertyZoom(sceneMap.getContainer())} setPerspective={setIs3DMode}/>}
        <div className="map-camera" role="group" aria-label="Map camera">
          <button onClick={recenterMap} title="Recenter on active pin" aria-label="Centre on selected property"><Crosshair size={17} /></button>
          <button onClick={() => rotateMap(-30)} title="Rotate map counter-clockwise" aria-label="Rotate map left"><RotateCcw size={17} /></button>
          <button onClick={() => rotateMap(30)} title="Rotate map clockwise" aria-label="Rotate map right"><RotateCw size={17} /></button>
        </div>
        {onRequestScene && <button className="map-review" onClick={() => { setIsLayersMenuOpen(false); onRequestScene(); }}
          aria-label="Select a scene area for object review" title="Review scene area"><Scan size={16}/><span>Review scene area</span></button>}
      </>}

      {/* Keep the map sources mounted when the controls are closed. */}
      <section ref={layerMenu} id="map-layers" aria-label="Map settings" className="map-layer-menu" hidden={!isLayersMenuOpen || drawing}>
        <div className="map-menu-heading"><h2>Map layers</h2>
          <button aria-label="Close map settings" onClick={() => { setIsLayersMenuOpen(false); layerButton.current?.focus(); }}><X size={17} /></button>
        </div>
        <label>Basemap
          <select value={layerMode} onChange={event => setBasemap(event.target.value as MapLayerMode)}>
            <option value="streets">Streets</option><option value="satellite">Satellite</option>
            <option value="topography">Topography</option><option value="dark">Dark</option>
          </select>
        </label>
        {layerMode === "satellite" && <>
          <label>Imagery
            <select value={satelliteVintage} onChange={event => setSatelliteVintage(event.target.value as SatelliteVintage)}>
              <option value="google-latest">Google aerial</option><option value="google-hybrid">Google with roads</option>
              <option value="esri-recent">Esri World Imagery</option><option value="esri-wayback">Esri Wayback</option>
            </select>
          </label>
          <label><input type="checkbox" checked={enableAiSatellite} onChange={event => setEnableAiSatellite(event.target.checked)} />Enhance satellite image</label>
        </>}
        <label><input type="checkbox" checked={is3DMode} onChange={toggle3D} />3D perspective</label>
        {is3DMode && !reviewing && <>
          <ModelLayers {...controls} area={area} status={meshes} busy={!!busy} selected={currentRoof}
            onSource={source => { if (selectedAddress) setOverride({ address: selectedAddress, source }); }}
            satellite={layerMode === "satellite"} terrain={terrain==="ready"} />
          <label><input type="checkbox" checked={enableLoD2Houses} disabled={!display.kinds.includes("building")}
            onChange={event => setEnableLoD2Houses(event.target.checked)} />Pitched roofs (LoD2 3D)</label>
          <label><input type="checkbox" checked={enableRooflines} disabled={!display.kinds.includes("building") || !enableLoD2Houses}
            onChange={event => setEnableRooflines(event.target.checked)} />Experimental rooflines</label>
        </>}
        {!is3DMode && <label><input type="checkbox" checked={flatTrees} onChange={event => setFlatTrees(event.target.checked)} />Vegetation</label>}
        {sceneMap && <SceneMapOverlay map={sceneMap} roofLayer={roofLayerRef} threeDimensional={extrude}
          enabled={reviewing} setEnabled={setReviewing} onShow3D={() => {
          setIs3DMode(true); setEnableLoD2Houses(true);
          sceneMap.easeTo({ pitch: 50, bearing: -24, duration: 480 });
        }} onSelectLocation={onLocationSelect} interactive={!drawing} />}

        {/* Quick Category Filter Chips */}
        <h3>Find nearby</h3>
        <div className="map-shortcuts">{[
          { label: "Restaurants", icon: Utensils, filter: "restaurant" },
          { label: "Cafes", icon: Coffee, filter: "cafe" },
          { label: "Shopping", icon: ShoppingBag, filter: "shop" },
          { label: "Parks", icon: Trees, filter: "park" },
          { label: "Mooroolbark", icon: MapPin, coords: { lat: -37.79044, lon: 145.31252 } },
          { label: "Melbourne", icon: MapPin, coords: { lat: -37.8136, lon: 144.9631 } },
        ].map(chip => <button key={chip.label} onClick={() => {
          setIsLayersMenuOpen(false);
          if (chip.coords) onLocationSelect(chip.coords.lat, chip.coords.lon);
          else onQuickFilter?.(chip.filter);
        }}><chip.icon size={15}/>{chip.label}</button>)}</div>
      </section>

      {/* CRM boundary drawing hint */}
      {crmDraw && (
        <div className="map-edit-toolbar">
          {["box","scene"].includes(crmDraw.kind) ? (
            <span>
              {crmDraw.kind === "scene" ? "Drag to select a scene (10–250 m per side)." : "Drag a box around the roof."}
              {boxAreaM2 > 0 && <> About {boxAreaM2.toFixed(0)} m²</>}
              {boxIssue && <strong role="alert" className="block text-amber-200">{boxIssue}</strong>}
            </span>
          ) : (
            <span>
              Drawing {crmDraw.kind} boundary. {draftPoints} {draftPoints === 1 ? "point" : "points"}. Tap the first point or finish to save.
              {boxIssue && <strong role="alert" className="block text-amber-200">{boxIssue}</strong>}
            </span>
          )}
          {!["box","scene"].includes(crmDraw.kind) && (
            <>
            <button onClick={() => undoPointRef.current?.()} disabled={!draftPoints}
              className="bg-white/15 rounded-lg disabled:opacity-40">Undo point</button>
            <button
              onClick={() => finishDraftRef.current?.()}
              disabled={draftPoints < 3}
              className="px-2 py-0.5 rounded-full bg-white/20 hover:bg-white/30 disabled:opacity-40 text-[11px]"
            >
              Finish
            </button>
            </>
          )}
          <button
            onClick={() => onCrmDrawCancel?.()}
            className="px-2 py-0.5 rounded-full bg-white/20 hover:bg-white/30 text-[11px]"
          >
            Cancel
          </button>
        </div>
      )}

      {/* Deep 3D Satellite Studio Modal */}
      {isDeep3DOpen && <Deep3DStudio site={studioSite} initialVintage={satelliteVintage}
        neighbourhood={selectedAddress && !sharedPin ? data : null} mapDisplay={display}
        onClose={() => { setIsDeep3DOpen(false); setStudioSite(null); setStudioCrowns(false); setInspectAerial(false); }} />}
    </div>
  );
}
