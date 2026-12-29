"use client";

import React, { useState, useEffect, useRef } from "react";
import Link from "next/link";
import Discuss from "./community/Discuss";
import {
  ChevronDown,
  ArrowRight,
  FileText,
  Images,
  ScanLine,
  MapPin,
  Building2,
  Globe,
  Phone,
  Layers,
  Database,
  RefreshCw,
  ExternalLink,
  Link2,
  Copy,
  Check,
  ShieldCheck,
  CloudRain,
  ThermometerSun,
  TreeDeciduous,
  Wind,
  Mountain,
  Waves,
  LandPlot,
  Cable,
  Sun,
  Moon,
  Box,
  X,
} from "lucide-react";
import type { Address, AddressSelection, ReverseGeocodeResult, DbStats } from "@/lib/geo-engine";
import { geoClient } from "@/lib/connect-client";
import CheckControls from "./records/CheckControls";
import type { MapChecks } from "./records/useMapChecks";
import { recordQuery } from "@/lib/records/client";
import { FIELDWORK_URL } from "@/lib/fieldwork-url";
import { useVisit } from "@/lib/recent-places";
import AddressSearch from "@/components/property/AddressSearch";
import PinAddresses from "@/components/property/PinAddresses";
import GroundProfile from "./property/GroundProfile";
import PropertyHighlights, { propertyMetrics } from "@/components/property/PropertyHighlights";
import { addressLabel } from "@/lib/location-lookup";
import { canopyView, FLOOD_LAYERS, type PropertyLayer } from "@/lib/property-layers";
import type { Assessment } from "@/lib/sites/types";
import { addressPartsForLookup, sameAddressLabel } from "@/lib/address-matches";
import { sitesLink, DISTRICT, designLink, explorerLink, isDistrictAddress } from "@/lib/explorer/street";
import { historyLink } from "@/lib/history/links";
import { GroundMapControls } from "./ground/GroundView";
import { foldedGround, type MapGround } from "./ground/useGround";
import LayerGroup from "./property/LayerGroup";
import HydroLayers, { type MapWater } from "./property/HydroLayers";
import { gapLabel, labelOf } from "@/lib/stormwater-view";
import { MapStormwater } from "./property/Stormwater";
import { PinToggle, PinWarning } from "./property/PinCheck";
import { MapSurroundings } from "./property/Surroundings";
import type { SurroundingsControl } from "./property/useSurroundings";
import { gapFor, labelFor } from "@/lib/surroundings-view";
import type { DrainControl } from "./property/useStormwater";
import { MapServiceAreas } from "./property/ServiceAreas";
import type { AreaControl } from "./property/useServiceAreas";
import { MapSurveyMarks, type MapMarks } from "./property/SurveyMarks";
import { hydroParams, waterDistance, waterLabel } from "@/lib/design/hydro-view";
import { intenseHour } from "@/lib/design/gauge-display";
import { heatLink } from "@/lib/sites/heat";
import { scenarioLink } from "@/lib/scenarios/types";
import HouseReviewLink from "@/components/scenes/HouseReviewLink";
import type { PropertyMapping } from "@/lib/property-register";
import type { AddressEnrichment } from "@/lib/address-enrichment";
import type { SelectedRoof } from "@/lib/property-roof";
import SiteHeader from "@/components/shell/SiteHeader";

interface SidebarProps {
  drawing?: boolean;
  selectedLocation: { lat: number; lon: number } | null;
  reverseResult: ReverseGeocodeResult | null;
  isLoadingReverse: boolean;
  onSelectCoordinates: AddressSelection;
  propertyMapping?: PropertyMapping | null;
  comparison?: Assessment;
  water?: MapWater;
  marks?: MapMarks;
  areas?: AreaControl;
  drains?: DrainControl;
  surroundings?: SurroundingsControl;
  ground?: MapGround;
  checks?: MapChecks;
  comparisonPending?: boolean;
  comparisonError?: string;
  selectedRoof?: SelectedRoof | null;
  mappingIssue?: string;
  addressCountAtPin?: number;
  sharedPin?: { count: number; options: Pick<Address, "id" | "uuid" | "full_address">[] } | null;
  explicitlySelected?: boolean;
  lookupIssue?: string;
  nearbyIssue?: boolean;
  verifiedAddress?: boolean;
  quickSearch?: { query: string; version: number };
  hiddenLayers?: PropertyLayer[];
  onToggleLayer?: (role: PropertyLayer) => void;
  showPois: boolean;
  setShowPois: (val: boolean) => void;
  showAddresses: boolean;
  homeCount?: number;
  showHomes?: boolean;
  setShowHomes?: (show: boolean) => void;
  setShowAddresses: (val: boolean) => void;
  isDarkMode?: boolean;
  onToggleTheme?: () => void;
  onOpenDeep3D?: (entry?: "model" | "photo") => void;
  onOpenCrm?: (address: Address) => void;
  /** Lookup served by the in-browser fallback (Go service unreachable). */
  usingFallbackGeo?: boolean;
}

/** Search radius used by both the Connect and fallback reverse lookups (page.tsx). */
const REVERSE_RADIUS_M = 300;

/** Match labels. "POI + G-NAF Address" and "G-NAF Rooftop Address" are pinned by
 *  scripts/live-check.mjs, fallback-check.mjs and poi-join-check.mjs; keep them verbatim. */
const MATCH_LABELS: Record<string, string> = {
  poi_and_address: "POI + G-NAF Address",
  poi_only: "POI match",
  address_only: "G-NAF Rooftop Address",
};

const MAPPING_TEXT: Record<string, string> = {
  one_building_candidate: "One building footprint fits this named property.",
  several_buildings: "Several building footprints fit this property. The main roof needs review.",
  boundary_review: "The building and property outlines need boundary review.",
  multiple_titles: "Several official property records match this address.",
  address_point_outside: "The address matches an official property, but its pin falls outside the boundary.",
  shared_site: "This address has shared or overlapping site evidence. An individual roof needs confirmation.",
  no_named_property: "The available property records contain no exact address match.",
  outside_property_coverage: "This address is outside the downloaded property coverage.",
  incomplete_building_coverage: "The footprint extract does not cover this whole property.",
  no_building_observed: "The footprint data contains no measured building overlap on this property.",
};

/** Metres for the provenance line: one decimal under 10 m, whole metres above. */
export function formatMetres(metres: number): string {
  return `${metres < 10 ? metres.toFixed(1) : Math.round(metres)} m`;
}

/** A distance is only printed when the payload carries a finite number (never "NaN m"). */
const hasMetres = (value: unknown): value is number => typeof value === "number" && Number.isFinite(value);

/** Index counts for the footer: a placeholder until the stat exists, never a crash on a partial payload. */
export function formatCount(value: number | null | undefined): string {
  return typeof value === "number" && Number.isFinite(value) ? value.toLocaleString() : "…";
}

/** Plain-words lines for the Property structures section, built by src/lib/address-enrichment.ts. */
type EnrichmentCopy = { summary: string | null; roof: string | null; structures: { line: string; url: string | null; key: string }[]; solar: string | null; lot: string[]; allocation: string | null; reason: string; roofUrl: string | null };

/** Copy the verified address and supported public layers. Private tools and other parameters stay local. */
function LocationCopy({ value, link = false }: { value: string; link?: boolean }) {
  const [copied, setCopied] = useState(false);
  const [manual, setManual] = useState("");
  const field = useRef<HTMLInputElement>(null);
  const label = link ? "Copy property link" : "Copy coordinates";
  const Icon = copied ? Check : link ? Link2 : Copy;
  useEffect(() => {
    if (!copied) return;
    const timer = window.setTimeout(() => setCopied(false), 2500);
    return () => window.clearTimeout(timer);
  }, [copied]);
  useEffect(() => {
    if (manual) field.current?.select();
  }, [manual]);
  async function copy() {
    const url = link ? new URL(value, window.location.origin) : null;
    // The LiDAR toggle belongs to the map. Read only its explicit on state.
    if (url && new URLSearchParams(window.location.search).get("treeSurvey")==="1") url.searchParams.set("treeSurvey","1");
    const text = url?.href ?? value;
    try {
      await navigator.clipboard.writeText(text);
      setManual("");
      setCopied(true);
    } catch {
      setCopied(false);
      setManual(text);
      field.current?.select();
    }
  }
  return <div className="location-copy">
    <button type="button" title={label} aria-label={label} onClick={copy}>
      <Icon size={16} aria-hidden="true" />
      <span aria-live="polite">{copied ? "Copied" : link ? "Copy link" : "Copy"}</span>
    </button>
    {manual && <div className="copy-manual">
      <label>Copy this {link ? "link" : "location"} manually
        <input ref={field} readOnly value={manual} onFocus={event => event.currentTarget.select()} />
      </label>
      <button type="button" aria-label="Dismiss copy field" onClick={() => setManual("")}><X size={15} /></button>
    </div>}
  </div>;
}

export default function Sidebar({
  drawing,
  selectedLocation,
  reverseResult,
  propertyMapping,
  selectedRoof,
  mappingIssue,
  sharedPin,
  addressCountAtPin = 0,
  explicitlySelected = false,
  lookupIssue,
  nearbyIssue,
  verifiedAddress = true,
  comparison,
  water,
  marks,
  areas,
  drains,
  surroundings,
  ground,
  checks,
  comparisonPending,
  comparisonError,
  quickSearch,
  hiddenLayers = [],
  onToggleLayer,
  isLoadingReverse,
  onSelectCoordinates,
  showPois,
  setShowPois,
  showAddresses,
  homeCount = 0,
  showHomes,
  setShowHomes,
  setShowAddresses,
  isDarkMode = false,
  onToggleTheme,
  onOpenDeep3D,
  onOpenCrm,
  usingFallbackGeo = false,
}: SidebarProps) {
  const isDark = isDarkMode;
  const [expanded, setExpanded] = useState(false);
  const content = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (content.current) content.current.scrollTop = 0;
  }, [selectedLocation]);

  // Stats & Ingestion Modal
  const [stats, setStats] = useState<DbStats | null>(null);
  const [isIngestModalOpen, setIsIngestModalOpen] = useState(false);
  const [ingestPreset, setIngestPreset] = useState("melbourne_cbd");
  const [ingestLimit, setIngestLimit] = useState(3000);
  const [isIngesting, setIsIngesting] = useState(false);
  const [ingestLogs, setIngestLogs] = useState<string[]>([]);
  const [analysisRetry, setAnalysisRetry] = useState(0);
  // Only attach analysis to the same address as the selected local register entry.
  const [enrichmentState, setEnrichment] = useState<{ addressId: number; name: string; doc?: AddressEnrichment; copy?: EnrichmentCopy; error?: string } | null>(null);
  const district = isDistrictAddress(reverseResult?.address?.uuid);
  const enrichmentAddressId = verifiedAddress && !district ? reverseResult?.address?.id : undefined;
  const name = reverseResult?.address?.full_address ?? "";
  const analysis = enrichmentState?.addressId === enrichmentAddressId && enrichmentState?.name === name ? enrichmentState : null;
  const enrichment = analysis?.copy;
  useEffect(() => {
    if (typeof enrichmentAddressId !== "number" || !Number.isInteger(enrichmentAddressId)) return;
    const controller = new AbortController();
    // The parser and copy helpers load with the data so the sidebar bundle stays as it was.
    void Promise.all([fetch(`/api/address/enrichment?address=${enrichmentAddressId}&optional=1`, { signal: controller.signal }), import("@/lib/address-enrichment")])
      .then(async ([response, lib]) => {
        if (controller.signal.aborted) return;
        if (!response.ok) throw new Error("Analysis could not be read");
        const doc = lib.parseEnrichment(await response.json());
        if (controller.signal.aborted) return;
        if (!doc) {
          setEnrichment({ addressId: enrichmentAddressId, name });
          return;
        }
        if (doc.address_id !== enrichmentAddressId || (doc.full_address && doc.full_address !== name)) {
          setEnrichment({ addressId: enrichmentAddressId, name, error: "The saved measurements belong to a different address." });
          return;
        }
        setEnrichment({ addressId: enrichmentAddressId, name, doc, copy: {
          summary: lib.structureSummary(doc), roof: lib.primaryRoofLine(doc.primary_roof), roofUrl: lib.propertyReviewUrl(doc.primary_roof?.review_url ?? null, doc.address_id),
          structures: doc.structures.map((structure, index) => ({ line: lib.structureLine(structure), url: lib.propertyReviewUrl(structure.review_url, doc.address_id), key: `${structure.scene_id ?? ""}/${structure.object_id ?? index}` })),
          solar: lib.solarLine(doc.solar), lot: lib.lotLines(doc), allocation: lib.describeAllocation(doc.allocation), reason: doc.allocation?.reason ?? "",
        } });
      })
      .catch(() => {
        if (!controller.signal.aborted) setEnrichment({ addressId: enrichmentAddressId, name, error: "Saved measurements could not be loaded." });
      });
    return () => controller.abort();
  }, [enrichmentAddressId, name, analysisRetry]);

  // Use the same snapshot as search. The remote index reports only its own rows.
  const fetchStats = async () => {
    try {
      const response = await fetch("/api/stats", { cache: "no-store" });
      if (response.ok) {
        setStats(await response.json());
        return;
      }
    } catch { /* The place service may still have its own count. */ }
    try {
      const statsRes = await geoClient.getStats({});
      setStats({
        placeCount: Number(statsRes.placeCount),
        addressCount: Number(statsRes.addressCount),
        dbSizeBytes: Number(statsRes.dbSizeBytes),
        dbSizeFormatted: statsRes.dbSizeFormatted,
        regions: statsRes.regions.map((r) => ({
          id: Number(r.id),
          name: r.name,
          bbox: r.bbox,
          place_count: Number(r.placeCount),
          address_count: Number(r.addressCount),
          created_at: r.createdAt,
        })),
      });
    } catch {
      setStats(null);
    }
  };

  useEffect(() => {
    fetchStats();
  }, []);

  // Trigger ingestion
  const handleStartIngest = async () => {
    setIsIngesting(true);
    setIngestLogs(["Initiating offline ingestion..."]);
    try {
      const res = await fetch("/api/ingest", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ preset: ingestPreset, limit: ingestLimit }),
      });
      const data = await res.json();
      if (data.error) {
        setIngestLogs((prev) => [...prev, `[Error] ${data.error}`]);
        setIsIngesting(false);
        return;
      }

      // Poll ingestion status
      const interval = setInterval(async () => {
        const pollRes = await fetch("/api/ingest");
        const pollData = await pollRes.json();
        if (pollData.logs) {
          setIngestLogs(pollData.logs);
        }
        if (pollData.status === "completed" || pollData.status === "error") {
          clearInterval(interval);
          setIsIngesting(false);
          fetchStats();
        }
      }, 1500);
    } catch (err: unknown) {
      setIngestLogs((prev) => [
        ...prev,
        `[Error] ${err instanceof Error ? err.message : "Ingestion failed"}`,
      ]);
      setIsIngesting(false);
    }
  };

  const place = reverseResult?.place;
  const address = reverseResult?.address;
  // Provenance names a match only when the lookup headlined one. "approximate" and "none"
  // (nothing at the pin) carry no label rather than a vague one beside the empty state.
  const matchLabel = district && address ? `Vicmap address ${address.id}` : explicitlySelected && address ? "Selected address record" : address || place ? MATCH_LABELS[reverseResult?.match_type ?? ""] : undefined;
  const addressMetres = address && hasMetres(address.distance_meters) ? formatMetres(address.distance_meters) : null;
  const provenance = matchLabel ? (addressMetres ? `${matchLabel}, ${addressMetres} from the address point` : matchLabel) : null;
  const lookupMs = reverseResult?.execution_time_ms;
  const showLookupMs = !explicitlySelected && typeof lookupMs === "number" && Number.isFinite(lookupMs);

  const iconButton = `inline-flex h-9 w-9 items-center justify-center rounded-full border transition ${
    isDark
      ? "bg-slate-800 hover:bg-slate-700 text-slate-300 border-slate-700"
      : "bg-white hover:bg-slate-100 text-slate-700 border-slate-300"
  }`;
  const quietButton = `inline-flex min-h-9 items-center justify-center gap-2 rounded-md border px-3 text-xs font-medium transition disabled:opacity-50 ${
    isDark
      ? "bg-slate-800 hover:bg-slate-700 text-slate-100 border-slate-700"
      : "bg-white hover:bg-slate-50 text-slate-800 border-slate-300"
  }`;
  const chip = `px-3 py-1.5 rounded-full border text-xs whitespace-nowrap transition ${
    isDark
      ? "bg-slate-800 hover:bg-slate-700 text-slate-300 hover:text-white border-slate-700"
      : "bg-slate-100 hover:bg-slate-200 text-slate-700 hover:text-slate-900 border-slate-200"
  }`;
  const layerToggle = `flex items-center gap-2 rounded-md border px-2 py-2 ${
    isDark ? "bg-slate-800 border-slate-700 text-slate-200" : "bg-slate-50 border-slate-200 text-slate-700"
  }`;
  const muted = isDark ? "text-slate-400" : "text-slate-500";

  const locality = [address?.suburb, address?.state, address?.postcode].filter(Boolean).join(" ");
  const street = district ? addressPartsForLookup(name).street : addressLabel(locality && name.toLowerCase().endsWith(", " + locality.toLowerCase())
    ? name.slice(0, -locality.length - 2) : name);
  const metrics = propertyMetrics(analysis?.doc, selectedRoof, propertyMapping);
  const elevation = propertyMapping?.elevation;
  const elevationVisible = !!elevation && !hiddenLayers.includes("elevation");
  const grade = elevation?.grade.toFixed(1);
  const drainSummary=drains?.mode && address ? drains.pending ? "Loading stormwater records…" :
    drains.error || drains.stale || !drains.summary ? "Stormwater unavailable" :
    drains.selected ? labelOf(drains.selected)+", "+gapLabel(drains.selected.distanceM)+" from pin" :
    (drains.visible?.length ?? 0)+" stormwater records within "+drains.summary.radiusM+" m" : "";
  const contextSummary=surroundings?.selected ? gapFor(surroundings.selected)+", "+labelFor(surroundings.selected) :
    surroundings?.scope || surroundings?.missing ? surroundings.caption : "";
  const feature=water?.view?.selected;
  const hydroSummary=feature ? waterLabel(feature)+(feature.distanceM===0 ? ", at site" : ", "+waterDistance(feature.distanceM)+" from site") : "";
  // On a folded phone panel, explain an absent overlay before fallback
  // property statistics. Both layers can be missing from a shared link.
  const waterNotice=comparison && water?.open && !feature ? water.caption : "";
  const missingWater=waterNotice && !water?.pending && !water?.view;
  const selectionSummary=missingWater && surroundings?.unavailable ? "Water, parcels and roads unavailable" :
    missingWater || water?.missing ? waterNotice :
    [foldedGround(ground),contextSummary,hydroSummary].filter(Boolean).join(", ");
  const compactSummary = [
    ...(elevationVisible ? [grade+"% slope"] : []),
    ...metrics.filter(m => m.summary).map(m => `${m.summary} ${m.value}`),
  ].join(", ");
  const neighbours = reverseResult?.nearby_addresses?.filter(row =>
    row.uuid !== address?.uuid && (row.lat !== address?.lat || row.lon !== address?.lon)).slice(0, 5);
  const streetVisible = Boolean(propertyMapping?.street?.length) && !hiddenLayers.includes("nature_strip");
  const pinCheck=propertyMapping?.pinCheck;
  // What each group of the layer list has on the map now.
  const layersOn={
    ground:[elevationVisible,ground?.active,marks?.request].filter(Boolean).length,
    water:[water?.open,drains?.mode,...FLOOD_LAYERS.map(({role,kind})=>!hiddenLayers.includes(role) &&
      !!(kind==="planning" ? comparison?.site.planningM2 : comparison?.release.study && comparison.site.studyM2))].filter(Boolean).length,
    land:surroundings?.enabled.length ?? 0,
    services:areas?.mode ? 1 : 0,
  };
  const pinVisible=!!pinCheck && !hiddenLayers.includes("pin_distance");
  const pinToggle=pinCheck && onToggleLayer && <PinToggle check={pinCheck} visible={pinVisible}
    toggle={()=>onToggleLayer("pin_distance")}/>;
  const propertyLink = address?.uuid && verifiedAddress
    ? "/map?" + new URLSearchParams({ address: String(address.id), addressUuid: address.uuid, lat: String(address.lat), lon: String(address.lon),
        ...(ground?.data ? ground.params : {}),
        ...(pinVisible ? {pinDistance:"1"} : {}),
        ...(elevationVisible ? {elevation:"1"} : {}), ...(streetVisible ? {street:"1"} : {}),
        ...(water?.view ? Object.fromEntries(hydroParams(water.view)) : {}),
        ...(areas?.mode && areas.data ? {serviceArea:areas.mode} : {}),
        ...(surroundings?.summary ? surroundings.params : {}),
        ...(drains?.mode && drains.summary ? {stormwater:drains.mode} : {}),
        ...(drains?.selected && drains.summary ? {drain:drains.selected.key,drainVersion:drains.summary.version} : {}),
        ...(marks?.request && marks.data ? {surveyMarks:"1"} : {}),
        ...(marks?.request?.ufi && marks.data?.marks.some(m=>m.ufi===marks.request?.ufi)
          ? {markUfi:String(marks.request.ufi)} : {}) })
    : null;
  // A place someone picked, not each point the map looked up on the way.
  useVisit(propertyLink && address && explicitlySelected ? {kind:"address",id:address.uuid,title:street,detail:locality,
    path:"/map?"+new URLSearchParams({address:String(address.id),addressUuid:address.uuid,lat:String(address.lat),lon:String(address.lon)})} : undefined);
  const areaQuery = new URLSearchParams({ view:"area", suburb:district ? DISTRICT : address?.suburb?.toUpperCase() || "ALL",
    metric:elevationVisible ? "grade" : streetVisible ? "strip" : "lot" });
  if (address && verifiedAddress) {
    areaQuery.set("address", String(address.id));
    areaQuery.set("addressUuid", address.uuid);
  }
  const coordinates = selectedLocation ? `${selectedLocation.lat.toFixed(6)}, ${selectedLocation.lon.toFixed(6)}` : "";

  return (
    <aside aria-label="Map sidebar" className="address-sidebar" inert={drawing}>
      <div className="address-header">
        <SiteHeader active="Map" search={false} tools={<>
          <a href={FIELDWORK_URL+recordQuery(verifiedAddress ? address?.uuid : undefined)} className={iconButton} aria-label="Fieldwork" title="Open Fieldwork">
            <ScanLine className="w-4 h-4" aria-hidden="true" />
          </a>
          {onToggleTheme && (
            <button
              type="button"
              onClick={onToggleTheme}
              className={iconButton}
              aria-label={isDark ? "Switch to light map" : "Switch to dark map"}
              title={isDark ? "Switch to light map" : "Switch to dark map"}
            >
              {isDark ? <Sun className="w-4 h-4 text-amber-400" aria-hidden="true" /> : <Moon className="w-4 h-4" aria-hidden="true" />}
            </button>
          )}
          <button
            type="button"
            onClick={() => setIsIngestModalOpen(true)}
            className={iconButton}
            aria-label="Manage offline index"
            title="Manage offline index"
          >
            <Database className="w-4 h-4" aria-hidden="true" />
          </button>
        </>} />
      </div>
      <div className="address-search">
        <AddressSearch key={quickSearch?.version} initialQuery={quickSearch?.query}
          onSelect={onSelectCoordinates} location={selectedLocation} />
      </div>
      <div className="address-panel" data-expanded={expanded}>
        <button type="button" className="address-handle" aria-expanded={expanded} aria-controls="property-panel"
          onClick={() => setExpanded(open => !open)}>
          <span>
            <strong>{expanded ? "Back to map" : street || (isLoadingReverse ? "Finding address…" : sharedPin ? "Choose an address" : "Selected point")}</strong>
            {!expanded && <small title={selectionSummary || undefined}>
              {surroundings?.selected?.relation==="nearby" && feature?.distanceLine ? <>
                <span className="handle-gap">{gapFor(surroundings.selected)}</span>
                <span className="handle-gap">{waterDistance(feature.distanceM)} from site</span>
              </> : selectionSummary || drainSummary || waterNotice || surroundings?.caption || compactSummary || lookupIssue || locality || place?.name || "View property details"}
            </small>}
          </span>
          <ChevronDown size={18} aria-hidden="true" />
        </button>
        <div ref={content} id="property-panel" className="address-content">
        {/* Selected address card: the address is the page's only h1 */}
        {selectedLocation && (
          <section aria-label="Selected address" aria-busy={isLoadingReverse} className={`border p-4 relative overflow-hidden ${
            isDark
              ? "bg-slate-800/70 border-slate-700/80 text-white"
              : "bg-white border-slate-200 text-slate-900"
          }`}>
            {!reverseResult && isLoadingReverse ? (
              <p role="status" className={`text-xs ${muted}`}>
                {explicitlySelected ? "Reading the selected address record…" : "Finding the nearest registered address…"}
              </p>
            ) : (
              <>
                {address ? (
                  <div className="property-title">
                    <div aria-live="polite" aria-atomic="true">
                    <h1 title={address.full_address} className="address-name">
                      {street}
                    </h1>
                    <p className={`mt-0.5 text-xs ${muted}`}>
                      {locality}
                    </p>
                    </div>
                    {propertyLink && <LocationCopy key={propertyLink} value={propertyLink} link />}
                  </div>
                ) : sharedPin ? (
                  <PinAddresses pin={sharedPin} onSelect={option => onSelectCoordinates(
                    selectedLocation.lat, selectedLocation.lon, option.id, { uuid: option.uuid, name: option.full_address },
                  )} />
                ) : lookupIssue ? <p role="status" className={`text-xs ${muted}`}>{lookupIssue}</p> : (
                  <p className={`text-xs ${muted}`}>No registered address point within {REVERSE_RADIUS_M} m of the pin.</p>
                )}

                {/* Provenance line: match source, metres to the address point, lookup time */}
                {(provenance || usingFallbackGeo || showLookupMs) && (
                <p className={`mt-1.5 flex flex-wrap items-center gap-x-1.5 gap-y-1 text-xs ${muted}`}>
                  {provenance && (
                    <>
                      <MapPin className="w-3.5 h-3.5 flex-shrink-0 text-emerald-600" aria-hidden="true" />
                      <span>{provenance}</span>
                    </>
                  )}
                  {usingFallbackGeo && (
                    <span
                      title="Go service unreachable. Served by the in-browser fallback; restart it with: task start:server"
                      className="rounded border border-orange-300 bg-orange-50 px-1.5 text-[11px] font-medium text-orange-700"
                    >
                      Fallback data
                    </span>
                  )}
                  {showLookupMs && (
                    <span className="ml-auto tabular-nums text-[11px]">{lookupMs} ms lookup</span>
                  )}
                </p>
                )}
              </>
            )}

            {address && verifiedAddress && addressCountAtPin > 1 && <button type="button" className="address-pin-picker"
              onClick={() => onSelectCoordinates(address.lat, address.lon, address.id,
                { uuid: address.uuid, name: address.full_address, atPin: true })}>
              Choose from {addressCountAtPin} addresses at this point <ArrowRight size={14} aria-hidden/>
            </button>}
            {/* What to open next. None of this waits on a later read, so it can sit above the layer toggles. */}
            {address?.uuid && verifiedAddress && <nav className="address-next" aria-label="Open this property">
              <Link prefetch={false} href={"/reports/"+encodeURIComponent(address.uuid)}><FileText size={19} aria-hidden/>Property report</Link>
              <Link prefetch={false} href={historyLink(address)}><Images size={19} aria-hidden/>Photo history</Link>
            </nav>}
            <div className="address-actions">
              {district && address ? <Link prefetch={false} href={`/mooroolbark/map?pfi=${address.id}`} className={quietButton}>
                <Layers size={15} aria-hidden />District map
              </Link> : <button
                type="button"
                onClick={() => address && onOpenCrm?.(address)}
                disabled={!address || !verifiedAddress}
                className={quietButton}
                title="Edit CRM metadata, boundaries and POIs for this address"
              >
                <ShieldCheck className="w-4 h-4 text-emerald-600" aria-hidden="true" />
                <span>Address CRM</span>
              </button>}
              <button
                type="button"
                disabled={isLoadingReverse || !!lookupIssue}
                onClick={() => onOpenDeep3D?.()}
                className="address-inspect"
                title="Open the 3D model for this site"
              >
                <Box className="w-4 h-4" aria-hidden="true" />
                <span>Inspect in Deep 3D Studio</span>
              </button>
            </div>
            {address && !verifiedAddress && <p role="status" className="mt-3 text-xs">This result could not be matched to the local property register. Address-specific analysis and editing are unavailable.</p>}
            {address && verifiedAddress && <>
              <h2 className="address-group">Show on the map</h2>
              <PinWarning check={pinCheck} address={address} map compare={!!surroundings?.summary} toggle={pinToggle}/>
              {checks && <CheckControls control={checks} address={address}/>}
              <LayerGroup name="Ground" icon={Mountain} on={layersOn.ground}>
                {elevation && onToggleLayer && <section className="property-terrain" aria-label="Land slope">
                  <div>
                    <label><input type="checkbox" checked={elevationVisible} onChange={()=>onToggleLayer("elevation")}/>Elevation</label>
                    <span>{grade}% slope</span>
                    <Link prefetch={false} href={explorerLink(address,"elevation")}>View profile <ArrowRight size={15} aria-hidden/></Link>
                  </div>
                  {elevationVisible && !(ground?.options.section && ground.data?.section) && <GroundProfile site={elevation} compact/>}
                </section>}
                {ground && (elevation || ground.active) && <GroundMapControls control={ground} address={address}/>}
                {marks && <MapSurveyMarks control={marks} address={address} expanded={expanded}/>}
              </LayerGroup>
              <LayerGroup name="Water" icon={Waves} on={layersOn.water}>
                {comparison && onToggleLayer && <section className="property-flood" aria-label="Flood maps">
                  <div className="property-explore"><strong>Flood maps</strong>
                    <Link prefetch={false} href={sitesLink(address.uuid)+"&clips=1"}>Compare layers <ArrowRight size={15}/></Link>
                  </div>
                  {FLOOD_LAYERS.map(({role,name,kind,colour})=>{
                    const amount=kind==="planning" ? comparison.site.planningM2 : comparison.site.studyM2;
                    if (kind==="study" && !comparison.release.study) return null;
                    return <label key={role}>
                      <input type="checkbox" checked={!!amount && !hiddenLayers.includes(role)} disabled={!amount}
                        style={{accentColor:colour}} onChange={()=>onToggleLayer(role)}/>
                      {name}<span>{amount==null ? "Unknown" : amount>0 ? (amount<.05 ? "<0.05" : amount.toFixed(1))+" m² on lot" : "No overlap"}</span>
                    </label>;
                  })}
                  <p>{comparison.release.study ? "Vicmap and Melbourne Water" : "Vicmap planning only"}. Mapped areas cannot establish flood safety.</p>
                </section>}
                {comparison && water && <HydroLayers control={water} assessment={comparison}/>}
                {drains && <MapStormwater key={"drains-"+address.uuid} control={drains} id={address.id}/>}
              </LayerGroup>
              <LayerGroup name="Land and roads" icon={LandPlot} on={layersOn.land}>
                {surroundings && <MapSurroundings key={"near-"+address.uuid} control={surroundings} id={address.id}/>}
              </LayerGroup>
              <LayerGroup name="Services" icon={Cable} on={layersOn.services}>
                {areas && <MapServiceAreas key={address.uuid} control={areas} id={address.id}/>}
              </LayerGroup>
              {comparisonPending && <p className="text-xs" role="status">Checking flood maps…</p>}
              {comparisonError && <p className="text-xs" role="status">District flood comparison unavailable.</p>}
              {comparison && <nav className="property-studies" aria-label="Weather and shade studies">
                <Link prefetch={false} href={designLink(address)+"&tool=storms&"+new URLSearchParams(intenseHour)}
                  title="Replay the October 2022 storm at Brushy Creek"><CloudRain size={16} aria-hidden/>Rain</Link>
                {comparison.heatIndex && comparison.site.heat && <Link prefetch={false} href={heatLink(address.uuid)}
                  title="Compare surface heat and tree cover in nearby blocks"><ThermometerSun size={16} aria-hidden/>Heat map</Link>}
                <Link prefetch={false} href={scenarioLink(address,"heat")+"&daylight=addedShade"}
                  title="See how many hours of shade the modelled trees add"><TreeDeciduous size={16} aria-hidden/>Shade</Link>
                <Link prefetch={false} href={scenarioLink(address,"wind")}
                  title="Test wind directions against trees and terrain"><Wind size={16} aria-hidden/>Wind</Link>
              </nav>}
              {/* Resolving saved measurements must not move the layer toggles under the pointer. */}
              {!district && <div role="status" className="analysis-state"
                data-coverage={!analysis ? "loading" : analysis.error ? "error" : analysis.doc ? "ready" : "none"}>
                {!analysis ? "Checking for saved measurements…" : analysis.error ? <>
                  {analysis.error}{" "}
                  <button type="button" className="underline" onClick={() => {
                    setEnrichment(null);
                    setAnalysisRetry(count => count + 1);
                  }}>Retry</button>
                </> : !analysis.doc && !selectedRoof ? "No saved measurements for this address yet."
                  : !metrics.length ? "Check the scan details before attributing measurements to this address." : null}
              </div>}
              <PropertyHighlights metrics={metrics} source={selectedRoof?.source ?? (district ? "District register" : undefined)} mapping={propertyMapping}
                onInspectPhoto={selectedRoof?.aerial && onOpenDeep3D ? () => onOpenDeep3D("photo") : undefined}
                hiddenLayers={hiddenLayers} onToggleLayer={onToggleLayer}/>
              <div className="property-explore">
                {pinCheck?.relation!=="outside" && pinToggle}
                {!!propertyMapping?.street?.length && onToggleLayer && <label>
                  <input type="checkbox" name="nature_strip" checked={streetVisible}
                    onChange={() => onToggleLayer("nature_strip")}/>
                  {propertyMapping.street.some(s => s.strip) ? "Nature strip" : "Street frontage"}
                </label>}
                <Link prefetch={false} href={explorerLink(address, elevationVisible ? "elevation" : streetVisible ? "street" : undefined)}>
                  Explore property data <ArrowRight size={15} aria-hidden/>
                </Link>
                <Discuss place={address.uuid} label="Discuss property" variant="map-discuss" requireKnown includeBrief/>
                {comparison && <Link prefetch={false} href={designLink(address)}>Site design <ArrowRight size={15} aria-hidden/></Link>}
                {(elevation || comparison) && <Link prefetch={false} href={scenarioLink(address,"flood")}>{comparison ? "Water level" : "Flood, heat & wind"} <ArrowRight size={15} aria-hidden/></Link>}
              </div>
            </>}

            {/* Primary action: the house review link owns analysis and training enrolment */}
            {address && verifiedAddress && !district && !isLoadingReverse && <HouseReviewLink key={address.id} addressId={address.id} dark={isDark} roofUrl={analysis?.doc?.allocation?.status === "matched" ? enrichment?.roofUrl : null}/>}

            {/* Matched place (if the pin sits on a business) */}
            {place ? (
              <div className={`mt-3 pt-3 border-t ${isDark ? "border-slate-700/60" : "border-slate-200"}`}>
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <h2 className={`text-sm font-semibold leading-snug ${isDark ? "text-white" : "text-slate-900"}`}>{place.name}</h2>
                    {place.category && (
                      <span className={`inline-block mt-1 text-[11px] px-2 py-0.5 rounded border ${
                        isDark ? "bg-slate-700/50 text-slate-300 border-slate-600" : "bg-blue-50 text-blue-700 border-blue-200"
                      }`}>
                        {place.category.replace(/_/g, " ")}
                      </span>
                    )}
                  </div>
                  {hasMetres(place.distance_meters) && (
                    <span className={`text-xs tabular-nums whitespace-nowrap ${muted}`}>
                      {formatMetres(place.distance_meters)} from the pin
                    </span>
                  )}
                </div>

                {place.address_text && (
                  <p className={`text-xs mt-2 flex items-center gap-1.5 ${isDark ? "text-slate-300" : "text-slate-600"}`}>
                    <Building2 className="w-3.5 h-3.5 text-slate-400 flex-shrink-0" aria-hidden="true" />
                    <span>{place.address_text}</span>
                  </p>
                )}

                {(place.brand || place.phone || place.website) && (
                  <div className="flex flex-wrap gap-2 mt-2">
                    {place.brand && (
                      <span className={`text-[11px] px-2 py-0.5 rounded ${
                        isDark ? "text-slate-400 bg-slate-700/50" : "text-slate-600 bg-slate-100"
                      }`}>
                        Brand: <b className={isDark ? "text-slate-200" : "text-slate-800"}>{place.brand}</b>
                      </span>
                    )}
                    {place.phone && (
                      <a
                        href={`tel:${place.phone}`}
                        className={`text-[11px] hover:underline flex items-center gap-1 px-2 py-0.5 rounded ${
                          isDark ? "text-blue-400 bg-slate-700/50" : "text-blue-700 bg-slate-100"
                        }`}
                      >
                        <Phone className="w-3 h-3" aria-hidden="true" />
                        <span>{place.phone}</span>
                      </a>
                    )}
                    {place.website && /^https?:\/\//i.test(place.website) && (
                      <a
                        href={place.website}
                        target="_blank"
                        rel="noopener noreferrer"
                        className={`text-[11px] hover:underline flex items-center gap-1 px-2 py-0.5 rounded ${
                          isDark ? "text-blue-400 bg-slate-700/50" : "text-blue-700 bg-slate-100"
                        }`}
                      >
                        <Globe className="w-3 h-3" aria-hidden="true" />
                        <span>Website</span>
                        <ExternalLink className="w-2.5 h-2.5" aria-hidden="true" />
                      </a>
                    )}
                  </div>
                )}
              </div>
            ) : null}

            {address && mappingIssue && <p className={`mt-3 text-xs ${muted}`}>{mappingIssue}</p>}
            {address && propertyMapping && (
              <section aria-label="Property mapping" className={`property-evidence mt-3 border-t text-xs ${isDark ? "border-slate-700" : "border-slate-200"}`}>
                <details className="property-source">
                <summary>Property mapping and sources</summary>
                {!(propertyMapping.status==="address_point_outside" && propertyMapping.pinCheck?.relation==="outside") &&
                  <p className="mt-1">{MAPPING_TEXT[propertyMapping.status]}</p>}
                {propertyMapping.pinCount > 1 && <p className={muted}>{propertyMapping.pinCount} addresses share this map point.</p>}
                {propertyMapping.outlines.features.length > 0 && <p className={`mt-1 ${muted}`}>
                  {propertyMapping.propertyIds.length > 0 && "Blue outlines show government property boundaries. "}
                  {propertyMapping.buildingCount > 0 && "Amber outlines show mapped building candidates. "}
                  {propertyMapping.district?.hasAerialOutline && "Pink shows the roof detected in the aerial image. "}
                  {Boolean(propertyMapping.canopy?.crowns) && "Green outlines show detected tree crowns."}
                </p>}
                {propertyMapping.district && <p className="mt-1"><Link className="underline" href={`/mooroolbark?pfi=${propertyMapping.district.pfi}`}>
                  Inspect this Mooroolbark property and its source imagery
                </Link></p>}
                {propertyMapping.canopy && <p className={`mt-1 ${muted}`}>
                  {propertyMapping.canopy.coverage === 1 ? "One tree scan covers the whole mapped property." : `One tree scan covers ${Math.floor(100 * propertyMapping.canopy.coverage)}% of the mapped property.`}
                  {" "}{propertyMapping.canopy.crowns === 1 ? "1 crown outline overlaps" : propertyMapping.canopy.crowns + " crown outlines overlap"} it. {propertyMapping.canopy.centres === 1 ? "1 crown centre falls" : propertyMapping.canopy.centres + " crown centres fall"} inside.{" "}
                  {propertyMapping.canopy.minScene && propertyMapping.canopy.maxScene && propertyMapping.canopy.minCrowns !== propertyMapping.canopy.maxCrowns &&
                    <>Across {propertyMapping.canopy.fullScans} full scans, the count ranges from{" "}
                      <Link className="underline" href={canopyView(propertyMapping.canopy.minScene, enrichmentAddressId)}>{propertyMapping.canopy.minCrowns}</Link> to{" "}
                      <Link className="underline" href={canopyView(propertyMapping.canopy.maxScene, enrichmentAddressId)}>{propertyMapping.canopy.maxCrowns}</Link>.{" "}</>}
                  <Link className="underline" href={canopyView(propertyMapping.canopy.scene, enrichmentAddressId)}>Inspect the selected scan</Link>
                </p>}
                {propertyMapping.sources.length > 0 && <p className={`mt-1 text-[11px] ${muted}`}>
                  {propertyMapping.sources.some(s => s.provider === "VIC property") && <a className="underline" href="https://www.land.vic.gov.au/maps-and-spatial/spatial-data/vicmap-catalogue/vicmap-property">Vicmap Property (State of Victoria)</a>}
                  {propertyMapping.sources.some(s => s.provider === "NSW property") && <a className="underline" href="https://www.data.nsw.gov.au/data/dataset/nsw-property-web-service">NSW Spatial Services</a>}
                  {propertyMapping.sources.some(s => s.provider.includes("Microsoft")) && <>{" "}<a className="underline" href="https://github.com/microsoft/GlobalMLBuildingFootprints">Microsoft Building Footprints</a></>}
                </p>}
                </details>
              </section>
            )}

            {/* Property structures: what the enrichment pipeline read for this address; nothing renders without a document */}
            {address && enrichment && (
              <section aria-label="Property structures" className={`property-evidence mt-3 border-t text-xs ${isDark ? "border-slate-700/60" : "border-slate-200"}`}>
                <details className="property-source">
                <summary>Structure and scan details</summary>
                {enrichment.summary && <p className={`mt-0.5 tabular-nums ${muted}`}>{enrichment.summary}</p>}
                <ul className="mt-1.5 space-y-1 tabular-nums">
                  {enrichment.roof && <li className="flex flex-wrap justify-between gap-x-3"><span>{enrichment.roof}</span>{enrichment.roofUrl && <Link href={enrichment.roofUrl} className={`underline underline-offset-2 ${muted}`}>View outline</Link>}</li>}
                  {enrichment.structures.map(structure => <li key={structure.key} className="flex flex-wrap justify-between gap-x-3"><span>{structure.line}</span>{structure.url && <Link href={structure.url} className={`underline underline-offset-2 ${muted}`}>View outline</Link>}</li>)}
                  {enrichment.solar && <li>{enrichment.solar}</li>}
                  {enrichment.lot.map(line => <li key={line}>{line}</li>)}
                </ul>
                {enrichment.allocation && <p className={`mt-1.5 leading-relaxed ${muted}`} title={enrichment.reason || undefined}>{enrichment.allocation}</p>}
                <p className={`mt-1 text-[11px] ${muted}`}>Agent hints, not labels. Bands and areas are model estimates. Check the allocation against the imagery.</p>
                </details>
              </section>
            )}

            {/* Coordinates */}
            {!lookupIssue && !isLoadingReverse && <div className="property-coordinates">
              <span className="font-mono">{coordinates}</span>
              <LocationCopy key={coordinates} value={coordinates} />
            </div>}
          </section>
        )}

        {/* Map layers */}
        <section className={`border p-3 ${
          isDark
            ? "bg-slate-800/50 border-slate-700/60"
            : "bg-white border-slate-200"
        }`}>
          <h2 className={`flex items-center gap-2 text-sm font-semibold ${
            isDark ? "text-slate-100" : "text-slate-800"
          }`}>
            <Layers className="w-3.5 h-3.5" aria-hidden="true" />
            Map layers
          </h2>
          <div className="mt-2 grid grid-cols-2 gap-2 text-xs">
            <label className={layerToggle}>
              <input type="checkbox" checked={showPois} onChange={(e) => setShowPois(e.target.checked)} />
              <span className="w-2.5 h-2.5 rounded-sm bg-amber-500 rotate-45" aria-hidden="true" />
              Places
            </label>
            <label className={layerToggle}>
              <input type="checkbox" checked={showAddresses} onChange={(e) => setShowAddresses(e.target.checked)} />
              <span className="w-2 h-2 rounded-full bg-emerald-500" aria-hidden="true" />
              Address points
            </label>
            {homeCount > 0 && setShowHomes && <label className={layerToggle}>
              <input type="checkbox" checked={!!showHomes} onChange={(e) => setShowHomes(e.target.checked)} />
              <span className="w-2.5 h-2.5 rounded-sm bg-orange-600" aria-hidden="true" />
              Homes for sale
            </label>}
          </div>
          <details className={`mt-3 border-t pt-1 text-sm ${isDark ? "border-slate-700" : "border-slate-200"}`}>
            <summary className="cursor-pointer rounded-sm py-1 font-medium focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-500">
              How to read address and roof evidence
            </summary>
            <dl className="mt-2 space-y-2 leading-snug">
              <div>
                <dt className="font-semibold">Address point</dt>
                <dd>The Geocoded National Address File (G-NAF) records a position for an address. Several addresses can share one building.</dd>
              </div>
              <div>
                <dt className="font-semibold">Land parcel</dt>
                <dd>Parcel boundaries show how land is divided. One parcel can contain several buildings.</dd>
              </div>
              <div>
                <dt className="font-semibold">Building footprint</dt>
                <dd>A footprint outlines a building from above. Check dated imagery to tell a house from a nearby shed.</dd>
              </div>
              <div>
                <dt className="font-semibold">Roof area</dt>
                <dd>A scaled roof outline gives the top-down area in square metres (m²). To estimate sloped surface area, use the projected area and pitch of each roof face.</dd>
              </div>
            </dl>
          </details>
        </section>

        {nearbyIssue && <p role="status" className={`text-xs ${muted}`}>Nearby places and address points could not be loaded.</p>}
        {address && !sharedPin && !!neighbours?.length && (
          <section className="nearby-addresses" aria-label="Nearby addresses">
            <h2 className="mb-2 text-sm font-semibold">Nearby addresses</h2>
            {neighbours.map(row => <button type="button" key={row.uuid}
              onClick={() => onSelectCoordinates(row.lat, row.lon, row.id, { uuid: row.uuid, name: row.full_address })}>
              <span>{addressPartsForLookup(row.full_address).street}
                {neighbours.some(other => other.uuid !== row.uuid && sameAddressLabel(other, row))
                  && <small className="block">{isDistrictAddress(row.uuid) ? "Vicmap" : "Record"} {row.id}</small>}
              </span>
              {hasMetres(row.distance_meters) && <small>{formatMetres(row.distance_meters)}</small>}
              <ArrowRight size={14} aria-hidden />
            </button>)}
          </section>
        )}
        {/* Nearby places */}
        {reverseResult?.nearby_places && reverseResult.nearby_places.length > 0 && (
          <section>
            <h2 className={`mb-2 text-sm font-semibold ${
              isDark ? "text-slate-100" : "text-slate-800"
            }`}>Nearby places ({reverseResult.nearby_places.length})</h2>

            <div className="space-y-1.5 max-h-56 overflow-y-auto pr-1">
              {reverseResult.nearby_places.map((p) => (
                <button
                  key={p.id}
                  type="button"
                  onClick={() => onSelectCoordinates(p.lat, p.lon)}
                  className={`w-full text-left p-2 rounded-md border transition flex items-center justify-between group ${
                    isDark
                      ? "bg-slate-800/40 hover:bg-slate-800 border-slate-700/50 hover:border-slate-600"
                      : "bg-white hover:bg-slate-50 border-slate-200 hover:border-blue-300"
                  }`}
                >
                  <div className="min-w-0 flex-1 pr-2">
                    <div className={`text-xs font-medium truncate ${
                      isDark ? "text-slate-200 group-hover:text-blue-400" : "text-slate-800 group-hover:text-blue-600"
                    }`}>
                      {p.name}
                    </div>
                    <div className={`text-[11px] truncate ${muted}`}>
                      {p.category?.replace(/_/g, " ") || p.address_text || "Place"}
                    </div>
                  </div>
                  {hasMetres(p.distance_meters) && (
                    <span className={`text-[11px] tabular-nums px-1.5 py-0.5 rounded whitespace-nowrap ${
                      isDark ? "text-slate-400 bg-slate-700/50" : "text-slate-600 bg-slate-100"
                    }`}>
                      {Math.round(p.distance_meters)} m
                    </span>
                  )}
                </button>
              ))}
            </div>
          </section>
        )}

        {/* Quick Location Shortcuts */}
        <div className="flex items-center gap-1.5 flex-wrap text-xs">
          <span className={`text-xs mr-1 ${muted}`}>Go to</span>
          <Link href="/mooroolbark" className={chip}>Mooroolbark coverage</Link>
          <button type="button" onClick={() => onSelectCoordinates(-37.79044, 145.31252)} className={chip}>
            27 Cambridge Rd
          </button>
          <button type="button" onClick={() => onSelectCoordinates(-37.81005, 144.9587)} className={chip}>
            Melbourne CBD
          </button>
          <button type="button" onClick={() => onSelectCoordinates(-33.8848, 151.1960)} className={chip}>
            Sydney Broadway
          </button>
        </div>
        </div>
      {/* Footer: index status */}
      <div className={`address-index p-3 border-t text-xs flex items-center justify-between gap-2 ${
        isDark
          ? "border-slate-800 bg-slate-950/80 text-slate-400"
          : "border-slate-200 bg-white text-slate-500"
      }`}>
        <div className="flex items-center gap-2 min-w-0">
          <span className={`w-2 h-2 flex-none rounded-full ${stats ? "bg-emerald-500" : "bg-slate-400"}`} aria-hidden="true" />
          <span className="tabular-nums truncate" title={stats ?
            `${formatCount(stats.addressCount)} local addresses and ${formatCount(stats.additionalAddressCount ?? 0)} additional Vicmap records. Local index ${stats.dbSizeFormatted}.` : undefined}>
            {formatCount(stats ? stats.addressCount + (stats.additionalAddressCount ?? 0) : undefined)} address records, {formatCount(stats?.placeCount)} places
          </span>
        </div>
        <Link prefetch={false} className="inline-flex items-center gap-1 whitespace-nowrap font-medium hover:underline"
          href={"/explore?" + areaQuery}>
          Compare area <ArrowRight size={14} aria-hidden />
        </Link>
      </div>

      </div>

      {/* Ingestion Modal */}
      {isIngestModalOpen && (
        <div className="fixed inset-0 bg-black/50 backdrop-blur-sm z-50 flex items-center justify-center p-4" onKeyDown={event => { if (event.key === "Escape") setIsIngestModalOpen(false); }}>
          <div role="dialog" aria-labelledby="offline-index-title" className={`border rounded-lg w-full max-w-lg max-h-full overflow-auto p-5 space-y-4 ${
            isDark
              ? "bg-slate-900 border-slate-700 text-slate-100"
              : "bg-white border-slate-300 text-slate-900"
          }`}>
            <div className={`flex items-center justify-between border-b pb-3 ${
              isDark ? "border-slate-800" : "border-slate-200"
            }`}>
              <div className="flex items-center gap-2">
                <Database className="w-5 h-5 text-blue-600" aria-hidden="true" />
                <h3 id="offline-index-title" className="text-sm font-semibold">Manage the offline Australian index</h3>
              </div>
              <button
                type="button"
                onClick={() => setIsIngestModalOpen(false)}
                aria-label="Close"
                className={`inline-flex h-7 w-7 items-center justify-center rounded ${isDark ? "text-slate-400 hover:text-white" : "text-slate-400 hover:text-slate-800"}`}
              >
                <X className="w-4 h-4" aria-hidden="true" />
              </button>
            </div>

            <div className={`space-y-3 text-xs ${isDark ? "text-slate-300" : "text-slate-600"}`}>
              <p>
                Download and index Australian address cadastres (G-NAF) and commercial POIs directly into your local SQLite R*Tree.
              </p>

              <div>
                <label className={`block font-semibold mb-1 ${isDark ? "text-slate-400" : "text-slate-700"}`}>
                  Region preset
                </label>
                <select
                  value={ingestPreset}
                  onChange={(e) => setIngestPreset(e.target.value)}
                  disabled={isIngesting}
                  className={`w-full border rounded-md p-2 focus:outline-none focus:border-blue-500 ${
                    isDark ? "bg-slate-800 border-slate-700 text-slate-200" : "bg-slate-50 border-slate-200 text-slate-900"
                  }`}
                >
                  <option value="melbourne_cbd">Melbourne CBD & Southbank</option>
                  <option value="sydney_inner">Sydney Inner (Broadway, Surry Hills, Newtown, North Sydney)</option>
                  <option value="sydney_cbd">Sydney CBD Core</option>
                  <option value="brisbane_cbd">Brisbane CBD & South Bank</option>
                  <option value="perth_cbd">Perth CBD</option>
                </select>
              </div>

              <div>
                <label className={`block font-semibold mb-1 ${isDark ? "text-slate-400" : "text-slate-700"}`}>
                  Record limit (per type)
                </label>
                <select
                  value={ingestLimit}
                  onChange={(e) => setIngestLimit(parseInt(e.target.value, 10))}
                  disabled={isIngesting}
                  className={`w-full border rounded-md p-2 focus:outline-none focus:border-blue-500 ${
                    isDark ? "bg-slate-800 border-slate-700 text-slate-200" : "bg-slate-50 border-slate-200 text-slate-900"
                  }`}
                >
                  <option value="2000">2,000 places & 2,000 addresses (Quick ~15s)</option>
                  <option value="5000">5,000 places & 5,000 addresses (~30s)</option>
                  <option value="15000">15,000 places & 15,000 addresses (~1.5 min)</option>
                </select>
              </div>

              {/* Ingestion Logs Console */}
              {ingestLogs.length > 0 && (
                <div className={`rounded-md p-3 font-mono text-[11px] border max-h-40 overflow-y-auto space-y-1 ${
                  isDark
                    ? "bg-slate-950 border-slate-800 text-slate-300"
                    : "bg-slate-50 border-slate-200 text-slate-700"
                }`}>
                  {ingestLogs.map((log, i) => (
                    <div key={i} className="leading-tight">
                      {log}
                    </div>
                  ))}
                </div>
              )}
            </div>

            <div className={`flex items-center justify-end gap-2 pt-2 border-t ${
              isDark ? "border-slate-800" : "border-slate-200"
            }`}>
              <button
                type="button"
                onClick={() => setIsIngestModalOpen(false)}
                disabled={isIngesting}
                className={`px-3 py-1.5 rounded-md border text-xs transition ${
                  isDark ? "bg-slate-800 hover:bg-slate-700 text-slate-300 border-slate-700" : "bg-white hover:bg-slate-100 text-slate-700 border-slate-300"
                }`}
              >
                Close
              </button>
              <button
                type="button"
                onClick={handleStartIngest}
                disabled={isIngesting}
                className="px-4 py-1.5 rounded-full address-inspect disabled:opacity-50 text-xs font-semibold flex items-center gap-1.5 transition"
              >
                {isIngesting && <RefreshCw className="w-3.5 h-3.5 animate-spin" aria-hidden="true" />}
                <span>{isIngesting ? "Indexing region…" : "Start ingestion"}</span>
              </button>
            </div>
          </div>
        </div>
      )}
    </aside>
  );
}
