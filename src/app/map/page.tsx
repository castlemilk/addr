"use client";

import { useHomeCount } from "@/lib/homes/client";
import React, { useState, useEffect, useCallback, useRef } from "react";
import dynamic from "next/dynamic";
import { useRouter } from "next/navigation";
import { useMapChecks } from "@/components/records/useMapChecks";
import { useMapGround } from "@/components/ground/useGround";
import { groundOptions, groundChanges } from "@/lib/ground/view";
import Sidebar from "@/components/Sidebar";
import CrmPanel from "@/components/CrmPanel";
import { FeatureKind } from "@/gen/crm/v1/crm_pb";
import { crmClient, bboxPolygonToGeoJson, ROOF_BOX_LABEL } from "@/lib/crm-client";
import type { CrmDrawKind } from "@/lib/crm-client";
import type { ReverseGeocodeResult, Place, Address, AddressIdentity } from "@/lib/geo-engine";
import { nearbyLookup, readAddress, reverseLookup, type AddressDetails } from "@/lib/location-lookup";
import { FLOOD_LAYERS, type PropertyLayer } from "@/lib/property-layers";
import { mapWaterOptions, useMapWater } from "@/components/property/HydroLayers";
import { useStormwater } from "@/components/property/useStormwater";
import { useSurroundings } from "@/components/property/useSurroundings";
import { useServiceAreas } from "@/components/property/useServiceAreas";
import { useMapMarks } from "@/components/property/SurveyMarks";
import { useAssessment } from "@/lib/sites/client";
import { displayOutlines, isDistrictAddress } from "@/lib/explorer/street";
import type { SelectedRoof } from "@/lib/property-roof";
import { daylightFonts } from "@/lib/daylight-fonts";
import { Loader2 } from "lucide-react";

// MapLibre needs a browser. The property panel can render before the map bundle loads.
const MapComponent = dynamic(() => import("@/components/MapComponent"), {
  ssr: false,
  loading: () => (
    <div className="w-full h-full flex flex-col items-center justify-center bg-slate-100 text-slate-600">
      <Loader2 className="w-8 h-8 animate-spin text-teal-700 mb-2" />
      <span className="text-sm font-medium">Loading the map…</span>
    </div>
  ),
});

export default function PropertyMap() {
  const router = useRouter();
  // Default to 27 Cambridge Road, Mooroolbark VIC 3138
  const [selectedLocation, setSelectedLocation] = useState<{ lat: number; lon: number }>({
    lat: -37.79044,
    lon: 145.31252,
  });
  const [reverseResult, setReverseResult] = useState<ReverseGeocodeResult | null>(null);
  const [details, setDetails] = useState<AddressDetails | null>(null);
  const [roof, setRoof] = useState<SelectedRoof | null>(null);
  const [explicitId, setExplicitId] = useState<number>();
  const [lookupIssue, setLookupIssue] = useState("");
  const [isLoadingReverse, setIsLoadingReverse] = useState(true);
  // Keep the register source visible when the Connect service is unavailable.
  const [usingFallbackGeo, setUsingFallbackGeo] = useState(false);
  const [nearbyPlaces, setNearbyPlaces] = useState<Place[]>([]);
  const [nearbyAddresses, setNearbyAddresses] = useState<Address[]>([]);

  const [isDarkMode, setIsDarkMode] = useState(false);
  const toggleTheme = () => setIsDarkMode((prev) => !prev);

  // Layer toggles
  const [showPois, setShowPois] = useState(true);
  const [showAddresses, setShowAddresses] = useState(true);
  const [showHomes, setShowHomes] = useState(true);
  const homeCount = useHomeCount();
  const [hiddenLayers, setHiddenLayers] = useState<PropertyLayer[]>(["nature_strip","elevation","pin_distance","flood_plan","flood_extent"]);
  const [quickSearch, setQuickSearch] = useState({ query: "", version: 0 });
  const [studioEntry, setStudioEntry] = useState<"model" | "photo" | null>(null);
  const setIsDeep3DStudioOpen = useCallback((open: boolean, entry: "model" | "photo" = "model") => {
    setStudioEntry(open ? entry : null);
    const url = new URL(window.location.href);
    if (open) url.searchParams.set("studio", entry === "photo" ? "photo" : "1");
    else url.searchParams.delete("studio");
    window.history.replaceState(null, "", url);
  }, []);
  const studioDeepLink = useRef<"model" | "photo" | false>(false);
  const [nearbyIssue, setNearbyIssue] = useState(false);

  // Per-address CRM state
  const [crmTarget, setCrmTarget] = useState<{ addressId: bigint; uuid:string; fullAddress: string } | null>(null);
  const [crmDraw, setCrmDraw] = useState<{ kind: CrmDrawKind | "scene" } | null>(null);
  const [crmPending, setCrmPending] = useState<{
    kind: FeatureKind;
    addressId: bigint;
    geojson: string;
    label?: string;
    properties?: Record<string, string>;
  } | null>(null);
  const [crmEdit, setCrmEdit] = useState<{
    id: bigint;
    kind: FeatureKind;
    geojson: string;
    label: string | null;
  } | null>(null);
  const [crmRefresh, setCrmRefresh] = useState(0);
  // /?crm=1 opens the Address CRM for the address the first completed lookup resolves. The flag is
  // consumed by that lookup whether or not it found an address, so a later map click never opens
  // the panel unexpectedly.
  const crmDeepLink = useRef(false);
  const openCrmForDeepLink = useCallback((address: Address | null | undefined) => {
    if (!crmDeepLink.current) return;
    crmDeepLink.current = false;
    if (!address || isDistrictAddress(address.uuid) || !Number.isFinite(address.id)) return;
    setCrmTarget({ addressId: BigInt(address.id), uuid:address.uuid, fullAddress: address.full_address });
  }, []);

  const handleDrawComplete = useCallback(
    (ring: [number, number][]) => {
      const kind = crmDraw?.kind;
      setCrmDraw(null);
      if(kind === "scene") {
        const xs=ring.map(p=>p[0]),ys=ring.map(p=>p[1]);
        router.push(`/scenes/new?bounds=${[Math.min(...xs),Math.min(...ys),Math.max(...xs),Math.max(...ys)].join(',')}`);
        return;
      }
      if (!kind || !crmTarget) return;
      const isBox = kind === "box";
      const featureKind =
        kind === "roof"
          ? FeatureKind.ROOF
          : kind === "tree"
          ? FeatureKind.TREE
          : FeatureKind.OBJECT;
      // Headless tooling hook: the latest drawn proposal (read back a drawn
      // box without CRM auth, e.g. in scripts/map-shot.mjs flows).
      if (isBox) {
        (window as unknown as { __addrProposal?: unknown }).__addrProposal = {
          addressId: crmTarget.addressId.toString(),
          fullAddress: crmTarget.fullAddress,
          label: ROOF_BOX_LABEL,
          ring,
          savedAt: new Date().toISOString(),
        };
      }
      setCrmPending({
        kind: featureKind,
        addressId: crmTarget.addressId,
        geojson: bboxPolygonToGeoJson(ring),
        ...(isBox
          ? { label: ROOF_BOX_LABEL, properties: { source: "proposal" } }
          : {}),
      });
    },
    [crmDraw, crmTarget, router]
  );

  const handleEditFeature = useCallback(
    (feature: {
      id: bigint;
      kind: FeatureKind;
      geometryJson: string;
      label: string | null;
    }) => {
      setCrmEdit({
        id: feature.id,
        kind: feature.kind,
        geojson: feature.geometryJson,
        label: feature.label,
      });
    },
    []
  );

  // Keep the editor and its history mounted until the server confirms the edit.
  const handleEditSave = useCallback(async (geometryJson: string) => {
    if (!crmEdit || !crmTarget) throw new Error("No active boundary");
    await crmClient.upsertFeature({
      id: crmEdit.id, addressId: crmTarget.addressId, kind: crmEdit.kind,
      geometryJson, label: crmEdit.label ?? undefined,
    }, { timeoutMs: 20000 });
    setCrmEdit(null);
    setCrmRefresh(value => value + 1);
  }, [crmEdit, crmTarget]);

  const handleEditCancel = useCallback(() => setCrmEdit(null), []);
  const handleGeometryConsumed = useCallback(() => {
    setCrmPending(null);
    setCrmRefresh(value => value + 1);
  }, []);

  const pin=reverseResult?.address;
  const assessment=useAssessment(pin?.suburb?.toUpperCase()==="MOOROOLBARK" && details?.mapping?.surfaceKey ? pin.uuid : undefined);
  const comparison=assessment.data?.site.key===details?.mapping?.surfaceKey ? assessment.data : undefined;
  const water=useMapWater(comparison);
  const {restoreWater}=water;
  const ground=useMapGround(pin && details ? pin.uuid : undefined,details?.mapping?.elevation?.version);
  const {restoreGround}=ground;
  const checks=useMapChecks(pin && details ? pin : undefined);
  const {restoreChecks}=checks;
  const marks=useMapMarks(pin ? details?.mapping?.surveyMarks : undefined);
  const {restoreMarks}=marks;
  const areas=useServiceAreas(pin?.uuid,pin ? details?.serviceAreas : undefined);
  const {restoreAreas}=areas;
  const drains=useStormwater(pin?.uuid,pin ? details?.stormwater : undefined);
  const {restoreDrains}=drains;
  const surroundings=useSurroundings(pin?.uuid,pin ? details?.surroundings : undefined,details?.mapping?.pinCheck);
  const {restoreContext}=surroundings;
  const lookup = useRef<AbortController | null>(null);
  const handleLocationSelect = useCallback(async (lat: number, lon: number, addressId?: number, identity?: AddressIdentity & { street?: boolean; elevation?:boolean; restore?: boolean }) => {
    lookup.current?.abort();
    const controller = new AbortController();
    lookup.current = controller;
    const { signal } = controller;
    const openStudio = studioDeepLink.current;
    studioDeepLink.current = false;
    setStudioEntry(null);
    const layers = new URLSearchParams(window.location.search);
    restoreWater(mapWaterOptions(layers,!!identity?.restore));
    restoreGround(layers,!!identity?.restore);
    restoreChecks(layers,!!identity?.restore);
    restoreAreas(layers);
    restoreDrains(layers,!!identity?.restore);
    restoreContext(layers,!!identity?.restore);
    restoreMarks(layers,!!identity?.restore);
    const showStreet = identity?.street ?? layers.get("street") === "1";
    const showElevation = identity?.elevation ?? layers.get("elevation") === "1";
    setSelectedLocation({ lat, lon });
    setExplicitId(addressId);
    setDetails(null);
    setLookupIssue("");
    setUsingFallbackGeo(false);
    setReverseResult(null);
    setNearbyAddresses([]);
    setNearbyPlaces([]);
    setNearbyIssue(false);
    const hidden:PropertyLayer[]=[];
    if (!showStreet) hidden.push("nature_strip");
    if (!showElevation) hidden.push("elevation");
    if (!identity?.restore || layers.get("pinDistance")!=="1") hidden.push("pin_distance");
    for (const {param,role} of FLOOD_LAYERS) {
      if (layers.get("flood")!=="1" && layers.get(param)!=="1") hidden.push(role);
    }
    setHiddenLayers(hidden);
    setQuickSearch(previous => ({ query: "", version: previous.version + 1 }));
    setIsLoadingReverse(true);
    try {
      let selected: AddressDetails | null = null;
      let result: ReverseGeocodeResult;
      let fallback = false;
      let district: Address[] | undefined;
      if (addressId !== undefined) {
        selected = await readAddress(addressId, identity?.uuid, signal, { allUnits: !!identity?.atPin });
        if (signal.aborted) return;
        const address = selected.address;
        if (identity?.name && identity.name !== address.full_address) {
          setLookupIssue("This search result differs from the local register. Choose another address or select its pin.");
          return;
        }
        addressId = address.id;
        lat = address.lat;
        lon = address.lon;
        setExplicitId(address.id);
        setSelectedLocation({ lat, lon });
        result = { query: { lat, lon }, address, place: null, match_type: "address_only",
          formatted_title: address.full_address, formatted_subtitle: address.suburb ?? "",
          nearby_places: [], nearby_addresses: [], execution_time_ms: 0 };
      } else {
        ({ result, fallback, district } = await reverseLookup(lat, lon, signal));
        if (signal.aborted) return;
        const address = result.address;
        if (address) {
          // Never join a newer remote pin to a different row in the local evidence snapshot.
          const local = await readAddress(address.id, address.uuid, signal, { allUnits: true }).catch(() => null);
          if (signal.aborted) return;
          if (local?.address.uuid === address.uuid && local.address.lat === address.lat && local.address.lon === address.lon) {
            selected = local;
          } else {
            const samePin = [address, ...result.nearby_addresses].filter(a => a.lat === address.lat && a.lon === address.lon);
            const options = [...new Map(samePin.map(a => [a.uuid, a])).values()];
            if (options.length > 1) selected = { address, pin: { count: options.length, options }, mapping: null };
          }
        }
      }
      // A shared marker knows its source. Read that pin directly so two
      // registers within a couple of metres cannot redirect each other's units.
      if (selected && selected.pin.count > 1 && (addressId === undefined || identity?.atPin)) {
        addressId = undefined;
        setExplicitId(undefined);
        result = { ...result, address: null, match_type: result.place ? "poi_only" : "approximate",
          formatted_title: result.place?.name ?? "Several addresses share this point", formatted_subtitle: "" };
      }
      setDetails(selected);
      setReverseResult(result);
      setUsingFallbackGeo(fallback);
      setIsLoadingReverse(false);
      openCrmForDeepLink(selected ? result.address : null);

      const link = new URL(window.location.href);
      if(!identity?.restore) {
        for(const [name,value] of Object.entries(groundChanges(groundOptions(layers,false)))) {
          if(value==null)link.searchParams.delete(name);
        }
      }
      link.searchParams.delete("addressName");
      link.searchParams.delete("crm");
      if(!identity?.restore || !layers.has("checks"))link.searchParams.delete("checkField");
      link.searchParams.delete("selectScene");
      if(!identity?.restore || !layers.has("surroundings") || (!layers.has("vicmapFeature") && !layers.has("vicmapScope"))){
        link.searchParams.delete("vicmapFeature");
        link.searchParams.delete("vicmapVersion");
        link.searchParams.delete("vicmapScope");
        link.searchParams.delete("vicmapPeer");
      }
      if (!identity?.restore || !layers.has("hydroLayers")) link.searchParams.delete("hydroUfi");
      if (!identity?.restore || layers.get("surveyMarks")!=="1") link.searchParams.delete("markUfi");
      if(!identity?.restore || !layers.has("stormwater") || !layers.has("drain")) {
        link.searchParams.delete("drain");
        link.searchParams.delete("drainVersion");
      }
      if (!showStreet || !selected?.mapping?.street?.length) link.searchParams.delete("street");
      if (!showElevation || !selected?.mapping?.elevation) link.searchParams.delete("elevation");
      if (!identity?.restore || !selected?.mapping?.pinCheck || !result.address) link.searchParams.delete("pinDistance");
      if (addressId !== undefined && selected) {
        link.searchParams.set("address", String(addressId));
        link.searchParams.set("addressUuid", selected.address.uuid);
      } else {
        link.searchParams.delete("address");
        link.searchParams.delete("addressUuid");
      }
      link.searchParams.set("lat", String(lat));
      link.searchParams.set("lon", String(lon));
      if (!openStudio) link.searchParams.delete("studio");
      // Preserve the previous property for Back, including the exact unit
      // and the street layer. Hydration and history navigation only canonicalise.
      if (identity?.restore || link.href === window.location.href) window.history.replaceState(null, "", link);
      else window.history.pushState(null, "", link);
      if (openStudio) setStudioEntry(openStudio);

      // A slow or unavailable nearby service must not block the selected property's actions.
      void nearbyLookup(lat, lon, signal, district).then(data => {
        if (signal.aborted) return;
        setNearbyPlaces(data.places);
        setNearbyAddresses(data.addresses);
        if (addressId !== undefined) setReverseResult(previous => previous && {
          ...previous, nearby_places: data.places.slice(0, 8), nearby_addresses: data.addresses.slice(0, 8),
        });
      }).catch(() => { if (!signal.aborted) setNearbyIssue(true); });
    } catch {
      if (!signal.aborted) setLookupIssue("This location could not be loaded. Try another address or select a point on the map.");
    } finally {
      if (!signal.aborted) {
        setIsLoadingReverse(false);
        crmDeepLink.current = false;
      }
    }
  }, [openCrmForDeepLink,restoreWater,restoreMarks,restoreAreas,restoreDrains,restoreContext,restoreGround,restoreChecks]);

  useEffect(() => {
    let cancelled = false;
    const restore = () => {
      if (cancelled || window.location.pathname !== "/map") return;
      const params = new URLSearchParams(window.location.search);
      const rawId = params.get("address");
      const rawUuid = params.get("addressUuid");
      const hasPin = params.has("lat") || params.has("lon");
      const lat = hasPin ? Number(params.get("lat")?.trim() || NaN) : -37.79044;
      const lon = hasPin ? Number(params.get("lon")?.trim() || NaN) : 145.31252;
      crmDeepLink.current = params.get("crm") === "1";
      const studio = params.get("studio");
      studioDeepLink.current = studio === "photo" ? "photo" : studio === "1" && "model";
      if ((rawId !== null && !/^[1-9]\d{0,14}$/.test(rawId))
        || (rawUuid !== null && (!rawId || !/^[a-zA-Z0-9_-]{1,128}$/.test(rawUuid)))) {
        setIsLoadingReverse(false);
        crmDeepLink.current = false;
        studioDeepLink.current = false;
        setLookupIssue("This link contains an invalid address identifier.");
        return;
      }
      if (!Number.isFinite(lat) || !Number.isFinite(lon) || Math.abs(lat) > 85 || Math.abs(lon) > 180) {
        setLookupIssue("This link contains invalid map coordinates.");
        setIsLoadingReverse(false);
        crmDeepLink.current = false;
        studioDeepLink.current = false;
        return;
      }
      void handleLocationSelect(lat, lon, rawId === null ? undefined : Number(rawId), {
        uuid: rawUuid || undefined, name: params.get("addressName") || undefined,
        street: params.get("street")==="1", elevation:params.get("elevation")==="1", restore: true,
      });
      if (params.get("selectScene") === "1") setCrmDraw({kind:"scene"});
    };
    // Strict Mode can tear down the first mount before the lookup consumes
    // a one-shot action. Avoid creating duplicate entries in that case.
    queueMicrotask(restore);
    window.addEventListener("popstate", restore);
    return () => {
      cancelled = true;
      window.removeEventListener("popstate", restore);
      lookup.current?.abort();
    };
  }, [handleLocationSelect]);

  const sharedPin = explicitId === undefined && details && details.pin.count > 1 ? details.pin : null;
  const outlines = React.useMemo(() => displayOutlines(details?.mapping, details?.address.uuid), [details]);
  return (
    <main data-daylight={isDarkMode ? "night" : undefined}
      className={`address-app daylight-tool ${daylightFonts}${isDarkMode ? " address-dark" : ""}${crmDraw || crmEdit ? " address-drawing" : ""}`}>
      {/* Sidebar for Search & POI/Address Display */}
      <Sidebar
        drawing={Boolean(crmDraw || crmEdit)}
        selectedLocation={selectedLocation}
        reverseResult={reverseResult}
        propertyMapping={reverseResult?.address ? details?.mapping ?? null : null}
        comparison={comparison}
        water={water}
        marks={marks}
        areas={areas}
        drains={drains}
        surroundings={surroundings}
        ground={ground}
        checks={checks}
        comparisonError={assessment.error}
        comparisonPending={assessment.pending}
        selectedRoof={!sharedPin && details && roof?.address === reverseResult?.address ? roof : null}
        mappingIssue={reverseResult?.address ? details?.mappingIssue : undefined}
        sharedPin={sharedPin}
        addressCountAtPin={details?.pin.count}
        explicitlySelected={explicitId !== undefined}
        lookupIssue={lookupIssue}
        nearbyIssue={nearbyIssue}
        verifiedAddress={Boolean(details)}
        quickSearch={quickSearch}
        hiddenLayers={hiddenLayers}
        onToggleLayer={role => {
          if (FLOOD_LAYERS.some(layer=>layer.role===role)) {
            const link=new URL(window.location.href);
            link.searchParams.delete("flood");
            for (const layer of FLOOD_LAYERS) {
              if (hiddenLayers.includes(layer.role)===(layer.role===role)) link.searchParams.set(layer.param,"1");
              else link.searchParams.delete(layer.param);
            }
            window.history.replaceState(null,"",link);
          }
          if (role==="nature_strip" || role==="elevation" || role==="pin_distance") {
            const param=role==="nature_strip" ? "street" : role==="pin_distance" ? "pinDistance" : "elevation";
            const link = new URL(window.location.href);
            if (hiddenLayers.includes(role)) link.searchParams.set(param,"1");
            else link.searchParams.delete(param);
            window.history.replaceState(null, "", link);
          }
          setHiddenLayers(hidden => hidden.includes(role)
            ? hidden.filter(value => value !== role) : [...hidden, role]);
        }}
        isLoadingReverse={isLoadingReverse}
        onSelectCoordinates={handleLocationSelect}
        showPois={showPois}
        setShowPois={setShowPois}
        showAddresses={showAddresses}
        setShowAddresses={setShowAddresses}
        homeCount={homeCount}
        showHomes={showHomes}
        setShowHomes={setShowHomes}
        isDarkMode={isDarkMode}
        onToggleTheme={toggleTheme}
        onOpenDeep3D={entry => setIsDeep3DStudioOpen(true, entry)}
        onOpenCrm={(address) => {
          if (!isDistrictAddress(address.uuid)) setCrmTarget({ addressId: BigInt(address.id), uuid:address.uuid, fullAddress: address.full_address });
        }}
        usingFallbackGeo={usingFallbackGeo}
      />

      {/* Main Map View */}
      <div className="address-map">
        <MapComponent
          selectedLocation={selectedLocation}
          onLocationSelect={handleLocationSelect}
          selectedAddress={details ? reverseResult?.address ?? null : null}
          explicitId={explicitId}
          sharedPin={Boolean(sharedPin || (reverseResult?.address && !details))}
          unitAddress={details && details.pin.count > 1 ? details.address : undefined}
          propertyOutlines={reverseResult?.address ? outlines : undefined}
          pinCheck={reverseResult?.address ? details?.mapping?.pinCheck : undefined}
          comparison={comparison}
          waterMap={water}
          marks={marks}
          serviceAreas={areas}
          drains={drains}
          surroundings={surroundings}
          ground={ground}
          checks={checks}
          elevation={reverseResult?.address ? details?.mapping?.elevation : undefined}
          aerialRoof={reverseResult?.address ? details?.mapping?.aerialRoof : undefined}
          canopyScene={details?.mapping?.canopy?.scene}
          currentRoof={roof?.address === reverseResult?.address ? roof : null}
          onRoofReady={setRoof}
          hiddenLayers={hiddenLayers}
          lookupPending={isLoadingReverse || Boolean(lookupIssue)}
          onQuickFilter={query => setQuickSearch(previous => ({ query, version: previous.version + 1 }))}
          nearbyPlaces={nearbyPlaces}
          nearbyAddresses={nearbyAddresses}
          showPois={showPois}
          showAddresses={showAddresses}
          showHomes={showHomes && homeCount > 0}
          isDarkMode={isDarkMode}
          onToggleTheme={toggleTheme}
          isDeep3DStudioOpen={studioEntry !== null}
          inspectPhoto={studioEntry === "photo"}
          setIsDeep3DStudioOpen={setIsDeep3DStudioOpen}
          crmDraw={crmDraw}
          onRequestScene={() => setCrmDraw({kind:"scene"})}
          crmEdit={crmEdit}
          onCrmEditSave={handleEditSave}
          onCrmEditCancel={handleEditCancel}
          onCrmDrawComplete={handleDrawComplete}
          onCrmDrawCancel={() => setCrmDraw(null)}
          proposalAddressId={crmTarget?.addressId ?? null}
          proposalRefresh={crmRefresh}
        />

      </div>

      {/* Per-address CRM editor */}
      <CrmPanel
        key={crmTarget?.addressId.toString() ?? "closed"}
        isOpen={crmTarget !== null && crmDraw === null && crmEdit === null}
        addressId={crmTarget?.addressId ?? null}
        fullAddress={crmTarget?.fullAddress ?? ""}
        addressUuid={crmTarget?.uuid}
        currentLocation={selectedLocation}
        refreshToken={crmRefresh}
        pendingGeometry={crmPending}
        onGeometryConsumed={handleGeometryConsumed}
        onRequestDraw={(kind) => setCrmDraw({ kind })}
        onEditFeature={handleEditFeature}
        editingFeatureId={crmEdit ? crmEdit.id.toString() : null}
        onClose={() => {
          setCrmTarget(null);
          setCrmDraw(null);
        }}
      />
    </main>
  );
}
