"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import type { Map as MapLibreMap } from "maplibre-gl";
import { SCENE_CLASSES } from "@/lib/scene-types";
import { DEFAULT_DISPLAY, DETAIL_ZOOM, type LayerDisplay, type MapKind, type Neighbourhood, type Origin } from "@/lib/map-estimates/types";

const STORAGE = "addr.map.3d.v1";
// When the whole Objects group is hidden, remember its individual choices
// through a 2D detour or reload in the same tab.
type Preferences = LayerDisplay & { paused?: MapKind[] };
const kinds: MapKind[] = [...SCENE_CLASSES, "roof_fixture", "tree_survey"];
function loadDisplay(): Preferences {
  try {
    const value = JSON.parse(sessionStorage.getItem(STORAGE) ?? "null");
    if (!value || !Array.isArray(value.kinds)) return DEFAULT_DISPLAY;
    const bounded = (n: number, min: number, max: number, fallback: number) =>
      Number.isFinite(n) ? Math.max(min, Math.min(max, Math.round(n))) : fallback;
    return {
      kinds: kinds.filter(k => value.kinds.includes(k)),
      paused: Array.isArray(value.paused) ? kinds.filter(k => k !== "tree" && k !== "building" && k !== "tree_survey" && value.paused.includes(k)) : undefined,
      edges: value.edges !== false,
      texture: value.texture !== false,
      treePhotos: value.treePhotos !== false,
      historicalHeights: value.historicalHeights === true,
      fadeForeground: value.fadeForeground !== false,
      canopyOpacity: bounded(value.canopyOpacity, 15, 100, DEFAULT_DISPLAY.canopyOpacity),
      sun: {
        azimuth: bounded(value.sun?.azimuth, 0, 360, DEFAULT_DISPLAY.sun.azimuth),
        elevation: bounded(value.sun?.elevation, 10, 85, DEFAULT_DISPLAY.sun.elevation),
        shadows: value.sun?.shadows !== false,
      },
      satelliteShadows: value.satelliteShadows === true,
    };
  } catch {
    return DEFAULT_DISPLAY;
  }
}

function surveyFromLink(display: Preferences): Preferences {
  const flag = new URLSearchParams(window.location.search).get("treeSurvey");
  if (flag !== "1" && flag !== "0") return display;
  const active = display.kinds.filter(k => k !== "tree_survey");
  return { ...display, kinds: flag === "1" ? [...active, "tree_survey"] : active };
}

export function useMapDisplay() {
  const [display, setDisplay] = useState(() => surveyFromLink(loadDisplay()));
  const update = (changes: Partial<Preferences>) => setDisplay(current => ({
    ...current, ...(changes.kinds && { paused: undefined }), ...changes,
  }));
  const toggle = (kind: MapKind) => update({ kinds: display.kinds.includes(kind)
    ? display.kinds.filter(k => k !== kind) : [...display.kinds, kind],
    paused: kind === "tree" || kind === "building" || kind === "tree_survey" ? display.paused : undefined });
  useEffect(() => {
    try { sessionStorage.setItem(STORAGE, JSON.stringify(display)); } catch { /* Private browsing. */ }
  }, [display]);
  const enabled = display.kinds.includes("tree_survey");
  useEffect(() => {
    const url = new URL(window.location.href);
    if (enabled) url.searchParams.set("treeSurvey","1");
    else url.searchParams.delete("treeSurvey");
    if (url.href !== window.location.href) window.history.replaceState(window.history.state, "", url);
    const restore = () => setDisplay(surveyFromLink);
    window.addEventListener("popstate",restore);
    return () => window.removeEventListener("popstate",restore);
  }, [enabled]);
  return { display, update, toggle };
}

type State = { data: Neighbourhood | null; phase: "pending" | "ready" | "overview" | "error"; scope: string };

export function propertyZoom(container: HTMLElement) {
  return container.clientWidth < 550 ? 18.3 : 19.1;
}

/** Fetch a buffered circle. Rotate and tilt in place without changing the
 * underlying survey. Both request and response are scoped to the current pin. */
export function useNeighbourhood(map: MapLibreMap | null, enabled: boolean, canopy?: string, roof?: string) {
  const scope = [canopy, roof].join("/");
  const [state, setState] = useState<State>({ scope, phase: "pending", data: null });
  const saved = useRef<{ scope: string; result: Neighbourhood } | null>(null);
  const [version, refresh] = useState(0);
  const retry = useCallback(() => { saved.current = null; refresh(v => v + 1); }, []);
  useEffect(() => {
    if (!enabled || !map) return;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let pending: { origin: Origin; controller: AbortController } | undefined;
    const cancel = () => {
      clearTimeout(timer);
      pending?.controller.abort();
      pending = undefined;
    };
    const scenes = Array.from(new Set([canopy, roof].filter((id): id is string => !!id)));
    const move = (force = false) => {
      const { lng: lon, lat } = map.getCenter();
      const distance = (to: Origin) => Math.hypot((to.lon - lon) * Math.cos(lat * Math.PI / 180), to.lat - lat) * 111320;
      if (map.getZoom() < DETAIL_ZOOM) {
        cancel();
        setState({ scope, phase: "overview", data: null });
        return;
      }
      // A tilt, zoom or rotation should not restart an in-flight scan.
      if (pending && distance(pending.origin) < 32) return;
      cancel();
      const cached = saved.current?.scope === scope ? saved.current : null;
      const last = cached?.result;
      if (!force && last && distance(last.origin) < 32) {
        setState({ scope, phase: "ready", data: last });
        return;
      }
      const previous = last && distance(last.origin) < 90 ? last : null;
      setState({ scope, phase: "pending", data: previous });
      const request = new AbortController();
      pending = { origin: { lat, lon }, controller: request };
      timer = setTimeout(async () => {
        const params = new URLSearchParams({ lat: String(lat), lon: String(lon) });
        for (const id of scenes) params.append("scene", id);
        try {
          const response = await fetch("/api/map/estimates?" + params, { signal: request.signal, cache: "no-store" });
          if (!response.ok) throw new Error("Unavailable");
          const data: Neighbourhood = await response.json();
          if (request.signal.aborted) return;
          saved.current = { result: data, scope };
          setState({ scope, phase: "ready", data });
        } catch {
          if (!request.signal.aborted) setState({ scope, phase: "error", data: previous });
        } finally {
          if (pending?.controller === request) pending = undefined;
        }
      }, 140);
    };
    const moved = () => move();
    const focused = () => { if (!document.hidden) move(true); };
    const initial = requestAnimationFrame(moved);
    map.on("moveend", moved);
    document.addEventListener("visibilitychange", focused);
    return () => {
      cancelAnimationFrame(initial);
      cancel();
      map.off("moveend", moved);
      document.removeEventListener("visibilitychange", focused);
    };
  }, [map, enabled, scope, canopy, roof, version]);
  return state.scope === scope ? { ...state, retry } : { phase: "pending" as const, data: null, scope, retry };
}
