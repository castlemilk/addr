import { loadGround, type GroundGrid } from "@/lib/elevation";
import { studioTerrain, type StudioGround } from "@/lib/studio-terrain";
import { useEffect, useMemo, useState } from "react";
import {
  generateDeep3DHeightmap, loadCenteredSatelliteCanvas, type AerialWindow, type Deep3DModelOutput, type Deep3DTerrain,
} from "@/lib/deep-3d-model";
import type { SatelliteVintage } from "@/lib/google-maps-style";
import { AERIAL_SIZE, fetchStudioDepth, GRID_SIZE, loadRoofPhoto, type StudioFrame } from "@/lib/studio-site";

/** Imagery, relative depth and the roof have independent lifetimes. A late response must
 * never replace a newer selection or put a dismissed studio back into a loading state. */
export function useSurface(frame: StudioFrame, vintage: SatelliteVintage | "source", depth: boolean, vegetation: boolean,
  version?:string, eave=3) {
  const [retry, setRetry] = useState(0);
  const [image, setImage] = useState<{ key: string; value: AerialWindow | null }>();
  const [terrain, setTerrain] = useState<{ frame: StudioFrame; value: Deep3DTerrain | null }>();
  const [groundAttempt, setGroundAttempt] = useState(0);
  const [mapped, setMapped] = useState<{ frame:StudioFrame; version:string; attempt:number; grid:GroundGrid | null }>();
  const model = mapped?.frame === frame && mapped.version === version && mapped.attempt === groundAttempt
    ? mapped.grid : undefined;
  const ground=useMemo(()=>model ? studioTerrain(frame,model,eave) : null,[frame,model,eave]);
  const [grid, setGrid] = useState<{ ground:StudioGround | null; frame: StudioFrame; source?: AerialWindow | null; depth: Deep3DTerrain | null; trees: boolean; value: Deep3DModelOutput | null }>();
  const key = [frame.lat, frame.lon, frame.zoom, frame.photo?.sha, vintage, retry].join("/");
  const source = image?.key === key ? image.value : undefined;
  const tile = depth && terrain?.frame === frame ? terrain.value : null;
  const texture=vegetation ? source : null;
  const current = grid && grid.frame === frame && grid.source === texture && grid.depth === tile &&
    grid.trees === vegetation && grid.ground === ground ? grid : undefined;
  const relief=current?.value ?? null;

  useEffect(()=>{
    if (!version) return;
    const request=new AbortController();
    void loadGround(frame,frame.width,version,AbortSignal.any([request.signal,AbortSignal.timeout(10000)]))
      .catch(()=>null)
      .then(grid=>{ if (!request.signal.aborted) setMapped({frame,version,attempt:groundAttempt,grid}); });
    return ()=>request.abort();
  },[frame,version,groundAttempt]);

  useEffect(() => {
    const request = new AbortController();
    const { signal } = request;
    const load = vintage === "source"
      ? loadRoofPhoto(frame, AbortSignal.any([signal, AbortSignal.timeout(45000)]))
      : loadCenteredSatelliteCanvas(frame.lat, frame.lon, vintage, frame.zoom, AERIAL_SIZE, signal);
    void load
      .then(value => { if (!signal.aborted) setImage({ key, value }); })
      .catch(() => { if (!signal.aborted) setImage({ key, value: null }); });
    return () => request.abort();
  }, [frame, vintage, key]);

  useEffect(() => {
    if (!depth) return;
    const request = new AbortController();
    void fetchStudioDepth(frame, AbortSignal.any([request.signal, AbortSignal.timeout(15000)]))
      .catch(() => null)
      .then(value => { if (!request.signal.aborted) setTerrain({ frame, value }); });
    return () => request.abort();
  }, [frame, depth]);

  useEffect(() => {
    if (!ground && !tile && !texture?.loaded) return;
    let stale = false;
    void generateDeep3DHeightmap({
      imageSource: texture?.canvas ?? null,
      ground,
      resolution: GRID_SIZE,
      footprint: frame.footprint,
      vegetation,
      terrain: tile,
      terrainReliefMeters: 8,
    }).catch(() => null).then(value => {
      if (!stale) setGrid({ frame, ground, source:texture, depth: tile, trees: vegetation, value });
    });
    return () => { stale = true; };
  }, [texture, frame, tile, vegetation, ground]);

  return {
    aerial: source?.loaded ? source.canvas : null,
    loading: source === undefined,
    missing: source !== undefined && !source?.loaded,
    partial: Boolean(source?.loaded && source.loaded < source.total),
    ground:relief?.datum!=null ? ground : null,
    waitingForGround:!!version && (model===undefined || (!!ground && !current)),
    groundUnavailable:!!version && model!==undefined && (!ground || current?.value===null),
    relief, waitingForDepth: depth && terrain?.frame !== frame,
    depthUnavailable: depth && terrain?.frame === frame && !terrain.value,
    retryImage: () => setRetry(n => n + 1),
    retryGround: () => setGroundAttempt(n => n + 1),
  };
}
