// Keep the existing default for each journey. Allow one explicit renderer
// across the property checks, including hosts without hardware WebGL.
export function graphicsArgs(defaultRenderer = "software") {
  const choice = process.env.ADDR_SOFTWARE_GL;
  const software = choice === "1" || (choice !== "0" && defaultRenderer === "software");
  return software
    ? ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
    : ["--enable-gpu"];
}

// Runs in the page. A stalled optional street tile must not block checks of
// local geometry. Require the selected base, local vectors, every other source
// (including satellite imagery) and the property overlay when requested.
export function mapReady({property=true,satellite=false,flat=false}={}) {
  const map=window.__addrMap;
  const base=map?.getLayer("base-raster-layer")?.source;
  if (!base || map.isMoving() || (flat && map.getPitch()!==0)) return false;
  if (satellite && base!=="satellite-raster") return false;
  if (!map.getSource("local-vector") || !map.isSourceLoaded("local-vector")) return false;
  if (property && !map.getLayer("selected-property-lines")) return false;
  if (map.isStyleLoaded()) return true;
  const fallback="osm-raster-fallback";
  return base===fallback && !map.isSourceLoaded(fallback) &&
    Object.keys(map.getStyle().sources).every(id=>id===fallback || map.isSourceLoaded(id));
}
