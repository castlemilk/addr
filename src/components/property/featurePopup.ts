import { Popup, type LngLat } from "maplibre-gl";
import { ELEVATION_NOTE, loadGround, localGround } from "@/lib/elevation";

export function featurePopup(panel: HTMLElement, offset: number) {
  // Focus the scrollable region first. Focusing the last action scrolls the
  // heading and ground reading out of view when the map is short.
  panel.tabIndex = 0;
  panel.setAttribute("role", "region");
  panel.setAttribute("aria-label", "Map feature details");
  // Leave room for the tip with a side anchor on a narrow phone.
  return new Popup({ offset, maxWidth: "min(244px, calc(66cqw - 16px))", className: "map-inspection" });
}

export function groundReading(label: string, metres: number | null, reading = document.createElement("p")) {
  reading.className = "map-ground-reading";
  reading.title = "Metres above Australian Height Datum. " + ELEVATION_NOTE;
  reading.textContent = metres == null
    ? "Ground level unavailable here"
    : label + " ≈ " + metres.toFixed(1) + " m AHD";
  return reading;
}

// The flat map has no DEM. Read the masked source at the actual tap instead of
// taking the nearest contour, address pin or padded display pixel.
export function inspectGround(panel: HTMLElement, popup: Popup, point: LngLat, version: string) {
  const pending = document.createElement("p");
  pending.setAttribute("role", "status");
  pending.textContent = "Reading ground level…";
  panel.append(pending);
  const origin = { lon: point.lng, lat: point.lat };
  const request = new AbortController();
  popup.once("close", () => request.abort());
  void loadGround(origin, 1, version, AbortSignal.any([request.signal, AbortSignal.timeout(5000)]))
    .catch(() => null)
    .then(grid => {
      if (request.signal.aborted || !popup.isOpen()) return;
      const value = grid && localGround(grid, origin)(0, 0);
      groundReading("Ground here", value, pending);
      popup.setLngLat(point);
    });
}
