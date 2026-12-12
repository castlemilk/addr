import { useEffect, useRef, useState } from "react";
import { LngLat, Marker, type Map as PropertyMap } from "maplibre-gl";
import { MapPin, X } from "lucide-react";
import type { Address, AddressSelection, Place } from "@/lib/geo-engine";
import { isDistrictAddress } from "@/lib/explorer/street";
import { addressMapLabel } from "@/lib/address-matches";
import { addressLabel, nearbyLookup } from "@/lib/location-lookup";

type Pin = { record: Address | Place; title: string; shared?: boolean };
type Props = {
  map: PropertyMap;
  addresses?: Address[];
  places?: Place[];
  selectedUuid?: string;
  origin: { lat: number; lon: number } | null;
  unitAddress?: Address;
  onSelect: AddressSelection;
};

// Multiple units on a single pin are different from close neighbours. Only the
// address lookup can resolve the full set of units from truncated nearby data.
const pointKey = (row: Address) => (isDistrictAddress(row.uuid) ? "district/" : "local/") + row.lat + "/" + row.lon;
function nearbyPins({ addresses, places, selectedUuid, unitAddress }: Omit<Props, "map" | "onSelect" | "origin">) {
  const byPoint = new Map<string, Pin>();
  // The address register already knows about other units at this point.
  // Keep their picker available while the nearby list is loading or offline.
  if (unitAddress) {
    byPoint.set(pointKey(unitAddress), {
      record: unitAddress, title: addressLabel(unitAddress.full_address), shared: true,
    });
  }
  for (const record of addresses ?? []) {
    const key = pointKey(record);
    const first = byPoint.get(key);
    if (first) first.shared = true;
    else byPoint.set(key, { record, title: addressLabel(record.full_address) });
  }
  const pins = [...byPoint.values()].filter(pin => pin.shared || pin.record.uuid !== selectedUuid);
  for (const record of places ?? []) pins.push({ record, title: record.name });
  return pins;
}

function choose({ record, shared }: Pin, onSelect: AddressSelection) {
  if ("full_address" in record) {
    onSelect(record.lat, record.lon, record.id, { uuid: record.uuid, name: record.full_address, atPin: shared });
  } else {
    onSelect(record.lat, record.lon);
  }
}

// Moving the camera should reveal the next street without changing the
// selected property, its evidence or the sidebar's distance measurements.
function useCameraResults(map: PropertyMap, origin: Props["origin"], enabled: boolean) {
  type Point = { data: Awaited<ReturnType<typeof nearbyLookup>>; origin: Props["origin"] };
  const [view, setView] = useState<Point>();
  useEffect(() => {
    if (!enabled || !origin) return;
    const home = new LngLat(origin.lon, origin.lat);
    let timer: ReturnType<typeof setTimeout>;
    let controller: AbortController | undefined;
    let loaded: LngLat | undefined;
    function update() {
      clearTimeout(timer);
      controller?.abort();
      const centre = map.getCenter();
      if (map.getZoom() < 16 || centre.distanceTo(home) < 70) {
        loaded = undefined;
        setView(undefined);
        return;
      }
      if (loaded && centre.distanceTo(loaded) < 50) return;
      timer = setTimeout(() => {
        controller = new AbortController();
        const { signal } = controller;
        void nearbyLookup(centre.lat, centre.lng, signal).then(data => {
          if (signal.aborted) return;
          loaded = centre;
          setView({ data, origin });
        }).catch(() => { /* Keep the selected property's pins if the service goes offline. */ });
      }, 140);
    }
    map.on("moveend", update);
    if (!map.isMoving()) update();
    return () => {
      map.off("moveend", update);
      clearTimeout(timer);
      controller?.abort();
    };
  }, [enabled, map, origin]);
  return view?.origin === origin ? view.data : undefined;
}

export default function NearbyMarkers({ map, addresses, places, selectedUuid, unitAddress, origin, onSelect }: Props) {
  const camera = useCameraResults(map, origin, !!addresses || !!places);
  const renderedAddresses = addresses && (camera?.addresses ?? addresses);
  const renderedPlaces = places && (camera?.places ?? places);
  const [choices, setChoices] = useState<Pin[]>([]);
  const dialog = useRef<HTMLDialogElement>(null);
  const focusedUnit = useRef<Address | null>(null);

  useEffect(() => {
    const pins = nearbyPins({ addresses: renderedAddresses, places: renderedPlaces, selectedUuid, unitAddress });
    const targets = pins.map(pin => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "full_address" in pin.record ? "custom-address-marker" : "custom-poi-marker";
      if (pin.shared) button.dataset.shared = "true";
      if (unitAddress && pin.record === unitAddress) button.dataset.current = "true";
      if ("full_address" in pin.record) button.dataset.uuid = pin.record.uuid;
      const marker = new Marker({ element: button }).setLngLat([pin.record.lon, pin.record.lat]).addTo(map);
      const group = [pin];
      button.onclick = event => {
        event.stopPropagation();
        if (group.length === 1) return choose(pin, onSelect);
        setChoices(group.slice());
        dialog.current?.showModal();
      };
      return { button, marker, group };
    });

    // Recompute when the camera settles. A pin outside the viewport or behind
    // a control should never be a tab stop. Keep every clustered result reachable.
    const layout = () => {
      const canvas = map.getContainer();
      const bounds = canvas.getBoundingClientRect();
      const controls = [...(canvas.parentElement?.querySelectorAll(
        ".map-toolbar > *, .model-dock, .map-camera, .map-review, .maplibregl-ctrl") ?? [])]
        .map(el => el.getBoundingClientRect()).filter(rect => rect.width && rect.height);
      const shown: { x: number; y: number; group: Pin[]; button: HTMLButtonElement }[] = [];
      for (const { marker, button, group } of targets) {
        const { x, y } = map.project(marker.getLngLat());
        const left = bounds.left + x, top = bounds.top + y;
        const covered = x < 14 || x > bounds.width - 14 || y < 14 || y > bounds.height - 14 ||
          controls.some(r => left >= r.left - 14 && left <= r.right + 14 && top >= r.top - 14 && top <= r.bottom + 14);
        const neighbour = shown.find(other => Math.abs(x - other.x) < 28 && Math.abs(y - other.y) < 28);
        delete button.dataset.number;
        button.inert = covered || !!neighbour;
        group.length = 1;
        if (covered) continue;
        if (neighbour) neighbour.group.push(group[0]);
        else shown.push({ x, y, group, button });
      }
      for (const { button, group, x, y } of shown) {
        const count = group.length;
        const title = count > 1 ? `Choose from ${count} nearby locations`
          : group[0].shared ? "Choose an address at this shared point" : group[0].title;
        button.title = title;
        button.setAttribute("aria-label", title);
        if (count > 1) {
          button.dataset.count = String(count);
          button.setAttribute("aria-haspopup", "dialog");
        } else {
          delete button.dataset.count;
          button.removeAttribute("aria-haspopup");
          const { record, shared } = group[0];
          if (shared || !("full_address" in record) || map.getZoom() < 17) continue;
          const label = addressMapLabel(record);
          if (!label) continue;
          const half = Math.max(13, 6 + 4 * label.length);
          const free = x > half && x < bounds.width - half &&
            !shown.some(p => p.button !== button && Math.abs(p.x - x) < half * 2 + 4 && Math.abs(p.y - y) < 26) &&
            !controls.some(r => bounds.left + x >= r.left - half && bounds.left + x <= r.right + half &&
              bounds.top + y >= r.top - 14 && bounds.top + y <= r.bottom + 14);
          if (free) button.dataset.number = label;
        }
      }
    };
    layout();
    // A late nearby response rebuilds the marker elements. Preserve keyboard
    // focus only if the very same unit picker held it before the rebuild.
    const picker = targets.find(target => target.group[0].record === unitAddress)?.button;
    if (unitAddress && focusedUnit.current === unitAddress) picker?.focus({ preventScroll: true });
    focusedUnit.current = null;
    map.on("moveend", layout);
    map.on("resize", layout);
    return () => {
      map.off("moveend", layout);
      map.off("resize", layout);
      if (unitAddress && picker === document.activeElement) focusedUnit.current = unitAddress;
      targets.forEach(({ marker }) => marker.remove());
    };
  }, [map, renderedAddresses, renderedPlaces, selectedUuid, unitAddress, onSelect]);

  return <dialog ref={dialog} className="nearby-choices" aria-labelledby="nearby-heading"
    onClick={event => { if (event.target === event.currentTarget) dialog.current?.close(); }}>
    <section>
      <header>
        <h2 id="nearby-heading">Choose a location</h2>
        <button type="button" aria-label="Close nearby locations" onClick={() => dialog.current?.close()}><X size={18}/></button>
      </header>
      <ul>
        {choices.map((pin, index) => <li key={index}>
          <button type="button" onClick={() => { dialog.current?.close(); choose(pin, onSelect); }}>
            <MapPin size={16}/>
            <span>{pin.title}{pin.shared && <small>
              {isDistrictAddress(pin.record.uuid) ? "View Vicmap addresses here" : "View local addresses here"}
            </small>}</span>
          </button>
        </li>)}
      </ul>
    </section>
  </dialog>;
}
