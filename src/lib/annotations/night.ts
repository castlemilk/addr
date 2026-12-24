import { useLayoutEffect, useSyncExternalStore } from "react";

/** Fieldwork's own day and night. It opens in day, and keeps the reader's choice in this browser. */
const STORE = "fieldwork.night";
const listeners = new Set<() => void>();
let chosen: boolean | undefined;
const read = () => {
  if (chosen === undefined) try { chosen = window.localStorage.getItem(STORE) === "1"; } catch { chosen = false; }
  return chosen;
};
function change(night: boolean) {
  chosen = night;
  // Private windows can refuse storage. The choice then lasts until the tab closes.
  try { if (night) window.localStorage.setItem(STORE, "1"); else window.localStorage.removeItem(STORE); } catch { /* Kept in memory. */ }
  listeners.forEach(notify => notify());
}
function subscribe(notify: () => void) {
  const other = (event: StorageEvent) => { if (event.key === STORE || event.key === null) { chosen = undefined; notify(); } };
  listeners.add(notify); window.addEventListener("storage", other);
  return () => { listeners.delete(notify); window.removeEventListener("storage", other); };
}

/** Marks the page itself, so dialogs and scrollbars turn too, and takes the mark off when Fieldwork closes. */
export function useNight(): [boolean, (night: boolean) => void] {
  const night = useSyncExternalStore(subscribe, read, () => false);
  useLayoutEffect(() => {
    const root = document.documentElement;
    if (night) root.dataset.fieldwork = "night"; else delete root.dataset.fieldwork;
    return () => { delete root.dataset.fieldwork; };
  }, [night]);
  return [night, change];
}
