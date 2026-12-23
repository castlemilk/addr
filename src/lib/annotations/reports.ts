/** The browser's half of the optional reports service (scripts/serve-reports.mjs). addr's own server and hosted
 *  Fieldwork have no route for any of this: the page talks to that service on this computer, or to nothing. */
export type Reported = { id: number; thread: number; title: string | null; body: string; reasons: string; reports: number };
export type HiddenPost = Omit<Reported, "reasons" | "reports"> & { hidden: number };
export type Reports = { pending: Reported[]; hidden: HiddenPost[] };
export type ReportAction = "hide" | "restore" | "dismiss";

const STORE = "fieldwork.reports";
const LINK = /^(\d{4,5})\.([\w-]{43})$/;
/** Whether this page was opened on the computer it is served from. */
export const onThisComputer = (hostname: string) => hostname === "127.0.0.1" || hostname === "localhost";
/** The service's port and this run's key, from the part of the terminal's link that never leaves the browser. */
export const reportsLink = (hash: string) => { const value = new URLSearchParams(hash.replace(/^#/, "")).get("reports") ?? ""; return LINK.test(value) ? value : undefined; };

/** Moves the key out of the address bar and into this tab. Closing the tab forgets it. */
export function takeReports() {
  if (!new URLSearchParams(window.location.hash.slice(1)).has("reports")) return;
  const link = reportsLink(window.location.hash);
  window.history.replaceState(null, "", window.location.pathname + window.location.search);
  if (link && onThisComputer(window.location.hostname)) try { window.sessionStorage.setItem(STORE, link); } catch { /* The page then says how to open it again. */ }
}
const access = () => {
  if (typeof window === "undefined" || !onThisComputer(window.location.hostname)) return undefined;
  try { return LINK.exec(window.sessionStorage.getItem(STORE) ?? "") ?? undefined; } catch { return undefined; }
};
export const reportsOn = () => !!access();

/** `off` is set when the service isn't there or this link has ended, which only the terminal can fix. */
export class ReportsError extends Error {
  constructor(message: string, readonly off = false) { super(message); }
}
export async function reports(signal?: AbortSignal, change?: { action: ReportAction; id: number }): Promise<Reports> {
  const link = access();
  if (!link) throw new ReportsError("They stay off until you turn them on from this computer.", true);
  const [, port, key] = link;
  let response: Response;
  try {
    // The same name for both keeps this a request between two ports of one computer.
    response = await fetch(`http://${window.location.hostname}:${port}/reports`, { signal, cache: "no-store", credentials: "omit", redirect: "error", referrerPolicy: "no-referrer",
      method: change ? "POST" : "GET", headers: { Authorization: "Bearer " + key, ...(change && { "Content-Type": "application/json" }) }, body: change && JSON.stringify(change) });
  } catch (error) {
    if (signal?.aborted) throw error;
    throw new ReportsError("The command has stopped, or was never started.", true);
  }
  const body = await response.json().catch(() => null) as (Reports & { error?: string }) | null;
  if (response.status === 401) throw new ReportsError(body?.error ?? "This link has ended.", true);
  if (!response.ok || !Array.isArray(body?.pending) || !Array.isArray(body.hidden)) throw new ReportsError(body?.error ?? "The reports couldn’t be read.");
  return body;
}
