"use client";

import Link from "next/link";
import { FIELDWORK_URL } from "@/lib/fieldwork-url";
import { recordQuery } from "@/lib/records/client";
import React, { useCallback, useEffect, useEffectEvent, useRef, useState } from "react";
import {
  FeatureKind,
  GetAddressCrmResponse,
  Poi,
} from "@/gen/crm/v1/crm_pb";
import { ConnectError, Code } from "@connectrpc/connect";
import {
  getCrmToken,
  setCrmToken,
  crmClient,
  probeCrm,
  CRM_SCOPE_LABELS,
} from "@/lib/crm-client";
import type { CrmDrawKind } from "@/lib/crm-client";
import { clashText, emptyMeta, metaForm as metaFields, rebase, savedAt, unsaved, type MetaForm } from "@/lib/crm-form";
import {
  X,
  KeyRound,
  ShieldCheck,
  Save,
  Trash2,
  Pencil,
  Plus,
  Loader2,
  Trees,
  Home,
  Box,
  MapPin,
  Copy,
  Check,
  ListTree,
  ExternalLink,
} from "lucide-react";

interface CrmPanelProps {
  isOpen: boolean;
  addressId: bigint | null;
  fullAddress: string;
  addressUuid?: string;
  currentLocation: { lat: number; lon: number };
  refreshToken: number;
  pendingGeometry: {
    kind: FeatureKind;
    addressId: bigint;
    geojson: string;
    label?: string;
    properties?: Record<string, string>;
  } | null;
  onGeometryConsumed: () => void;
  onRequestDraw: (kind: CrmDrawKind) => void;
  onEditFeature: (feature: {
    id: bigint;
    kind: FeatureKind;
    geometryJson: string;
    label: string | null;
  }) => void;
  editingFeatureId: string | null;
  onClose: () => void;
}

const STATUS_OPTIONS = ["", "lead", "quoted", "won", "lost", "archived"];
// Append-only pipeline reports (eyes checkpoints) arrive as POIs in this category.
// They are observations for the reviewer, never labels or accuracy claims.
export const PIPELINE_CHECKPOINT_CATEGORY = "pipeline-checkpoint";
export const isHttpUrl = (value: string) => /^https?:\/\/\S+$/i.test(value.trim());

const emptyPoi = { name: "", category: "", phone: "", website: "", notes: "" };
const poiFields = (poi: Poi) => ({ name: poi.name, category: poi.category ?? "", phone: poi.phone ?? "", website: poi.website ?? "", notes: poi.notes ?? "" });

/** Takes the keyboard to the answer that changes nothing, and back to where it was after. */
function Question({ text, yes, go, no }: { text: string; yes: string; go: () => void; no: () => void }) {
  const keep = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    const from = document.activeElement;
    keep.current?.focus();
    return () => { if (from instanceof HTMLElement && from.isConnected) from.focus(); };
  }, []);
  return <div role="group" aria-label={text} className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-red-500/30 bg-red-500/10 px-2.5 py-2 text-xs text-red-200">
    <p className="min-w-0 flex-1">{text}</p>
    <div className="flex shrink-0 gap-2">
      <button ref={keep} type="button" onClick={no} className="rounded-lg bg-slate-800 px-3 py-1.5 font-semibold text-slate-100 hover:bg-slate-700">Keep it</button>
      <button type="button" onClick={go} className="rounded-lg bg-red-600 px-3 py-1.5 font-semibold text-white hover:bg-red-500">{yes}</button>
    </div></div>;
}

function CopyableCode({ value }: { value: string }) {
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(value);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      setCopied(false);
    }
  };
  return (
    <span className="inline-flex items-center gap-1 min-w-0 max-w-full">
      <code className="truncate rounded bg-slate-950 px-1.5 py-0.5 text-[10px] text-cyan-200 border border-slate-800" title={value}>
        {value}
      </code>
      <button
        type="button"
        onClick={copy}
        className="p-1 rounded hover:bg-slate-700 text-slate-300 shrink-0"
        aria-label={copied ? "Copied report path" : "Copy report path"}
        title={copied ? "Copied" : "Copy"}
      >
        {copied ? <Check className="w-3 h-3 text-emerald-400" /> : <Copy className="w-3 h-3" />}
      </button>
    </span>
  );
}

function errorMessage(error: unknown): string {
  if (error instanceof ConnectError) {
    return `${error.code}: ${error.rawMessage}`;
  }
  return String(error);
}

export default function CrmPanel({
  isOpen,
  addressId,
  fullAddress,
  addressUuid,
  currentLocation,
  refreshToken,
  pendingGeometry,
  onGeometryConsumed,
  onRequestDraw,
  onEditFeature,
  editingFeatureId,
  onClose,
}: CrmPanelProps) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const element = dialog.current;
    if (!isOpen || !element) return;
    element.showModal();
    return () => element.close();
  }, [isOpen]);
  const jump = (id: string) => {
    const section = dialog.current?.querySelector<HTMLElement>("#" + id);
    const body = section?.closest<HTMLElement>(".crm-body");
    if (!section || !body) return;
    section.focus({ preventScroll: true });
    body.scrollTop += section.getBoundingClientRect().top - body.getBoundingClientRect().top - 16;
  };
  const [token, setToken] = useState("");
  const [principal, setPrincipal] = useState<{
    name: string;
    roles: string[];
    scopes: string[];
    keyLabel: string | null;
  } | null>(null);
  const [state, setState] = useState<GetAddressCrmResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [drawingAttempt, setDrawingAttempt] = useState(0);
  const [drawingError, setDrawingError] = useState("");
  const hasDrawing = !!pendingGeometry && pendingGeometry.addressId === addressId;
  const [metaForm, setMetaForm] = useState(emptyMeta);
  // The saved copy the form started from. Anything different in the form was typed here.
  const [metaBase, setMetaBase] = useState(emptyMeta);
  const [poiForm, setPoiForm] = useState(emptyPoi);
  const [editingPoi, setEditingPoi] = useState<Poi | null>(null);
  // One question at a time: what's about to go, and how. Nothing happens until it's answered.
  const [asking, setAsking] = useState<{ id: string; text: string; yes: string; go: () => void } | null>(null);
  // Read-only disclosure of a spatial feature's provenance properties (e.g. reviewer source keys).
  const [shownProperties, setShownProperties] = useState<Set<string>>(() => new Set());
  const toggleProperties = (id: string) =>
    setShownProperties((current) => {
      const next = new Set(current);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });

  const has = useCallback(
    (scope: string) => principal?.scopes.includes(scope) ?? false,
    [principal]
  );

  const signIn = useCallback(async () => {
    setCrmToken(token);
    setError(null);
    setBusy(true);
    try {
      const who = await crmClient.whoAmI({});
      setPrincipal({
        name: who.principal,
        roles: who.roles,
        scopes: who.scopes,
        keyLabel: who.keyLabel ?? null,
      });
    } catch (err) {
      setToken("");
      setCrmToken("");
      setPrincipal(null);
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  }, [token]);

  const read = useCallback(async () => {
    if (!addressId) return;
    setBusy(true);
    setError(null);
    try {
      return await crmClient.getAddressCrm({ addressId });
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  }, [addressId]);
  // Reading the record again, after a place or a boundary is saved, keeps words typed here and not saved yet.
  const show = (response: GetAddressCrmResponse) => {
    setState(response);
    const next = rebase(metaBase, metaForm, metaFields(response.meta));
    setMetaForm(next.form);
    setMetaBase(next.base);
  };
  const load = async () => {
    const response = await read();
    if (response) show(response);
  };

  // Sign in on open: probe anonymous access first, fall back to any stored
  // key. Anonymous-first heals stale stored keys (a noauth dev server signs
  // in as local admin even when an old key lingers in localStorage) and keeps
  // keyed deployments working with one extra round trip.
  useEffect(() => {
    if (!isOpen) return;
    let cancelled = false;
    const applyWho = (who: {
      principal: string;
      roles: string[];
      scopes: string[];
      keyLabel?: string;
    }) => {
      if (cancelled) return;
      setPrincipal({
        name: who.principal,
        roles: who.roles,
        scopes: who.scopes,
        keyLabel: who.keyLabel ?? null,
      });
    };
    // connect-web v1 surfaces dead-service network failures as
    // Code.Unknown (connection refused yields no response to map); treat
    // Unavailable the same so the unreachable hint fires either way.
    const isUnreachable = (err: unknown) =>
      err instanceof ConnectError &&
      (err.code === Code.Unavailable || err.code === Code.Unknown);
    const existing = getCrmToken();
    probeCrm()
      .then((who) => {
        if (cancelled) return;
        if (existing && getCrmToken() === existing) setCrmToken("");
        setError(null);
        setToken("");
        applyWho(who);
      })
      .catch((anonErr: unknown) => {
        if (cancelled) return;
        if (!existing) {
          setPrincipal(null);
          if (isUnreachable(anonErr)) {
            setError(
              "CRM service unreachable — is the Go service running (task start:server)?"
            );
          }
          return;
        }
        setToken(existing);
        crmClient
          .whoAmI({})
          .then(applyWho)
          .catch((keyErr: unknown) => {
            if (cancelled) return;
            setPrincipal(null);
            if (isUnreachable(keyErr)) {
              setError(
                "CRM service unreachable — is the Go service running (task start:server)?"
              );
            } else if (
              keyErr instanceof ConnectError &&
              keyErr.code === Code.Unauthenticated
            ) {
              // Stored key is dead (revoked/rotated): drop it so the next
              // open doesn't retry it, and leave the sign-in form ready.
              setToken("");
              setCrmToken("");
              setError("Stored API key was rejected — paste a fresh key below.");
            }
          });
      });
    return () => {
      cancelled = true;
    };
  }, [isOpen]);

  const showLatest = useEffectEvent(show);
  // Load address state once authenticated
  useEffect(() => {
    if (!isOpen || !principal || !addressId || hasDrawing) return;
    let stale = false;
    queueMicrotask(() => { if (!stale) void read().then(response => { if (!stale && response) showLatest(response); }); });
    return () => { stale = true; };
  }, [isOpen, principal, addressId, refreshToken, read, hasDrawing]);

  // Persist a completed boundary drawing. A new roof drawing replaces the
  // existing roof override (if any): records carry a single ring, and the
  // batch applier would otherwise race two roof rows nondeterministically.
  const submitDrawing = useEffectEvent(async (drawing: NonNullable<CrmPanelProps["pendingGeometry"]>) => {
    setDrawingError("");
    try {
      const existingRoof = drawing.kind === FeatureKind.ROOF
        ? state?.features.findLast(feature => feature.kind === FeatureKind.ROOF) : undefined;
      await crmClient.upsertFeature({
        id: existingRoof?.id, addressId: drawing.addressId, kind: drawing.kind,
        geometryJson: drawing.geojson, label: drawing.label, properties: drawing.properties,
      }, { timeoutMs: 20000 });
      onGeometryConsumed();
    } catch (err) {
      setDrawingError(errorMessage(err));
    }
  });

  // One submission per completed drawing. An unrelated render or reloading the
  // CRM state must never submit a second copy of a new feature.
  useEffect(() => {
    if (!pendingGeometry || pendingGeometry.addressId !== addressId) return;
    let stale = false;
    queueMicrotask(() => { if (!stale) void submitDrawing(pendingGeometry); });
    return () => { stale = true; };
  }, [pendingGeometry, addressId, drawingAttempt]);

  const saveMeta = async () => {
    if (!addressId) return;
    setBusy(true);
    setError(null);
    try {
      // Saving writes every field, so start from the record as it is now, not as it was when this opened.
      const response = await crmClient.getAddressCrm({ addressId });
      const latest = metaFields(response.meta);
      const { form, clashes } = rebase(metaBase, metaForm, latest);
      setState(response);
      setMetaForm(current => rebase(metaForm, current, form).form);
      setMetaBase(latest);
      if (clashes.length) {
        setError(clashText(clashes, latest, response.meta?.updatedBy));
        return;
      }
      const { tags, ...rest } = form;
      const { meta } = await crmClient.updateAddressMeta({ addressId, ...rest, tags: tags.split(",").map((tag) => tag.trim()).filter(Boolean) });
      const saved: MetaForm = metaFields(meta);
      setState(current => current && Object.assign(current.clone(), { meta }));
      setMetaForm(current => rebase(form, current, saved).form);
      setMetaBase(saved);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  };

  const deleteFeature = async (id: bigint) => {
    setBusy(true);
    setError(null);
    try {
      await crmClient.deleteFeature({ id });
      await load();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  };

  const savePoi = async () => {
    if (!addressId) return;
    setBusy(true);
    setError(null);
    try {
      if (editingPoi) {
        await crmClient.updatePoi({
          id: editingPoi.id,
          name: poiForm.name,
          category: poiForm.category,
          phone: poiForm.phone,
          website: poiForm.website,
          notes: poiForm.notes,
        });
      } else {
        await crmClient.createPoi({
          name: poiForm.name,
          category: poiForm.category,
          phone: poiForm.phone,
          website: poiForm.website,
          notes: poiForm.notes,
          latitude: currentLocation.lat,
          longitude: currentLocation.lon,
          addressId,
        });
      }
      setPoiForm(emptyPoi);
      setEditingPoi(null);
      await load();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  };

  const deletePoi = async (id: bigint) => {
    setBusy(true);
    setError(null);
    try {
      await crmClient.deletePoi({ id });
      await load();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  };

  if (!isOpen) return null;

  const ask = (id: string, text: string, yes: string, go: () => void) => setAsking({ id, text, yes, go: () => { setAsking(null); go(); } });
  const question = (id: string) => asking?.id === id && <Question text={asking.text} yes={asking.yes} go={asking.go} no={() => setAsking(null)} />;
  const leave = () => {
    const lost = unsaved(metaBase, metaForm, poiForm, editingPoi ? poiFields(editingPoi) : emptyPoi);
    if (lost && state) ask("close", `Close without saving? You changed ${lost}.`, "Close and lose it", onClose);
    else onClose();
  };
  const inputClass =
    "w-full px-2.5 py-1.5 rounded-lg bg-slate-950/70 border border-slate-700 text-xs text-slate-100 focus:outline-none focus:border-blue-500";

  return (
    <dialog ref={dialog} data-daylight="night" className="address-crm" aria-labelledby="crm-title" aria-describedby="crm-address"
      onCancel={event => { event.preventDefault(); if (asking) setAsking(null); else if (!hasDrawing) leave(); }}>
      <div className="crm-content">
        {/* Header */}
        <header className="crm-header">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center space-x-2">
            <ShieldCheck className="w-5 h-5 text-emerald-400" />
            <div>
              <h2 id="crm-title">Address CRM</h2>
              <div id="crm-address">{fullAddress || "No address selected"}</div>
            </div>
          </div>
          <div className="flex items-center space-x-2">
            {principal && (
              <span className="crm-principal">
                {principal.name} · {principal.roles.join(", ")}
              </span>
            )}
            <button onClick={leave} disabled={hasDrawing} aria-label="Close Address CRM" className="p-1.5 rounded-lg hover:bg-slate-800">
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>
        {question("close")}
        {!hasDrawing && addressUuid && <div className="crm-fieldwork">
          <div><strong>Property data</strong><p>Compare mapped values, add dated observations and review changes.</p></div>
          <a href={FIELDWORK_URL+recordQuery(addressUuid)}>Fieldwork <ExternalLink size={14}/></a>
        </div>}
        {hasDrawing && (drawingError ? <div role="alert" className="crm-drawing-error">
          <p>Save unconfirmed. Your drawing is still here. {drawingError}</p>
          <button onClick={() => { setDrawingError(""); setDrawingAttempt(n => n + 1); }}>Retry drawing</button>
          <button onClick={() => { setDrawingError(""); onGeometryConsumed(); }}>Discard draft</button>
        </div> : <p role="status">Saving the boundary…</p>)}
        {!hasDrawing && principal && addressId && state && <div className="crm-shortcuts" role="group" aria-label="Go to CRM section">
          <button onClick={() => jump("crm-meta")}>Details</button>
          <button onClick={() => jump("crm-boundaries")}>Boundaries <span>{state.features.length}</span></button>
          <button onClick={() => jump("crm-places")}>Places <span>{state.pois.length}</span></button>
        </div>}
        </header>

        <div className="crm-body space-y-4">
          {/* Auth */}
          <details open={!principal} className="crm-access space-y-2">
            <summary className="cursor-pointer">
            <span className="inline-flex items-center gap-2">
              <KeyRound className="w-3.5 h-3.5" />
              <span>CRM access</span>
              {principal?.keyLabel === "local-noauth" && (
                <span className="normal-case font-medium text-emerald-300">
                  Local dev · no key needed
                </span>
              )}
            </span>
            </summary>
            {principal?.keyLabel === "local-noauth" ? (
              <div className="text-[11px] text-slate-400">
                Signed in as <span className="font-semibold text-slate-200">local admin</span>{" "}
                (server runs with CRM auth disabled for loopback development).
              </div>
            ) : (
            <div className="crm-credentials">
              <input
                type="password"
                aria-label="CRM API key"
                value={token}
                onChange={(event) => setToken(event.target.value)}
                placeholder="Paste API key (task crm:key -- --user ...)"
                className={inputClass}
              />
              <button
                onClick={signIn}
                disabled={busy || !token}
                className="px-3 py-1.5 rounded-lg bg-blue-600 hover:bg-blue-500 disabled:opacity-40 text-xs font-semibold whitespace-nowrap"
              >
                {busy ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : "Connect"}
              </button>
              {principal && (
                <button
                  onClick={() => {
                    setToken("");
                    setCrmToken("");
                    setPrincipal(null);
                    setState(null);
                  }}
                  className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs"
                >
                  Sign out
                </button>
              )}
            </div>
            )}
            {principal && (
              <div className="flex flex-wrap gap-1.5">
                {principal.scopes.map((scope) => (
                  <span
                    key={scope}
                    className="text-[10px] px-1.5 py-0.5 rounded bg-blue-500/15 text-blue-300 border border-blue-500/25"
                  >
                    {CRM_SCOPE_LABELS[scope] ?? scope}
                  </span>
                ))}
              </div>
            )}
          </details>
            {error && (
              <div role="alert" className="text-xs text-red-300 bg-red-500/10 border border-red-500/30 rounded-lg px-2.5 py-1.5">
                {error}
              </div>
            )}

          {principal && !addressId && (
            <div className="text-xs text-slate-400">
              Select an address on the map (or search) to edit its CRM record.
            </div>
          )}

          {!hasDrawing && principal && addressId && state && (
            <>
              {/* Metadata */}
              <section id="crm-meta" tabIndex={-1} className="crm-section space-y-3">
                <h3>Address metadata</h3>
                <div className="grid grid-cols-2 gap-2.5">
                  <label className="space-y-1">
                    <span className="text-[11px] text-slate-400">Status</span>
                    <select
                      value={metaForm.status}
                      onChange={(event) =>
                        setMetaForm({ ...metaForm, status: event.target.value })
                      }
                      className={inputClass}
                    >
                      {/* A stage set elsewhere, like "suppressed" by the roof tools, still has to show. */}
                      {[...new Set([...STATUS_OPTIONS, metaForm.status])].map((option) => (
                        <option key={option} value={option}>
                          {option || "—"}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className="space-y-1">
                    <span className="text-[11px] text-slate-400">Tags (comma separated)</span>
                    <input
                      value={metaForm.tags}
                      onChange={(event) => setMetaForm({ ...metaForm, tags: event.target.value })}
                      className={inputClass}
                    />
                  </label>
                  <label className="space-y-1">
                    <span className="text-[11px] text-slate-400">Owner name</span>
                    <input
                      value={metaForm.ownerName}
                      onChange={(event) =>
                        setMetaForm({ ...metaForm, ownerName: event.target.value })
                      }
                      className={inputClass}
                    />
                  </label>
                  <label className="space-y-1">
                    <span className="text-[11px] text-slate-400">Owner phone</span>
                    <input
                      value={metaForm.ownerPhone}
                      onChange={(event) =>
                        setMetaForm({ ...metaForm, ownerPhone: event.target.value })
                      }
                      className={inputClass}
                    />
                  </label>
                  <label className="col-span-2 space-y-1">
                    <span className="text-[11px] text-slate-400">Owner email</span>
                    <input
                      value={metaForm.ownerEmail}
                      onChange={(event) =>
                        setMetaForm({ ...metaForm, ownerEmail: event.target.value })
                      }
                      className={inputClass}
                    />
                  </label>
                  <label className="col-span-2 space-y-1">
                    <span className="text-[11px] text-slate-400">Notes</span>
                    <textarea
                      value={metaForm.notes}
                      onChange={(event) => setMetaForm({ ...metaForm, notes: event.target.value })}
                      rows={2}
                      className={`${inputClass} resize-none`}
                    />
                  </label>
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-[10px] text-slate-500">
                    {state.meta?.updatedAt
                      ? `last edit ${savedAt(state.meta.updatedAt)} by ${state.meta.updatedBy}`
                      : "no CRM edits yet"}
                  </span>
                  <button
                    onClick={saveMeta}
                    disabled={busy || !has("crm.address.write")}
                    className="flex items-center space-x-1.5 px-3 py-1.5 rounded-lg bg-blue-600 hover:bg-blue-500 disabled:opacity-40 text-xs font-semibold"
                    title={has("crm.address.write") ? "" : "Requires crm.address.write"}
                  >
                    <Save className="w-3.5 h-3.5" />
                    <span>Save metadata</span>
                  </button>
                </div>
              </section>

              <div className="flex flex-wrap items-center justify-between gap-3 py-1">
                <div className="max-w-sm"><h3 className="text-sm font-semibold">Boundary training data</h3><p className="mt-1 text-xs leading-relaxed text-slate-400">Draw or edit the actual roof edge, then review it against imagery. Corrections require review before entering the training export.</p></div>
                <Link href={`/reviews?cohort=all_roofs&id=${addressId}`} className="rounded-md border border-cyan-700 px-3 py-2 text-xs font-medium text-cyan-200 hover:bg-cyan-950">Review roof boundary</Link>
              </div>
              {/* Boundaries */}
              <section id="crm-boundaries" tabIndex={-1} className="crm-section space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <h3>Boundaries</h3>
                  <div className="crm-draw-actions">
                    <button
                      onClick={() => onRequestDraw("roof")}
                      disabled={!has("crm.roof.write")}
                      className="flex items-center space-x-1 px-2.5 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 disabled:opacity-40 text-xs"
                    >
                      <Home className="w-3.5 h-3.5 text-orange-400" />
                      <span>Draw roof</span>
                    </button>
                    <button
                      onClick={() => onRequestDraw("tree")}
                      disabled={!has("crm.tree.write")}
                      className="flex items-center space-x-1 px-2.5 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 disabled:opacity-40 text-xs"
                    >
                      <Trees className="w-3.5 h-3.5 text-emerald-400" />
                      <span>Draw tree</span>
                    </button>
                    <button
                      onClick={() => onRequestDraw("object")}
                      disabled={!has("crm.object.write")}
                      className="flex items-center space-x-1 px-2.5 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 disabled:opacity-40 text-xs"
                    >
                      <Box className="w-3.5 h-3.5 text-sky-400" />
                      <span>Draw object</span>
                    </button>
                    <button
                      onClick={() => onRequestDraw("box")}
                      disabled={!has("crm.object.write")}
                      title="Drag a rectangle proposing the roof extent (saved as a labelled object for review feedback, not a roof override)"
                      className="flex items-center space-x-1 px-2.5 py-1.5 rounded-lg bg-fuchsia-950 hover:bg-fuchsia-900 disabled:opacity-40 text-xs border border-fuchsia-800"
                    >
                      <Box className="w-3.5 h-3.5 text-fuchsia-400" />
                      <span>Propose box</span>
                    </button>
                  </div>
                </div>
                {state.features.length === 0 ? (
                  <div className="text-[11px] text-slate-500">
                    No overrides. Drawing replaces the extracted boundary in the CRM; the tile
                    archive stays untouched.
                  </div>
                ) : (
                  <div className="space-y-1.5">
                    {state.features.map((feature) => (
                      <div
                        key={feature.id.toString()}
                        className="px-2.5 py-1.5 rounded-lg bg-slate-900/70 border border-slate-800 text-xs"
                      >
                      <div className="crm-feature">
                        <div className="flex flex-wrap items-center gap-2">
                          {feature.kind === FeatureKind.ROOF && (
                            <Home className="w-3.5 h-3.5 text-orange-400" />
                          )}
                          {feature.kind === FeatureKind.TREE && (
                            <Trees className="w-3.5 h-3.5 text-emerald-400" />
                          )}
                          {feature.kind === FeatureKind.OBJECT && (
                            <Box className="w-3.5 h-3.5 text-sky-400" />
                          )}
                          <span className="font-semibold">
                            {FeatureKind[feature.kind].replace("FEATURE_KIND_", "").toLowerCase()}
                          </span>
                          {feature.label && (
                            <span className="text-slate-400">({feature.label})</span>
                          )}
                          <span className="text-[10px] text-slate-500">
                            {savedAt(feature.updatedAt)} · {feature.updatedBy}
                          </span>
                        </div>
                        <div className="flex items-center space-x-1">
                          <button
                            onClick={() =>
                              onEditFeature({
                                id: feature.id,
                                kind: feature.kind,
                                geometryJson: feature.geometryJson,
                                label: feature.label ?? null,
                              })
                            }
                            disabled={
                              busy ||
                              editingFeatureId === feature.id.toString() ||
                              !has(
                                feature.kind === FeatureKind.ROOF
                                  ? "crm.roof.write"
                                  : feature.kind === FeatureKind.TREE
                                  ? "crm.tree.write"
                                  : "crm.object.write"
                              )
                            }
                            className="p-1 rounded hover:bg-sky-500/20 text-sky-300 disabled:opacity-40"
                            title="Edit boundary vertices"
                            aria-label={`Edit boundary ${feature.label || feature.id}`}
                          >
                            <Pencil className="w-3.5 h-3.5" />
                          </button>
                          <button
                            onClick={() => ask("feature-" + feature.id, `Delete the ${FeatureKind[feature.kind].replace("FEATURE_KIND_", "").toLowerCase()} boundary${feature.label ? ` “${feature.label}”` : ""}? It can’t be brought back.`, "Delete boundary", () => void deleteFeature(feature.id))}
                            aria-label={`Delete boundary ${feature.label || feature.id}`}
                            disabled={busy}
                            className="p-1 rounded hover:bg-red-500/20 text-red-300"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </button>
                          <button
                            type="button"
                            onClick={() => toggleProperties(feature.id.toString())}
                            aria-expanded={shownProperties.has(feature.id.toString())}
                            aria-controls={shownProperties.has(feature.id.toString()) ? `crm-feature-properties-${feature.id.toString()}` : undefined}
                            className="p-1 rounded hover:bg-slate-700 text-slate-300"
                            title={shownProperties.has(feature.id.toString()) ? "Hide properties" : "Show properties (read-only)"}
                          >
                            <ListTree className="w-3.5 h-3.5" />
                            <span className="sr-only">
                              {shownProperties.has(feature.id.toString()) ? "Hide properties" : "Show properties"}
                            </span>
                          </button>
                        </div>
                      </div>
                      {question("feature-" + feature.id)}
                      {shownProperties.has(feature.id.toString()) && (
                        <dl
                          id={`crm-feature-properties-${feature.id.toString()}`}
                          className="mt-1.5 grid grid-cols-[minmax(0,40%)_minmax(0,1fr)] gap-x-2 gap-y-0.5 text-[10px] border-t border-slate-800 pt-1.5"
                          aria-label="Feature properties (read-only)"
                        >
                          {Object.keys(feature.properties).length === 0 ? (
                            <>
                              <dt className="sr-only">Properties</dt>
                              <dd className="col-span-2 text-slate-400">No properties recorded.</dd>
                            </>
                          ) : (
                            Object.entries(feature.properties)
                              .toSorted(([a], [b]) => a.localeCompare(b))
                              .map(([key, value]) => (
                                <React.Fragment key={key}>
                                  <dt className="truncate text-slate-500 font-mono" title={key}>{key}</dt>
                                  <dd className="break-all text-slate-300 font-mono">{value}</dd>
                                </React.Fragment>
                              ))
                          )}
                        </dl>
                      )}
                      </div>
                    ))}
                  </div>
                )}
              </section>

              {/* POIs */}
              <section id="crm-places" tabIndex={-1} className="crm-section space-y-3">
                <h3>POIs at this address</h3>
                {state.pois.length > 0 && (
                  <div className="space-y-1.5">
                    {state.pois.map((poi) => (
                      <React.Fragment key={poi.id.toString()}><div
                        className={
                          poi.category === PIPELINE_CHECKPOINT_CATEGORY
                            ? "flex items-start justify-between px-2.5 py-2 rounded-lg bg-cyan-950/40 border border-cyan-900 text-xs"
                            : "flex items-center justify-between px-2.5 py-1.5 rounded-lg bg-slate-900/70 border border-slate-800 text-xs"
                        }
                        data-poi-category={poi.category || undefined}
                      >
                        {poi.category === PIPELINE_CHECKPOINT_CATEGORY ? (
                          <div className="min-w-0 flex-1 space-y-1">
                            <div className="flex items-center gap-2 min-w-0">
                              <span className="shrink-0 rounded-full border border-cyan-700 bg-cyan-900/60 px-1.5 py-0.5 text-[9px] uppercase tracking-wider text-cyan-200">
                                {poi.category}
                              </span>
                              <span className="font-semibold truncate">{poi.name}</span>
                            </div>
                            {poi.notes && (
                              <p className="text-slate-300 whitespace-pre-wrap break-words leading-snug">{poi.notes}</p>
                            )}
                            {poi.website && (
                              isHttpUrl(poi.website) ? (
                                <a
                                  href={poi.website.trim()}
                                  target="_blank"
                                  rel="noreferrer noopener"
                                  className="inline-flex items-center gap-1 text-cyan-300 underline underline-offset-2 break-all"
                                >
                                  <ExternalLink className="w-3 h-3 shrink-0" />
                                  {poi.website.trim()}
                                </a>
                              ) : (
                                <CopyableCode value={poi.website} />
                              )
                            )}
                            <p className="text-[10px] text-slate-500">
                              Pipeline observation for review. Not a label or an accuracy claim.
                            </p>
                          </div>
                        ) : (
                        <div className="flex items-center space-x-2 min-w-0">
                          <MapPin className="w-3.5 h-3.5 text-amber-400 shrink-0" />
                          <span className="font-semibold truncate">{poi.name}</span>
                          {poi.category && (
                            <span className="text-slate-400 truncate">{poi.category}</span>
                          )}
                          {poi.notes && (
                            <span className="text-slate-500 truncate">{poi.notes}</span>
                          )}
                        </div>
                        )}
                        <div className="flex items-center space-x-1">
                          <button
                            aria-label={`Edit place ${poi.name}`}
                            onClick={() => {
                              setEditingPoi(poi);
                              setPoiForm(poiFields(poi));
                            }}
                            className="p-1 rounded hover:bg-slate-700"
                          >
                            <Pencil className="w-3.5 h-3.5" />
                          </button>
                          <button
                            onClick={() => ask("poi-" + poi.id, `Delete “${poi.name}”? It can’t be brought back.`, "Delete place", () => void deletePoi(poi.id))}
                            aria-label={`Delete place ${poi.name}`}
                            disabled={busy}
                            className="p-1 rounded hover:bg-red-500/20 text-red-300"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </button>
                        </div>
                      </div>{question("poi-" + poi.id)}</React.Fragment>
                    ))}
                  </div>
                )}
                <div className="grid grid-cols-2 gap-2.5">
                  <input
                    value={poiForm.name}
                    onChange={(event) => setPoiForm({ ...poiForm, name: event.target.value })}
                    placeholder="POI name"
                    aria-label="POI name"
                    className={inputClass}
                  />
                  <input
                    value={poiForm.category}
                    onChange={(event) => setPoiForm({ ...poiForm, category: event.target.value })}
                    placeholder="Category"
                    aria-label="POI category"
                    className={inputClass}
                  />
                  <input
                    value={poiForm.phone}
                    onChange={(event) => setPoiForm({ ...poiForm, phone: event.target.value })}
                    placeholder="Phone"
                    aria-label="POI phone"
                    className={inputClass}
                  />
                  <input
                    value={poiForm.website}
                    onChange={(event) => setPoiForm({ ...poiForm, website: event.target.value })}
                    placeholder="Website"
                    aria-label="POI website"
                    className={inputClass}
                  />
                  <input
                    value={poiForm.notes}
                    onChange={(event) => setPoiForm({ ...poiForm, notes: event.target.value })}
                    placeholder="Notes"
                    aria-label="POI notes"
                    className={`${inputClass} col-span-2`}
                  />
                </div>
                <div className="flex items-center justify-end space-x-2">
                  {editingPoi && (
                    <button
                      onClick={() => {
                        setEditingPoi(null);
                        setPoiForm(emptyPoi);
                      }}
                      className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs"
                    >
                      Cancel edit
                    </button>
                  )}
                  <button
                    onClick={savePoi}
                    disabled={busy || !has("crm.poi.write") || !poiForm.name.trim()}
                    className="flex items-center space-x-1.5 px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 disabled:opacity-40 text-xs font-semibold"
                    title={has("crm.poi.write") ? "" : "Requires crm.poi.write"}
                  >
                    <Plus className="w-3.5 h-3.5" />
                    <span>{editingPoi ? "Save POI" : "Add POI at pin"}</span>
                  </button>
                </div>
              </section>
            </>
          )}
        </div>
      </div>
    </dialog>
  );
}
