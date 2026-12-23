"use client";

import { useEffect, useState, type MouseEvent, type ReactNode } from "react";
import { Map as MapIcon, Menu, Moon, Sun, WifiOff, X } from "lucide-react";
import { AddrMark } from "../../shell/AddrMark";
import { adminHref, type AdminView } from "../../../lib/annotations/admin";
import { useNight } from "../../../lib/annotations/night";
import { reportsOn } from "../../../lib/annotations/reports";
import type { Account } from "../Teams";
import { adminMenu, type Entry } from "./menu";
import "./admin.css";

/** The four pages a thumb reaches first. Inside addr, how addr is running comes before who is in the team. */
const tabs = (inside: boolean): AdminView[] => ["today", "readings", "photos", inside ? "addr" : "people"];

export type AdminNav = {
  view: AdminView; account?: Account; mapHref?: string; counts?: Partial<Record<AdminView, number>>;
  /** Opens a page of the menu. The page being left keeps its own guard for unsaved work. */
  go: (view: AdminView) => void;
};
type Props = AdminNav & {
  /** Asks the current page before leaving it. `label` finishes "before you …". */
  leave?: (run: () => void, label: string) => void;
  /** Icons only on a middling screen, for pages that need the width. */
  tight?: boolean; children: ReactNode;
};
const plain = (event: MouseEvent) => !(event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || event.button);

export default function AdminFrame({ view, account, mapHref, counts, go, leave = run => run(), tight, children }: Props) {
  const [menu, setMenu] = useState(false);
  const [night, setNight] = useNight();
  const { workspace } = account ?? {};
  const name = workspace?.role ? workspace.name : "My own space";
  const member = workspace?.role && account?.data.teams.find(team => team.id === workspace.id)?.memberName;
  const standing = workspace?.role ? [member, workspace.role].filter(Boolean).join(", ") : "Only you";
  const [online, setOnline] = useState(true);
  useEffect(() => {
    const update = () => setOnline(navigator.onLine);
    update(); window.addEventListener("online", update); window.addEventListener("offline", update);
    return () => { window.removeEventListener("online", update); window.removeEventListener("offline", update); };
  }, []);
  useEffect(() => {
    if (!menu) return;
    const close = (event: KeyboardEvent) => { if (event.key === "Escape") setMenu(false); };
    window.addEventListener("keydown", close);
    return () => window.removeEventListener("keydown", close);
  }, [menu]);
  const open = (target: AdminView, label: string) => (event: MouseEvent) => {
    if (!plain(event)) return;
    event.preventDefault();
    leave(() => { setMenu(false); go(target); }, "open " + label);
  };
  const groups = adminMenu(!!mapHref, reportsOn());
  const away = (href: string, label: string) => (event: MouseEvent) => {
    if (!plain(event)) return;
    event.preventDefault();
    leave(() => window.location.assign(href), label);
  };
  const link = (entry: Entry, short = false) => {
    const { label, Icon } = entry;
    if (!("view" in entry)) return <a key={entry.space} href={entry.href} title={label} onClick={away(entry.href, "open " + label)}>
      <Icon size={18} aria-hidden="true" /><span>{label}</span></a>;
    const target = entry.view;
    const count = counts?.[target] ?? 0;
    return <a key={target} href={adminHref(target)} title={label} aria-current={view === target && !(short && menu) ? "page" : undefined} onClick={open(target, label)}>
      <Icon size={short ? 21 : 18} aria-hidden="true" /><span>{short && target === "addr" ? "addr" : label}</span>
      {count > 0 && !short && <b aria-label={`${count} to decide`}>{count > 99 ? "99+" : count}</b>}</a>;
  };
  const map = mapHref && <a className="fa-map" href={mapHref} title="Open the map" onClick={away(mapHref, "return to the map")}>
    <MapIcon size={18} aria-hidden="true" /><span>Open the map</span></a>;
  const light = <button type="button" className="fa-light" title={night ? "Day colours" : "Night colours"} onClick={() => setNight(!night)}>
    {night ? <Sun size={18} aria-hidden="true" /> : <Moon size={18} aria-hidden="true" />}<span>{night ? "Day colours" : "Night colours"}</span></button>;
  const list = <>{groups.map((group, index) => <div key={index}>{group.title && <h2>{group.title}</h2>}{group.entries.map(entry => link(entry))}</div>)}{map}{light}</>;
  const card = <button type="button" className="fa-card" aria-label={`${name}, ${standing}. Open people and spaces`} title={`${name}. ${standing}`}
    onClick={() => leave(() => { setMenu(false); go("people"); }, "open People")}><small>Fieldwork</small><strong>{name}</strong><span>{standing}</span></button>;
  const offline = !online && <p className="fa-offline" role="status"><WifiOff size={15} aria-hidden="true" /><span>Offline</span></p>;

  return <div className="fa" data-view={view} data-tight={tight || undefined}>
    <aside className="fa-rail"><span className="fa-brand"><AddrMark size={28} /><span>addr</span></span>{card}{offline}
      <nav aria-label="Fieldwork pages">{list}</nav></aside>
    <header className="fa-top"><AddrMark size={26} />{card}{offline}</header>
    <div className="fa-main" hidden={menu}>{children}</div>
    {menu && <nav className="fa-menu" id="fa-menu" aria-label="All Fieldwork pages">{list}</nav>}
    <nav className="fa-tabs" aria-label="Fieldwork pages, short">
      {tabs(!!mapHref).map(target => link(groups.flatMap(group => group.entries).find(entry => "view" in entry && entry.view === target)!, true))}
      <button type="button" aria-expanded={menu} aria-controls="fa-menu" onClick={() => setMenu(!menu)}>
        {menu ? <X size={21} aria-hidden="true" /> : <Menu size={21} aria-hidden="true" />}<span>More</span></button>
    </nav>
  </div>;
}
