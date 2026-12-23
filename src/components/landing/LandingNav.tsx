import Image from "next/image";
import Link from "next/link";
import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import { ArrowRight, ArrowUpRight, ChevronDown, Map, MapPinned, Newspaper } from "lucide-react";
import { FIELDWORK_URL } from "@/lib/fieldwork-url";
import { useHomeCount } from "@/lib/homes/client";
import type { NearbyExample } from "@/lib/nearby-examples";
import { FieldworkPreview } from "./FieldworkShowcase";
import { PlanLayers } from "./NearbyShowcase";
import { SurveyDrawing } from "./PropertyScan";
import styles from "./LandingNav.module.css";

type Item = {
  title: string; detail: string; href: string; caption: string; image?: string; preview?: string;
};

const products: Item[] = [
  { title: "Property explorer", detail: "Inspect an address and its land", href: "/explore",
    image: "aerial.webp", caption: "Explore a property" },
  { title: "Property reports", detail: "Check land, buildings and sales evidence", href: "/?open=report#search",
    image: "property.webp", caption: "Find a report" },
  { title: "Homes for sale", detail: "See the sun at the hour you’d be home", href: "/homes",
    image: "property.webp", caption: "Browse the homes" },
  { title: "Photo history", detail: "Compare two dates at the same address", href: "/?open=history#search",
    image: "aerial.webp", caption: "Find dated photos" },
  { title: "3D Studio", detail: "Rotate a building and trace shadows", href: "#studio",
    image: "property.webp", caption: "Try the 3D model" },
  { title: "Fieldwork", detail: "Review and correct site outlines", href: FIELDWORK_URL,
    image: "aerial.webp", caption: "Try editing an outline", preview: "#fieldwork" },
];
const features: Item[] = [
  { title: "Data layers", detail: "Compare roofs, trees and land", href: "#layers",
    caption: "See the layers" },
  { title: "Neighbourhood", detail: "Compare sites along a street", href: "#neighbourhood",
    image: "community/neighbourhood.webp", caption: "Explore the street" },
  { title: "Scenarios", detail: "Model heat, wind and flooding", href: "#scenarios",
    image: "scenarios/flood.svg", caption: "Try a scenario" },
  { title: "Examples", detail: "See real property records", href: "#nearby",
    caption: "Browse example sites" },
];

const groups = [
  { name: "Products", id: "products", items: products, more: "Find a community", href: "#community" },
  { name: "Features", id: "features", items: features, more: "Explore workflows", href: "#workflows" },
];

function Artwork({ item, example, large = false }: { item: Item; example?: NearbyExample; large?: boolean }) {
  return <span className={styles.art} aria-hidden data-scene={item.preview ?? item.href}>
    {item.image && <Image alt="" src={"/addr/" + item.image} fill sizes={large ? "460px" : "130px"} />}
    {item.preview === "#fieldwork" && <FieldworkPreview />}
    {item.href === "#layers" && <SurveyDrawing />}
    {item.href === "#nearby" && example &&
      <svg viewBox={[-example.width/2, -example.height/2, example.width, example.height].join(" ")} preserveAspectRatio="xMidYMid slice">
        <PlanLayers example={example} />
        <circle cx={example.pin[0]} cy={example.pin[1]} r="10" fill="#ef5946" stroke="white" strokeWidth="3" />
      </svg>}
  </span>;
}

export default function LandingNav({ children, example }: { children: ReactNode; example?: NearbyExample }) {
  const header = useRef<HTMLElement>(null);
  const menu = useRef<HTMLButtonElement>(null);
  const hoverOpened = useRef(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [open, setOpen] = useState("");
  const [preview, setPreview] = useState(0);
  const homes = useHomeCount();

  function show(id: string, hover = false) {
    hoverOpened.current = hover;
    setOpen(id);
    setPreview(0);
  }
  const close = useCallback(() => {
    setMobileOpen(false);
    setOpen("");
  }, []);

  useEffect(() => {
    if (!mobileOpen && !open) return;
    function outside(event: PointerEvent) {
      if (event.target instanceof Node && !header.current?.contains(event.target)) close();
    }
    function escape(event: KeyboardEvent) {
      if (event.key !== "Escape") return;
      const trigger = mobileOpen ? menu.current : header.current?.querySelector<HTMLButtonElement>('[aria-expanded="true"]');
      close();
      trigger?.focus({ preventScroll: true });
    }
    document.addEventListener("pointerdown", outside);
    document.addEventListener("keydown", escape);
    const mobile = window.matchMedia("(max-width: 860px)");
    mobile.addEventListener("change", close);
    return () => {
      mobile.removeEventListener("change", close);
      document.removeEventListener("pointerdown", outside);
      document.removeEventListener("keydown", escape);
    };
  }, [mobileOpen, open, close]);

  return <header ref={header} className={styles.header}
    onBlur={event => { if (!event.currentTarget.contains(event.relatedTarget)) close(); }}
    onPointerLeave={event => { if (event.pointerType === "mouse" && !mobileOpen) close(); }}
    onClick={event => { if (event.target instanceof Element && event.target.closest("a")) close(); }}>
    <nav aria-label="Platform" className={styles.bar}>
      {children}
      <button type="button" ref={menu} aria-controls="platform-links" aria-expanded={mobileOpen}
        className={styles.menu} aria-label="Navigation menu" onClick={() => { show(""); setMobileOpen(!mobileOpen); }}>
        Menu <ChevronDown size={15} aria-hidden />
      </button>
      <div id="platform-links" className={styles.links} data-open={mobileOpen}>
        {groups.map(group => {
          const expanded = open === group.id;
          const items = group.items.filter(item => item.href === "#nearby" ? example : item.href !== "/homes" || homes > 0);
          const selected = items[preview] ?? items[0];
          return <div key={group.id}
            onBlur={event => { if (!mobileOpen && expanded && !event.currentTarget.contains(event.relatedTarget)) show(""); }}>
            <button type="button" className={styles.trigger} aria-expanded={expanded} aria-controls={group.id}
              onPointerEnter={event => {
                if (event.pointerType === "mouse" && !mobileOpen && !expanded) show(group.id, true);
              }}
              onClick={event => {
                // The pointer enters the button just before the first click.
                if (expanded && hoverOpened.current && event.detail) hoverOpened.current = false;
                else show(expanded ? "" : group.id);
              }}>
              {group.name}<ChevronDown size={15} aria-hidden />
            </button>
            <div id={group.id} className={styles.dropdown} hidden={!expanded}>
              {expanded && <div className={styles.panel}>
                <div>
                  {items.map((item, index) =>
                    <a key={item.href} href={item.href} className={styles.choice} data-active={item === selected}
                      onPointerEnter={() => setPreview(index)} onFocus={() => setPreview(index)}>
                      <Artwork item={item} example={example} />
                      <span><strong>{item.title}{item.href === FIELDWORK_URL && <ArrowUpRight size={14} aria-hidden />}</strong>
                        <small>{item.detail}</small></span>
                    </a>)}
                  <a className={styles.more} href={group.href}>{group.more} <ArrowRight size={15} aria-hidden /></a>
                </div>
                <a className={styles.preview} href={selected.preview ?? selected.href}>
                  <Artwork item={selected} example={example} large />
                  <span>{selected.caption} <ArrowUpRight size={19} aria-hidden /></span>
                </a>
              </div>}
            </div>
          </div>;
        })}
        <Link href="/suburbs" className={styles.direct} onPointerEnter={() => show("")}>
          <MapPinned size={18} aria-hidden />Suburbs
        </Link>
        <Link href="/brief" prefetch={false} className={styles.direct} onPointerEnter={() => show("")}>
          <Newspaper size={18} aria-hidden />Local brief
        </Link>
      </div>
      <Link href="/community" prefetch={false} className={styles.community} onPointerEnter={() => show("")}>
        <span aria-hidden className={styles.faces}><span /><span /><span /></span>Community
      </Link>
      <Link href="/map" className={styles.map} aria-label="Open map" title="Open map" onPointerEnter={() => show("")}>
        <Map size={19} aria-hidden /><span>Open map</span><ArrowUpRight size={18} aria-hidden />
      </Link>
    </nav>
  </header>;
}
