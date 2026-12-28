"use client";
import Link from "next/link";
import { useEffect, useMemo, useRef, useState } from "react";
import type { CoveragePoint, SuburbMap } from "@/lib/mooroolbark";
import { districtIdentity, explorerLink } from "@/lib/explorer/street";

const grades = [
  "Roof evidence needed",
  "Other on-site roof evidence",
  "Two sources agree",
  "Outside dwelling roof review",
];
// Dots this small can't carry a shape, so each level has its own size and lightness as well as a colour.
const colors = ["#e2583a", "#d9a400", "#1c1a45", "#a19ecb"], sizes = [2.2, 1.7, 1.45, 1.1];
const fmt = (n: number) => n.toLocaleString("en-AU");
const width = 720,
  height = 570,
  pad = 20;

export function CoverageMap({ data, selected }: { data: SuburbMap; selected?:number }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [grade, setGrade] = useState("all"),
    [zone, setZone] = useState("all");
  const [picked, setPicked] = useState<CoveragePoint[] | null>(()=>selected ? data.points.filter(p=>p[0]===selected) : null);
  const display = useMemo(() => {
    const rings =
      data.boundary.type === "MultiPolygon"
        ? data.boundary.coordinates.flat()
        : data.boundary.coordinates;
    const all = rings.flat();
    const west = Math.min(...all.map((p) => p[0])),
      east = Math.max(...all.map((p) => p[0]));
    const south = Math.min(...all.map((p) => p[1])),
      north = Math.max(...all.map((p) => p[1]));
    const ratio = Math.cos(((north + south) * Math.PI) / 360);
    const scale = Math.min(
      (width - 2 * pad) / ((east - west) * ratio),
      (height - 2 * pad) / (north - south),
    );
    const xy = (x: number, y: number) => [
      (x - (west + east) / 2) * scale * ratio + width / 2,
      ((north + south) / 2 - y) * scale + height / 2,
    ];
    return {
      bounds: rings.map((r) => r.map(([x, y]) => xy(x, y))),
      points: data.points
        .filter(
          (p) =>
            (zone === "all" || zone === p[4]) &&
            (grade === "all" || +grade === p[5]),
        )
        .map((p) => ({ p, xy: xy(p[2], p[3]) })),
    };
  }, [data, grade, zone]);
  useEffect(() => {
    const el = canvas.current;
    if (!el) return;
    const scale = window.devicePixelRatio || 1;
    el.width = Math.round(width * scale);
    el.height = Math.round(height * scale);
    const ctx = el.getContext("2d");
    if (!ctx) return;
    ctx.scale(scale, scale);
    ctx.beginPath();
    for (const ring of display.bounds) {
      ring.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      ctx.closePath();
    }
    ctx.fillStyle = "#f2f1fb";
    ctx.fill("evenodd");
    ctx.strokeStyle = "#8f8bc9";
    ctx.stroke();
    for (const level of [2, 1, 0, 3]) {
      ctx.fillStyle = colors[level];
      ctx.beginPath();
      for (const {
        p,
        xy: [x, y],
      } of display.points)
        if (p[5] === level) {
          ctx.moveTo(x + sizes[level], y);
          ctx.arc(x, y, sizes[level], 0, 2 * Math.PI);
        }
      ctx.fill();
    }
    for (const {
      p,
      xy: [x, y],
    } of display.points)
      if (picked?.includes(p)) {
        ctx.fillStyle = "#ffd21f";
        ctx.strokeStyle = "#1c1a45";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(x, y, 5, 0, 2 * Math.PI);
        ctx.fill();
        ctx.stroke();
      }
  }, [display, picked]);
  const change = (setter: (v: string) => void, v: string) => {
    setter(v);
    setPicked(null);
  };
  return (
    <>
      <div className="mb-filters">
        <label>
          Roof evidence
          <select
            value={grade}
            onChange={(e) => change(setGrade, e.target.value)}
          >
            <option value="all">All evidence levels</option>
            {grades.map((name, i) => (
              <option value={i} key={name}>
                {name}
              </option>
            ))}
          </select>
        </label>
        <label>
          Planning zone
          <select
            value={zone}
            onChange={(e) => change(setZone, e.target.value)}
          >
            <option value="all">All zones</option>
            {[...new Set(data.points.map((p) => p[4]))].sort().map((z) => (
              <option key={z} value={z}>
                {z.replaceAll("_", " ")}
              </option>
            ))}
          </select>
        </label>
        <p aria-live="polite">{fmt(display.points.length)} {display.points.length === 1 ? "address" : "addresses"}</p>
      </div>
      <div className="mb-map-layout">
        <div>
          <canvas
            ref={canvas}
            aria-label="Coverage map of Mooroolbark address points"
            onClick={(e) => {
              const b = e.currentTarget.getBoundingClientRect(),
                x = ((e.clientX - b.left) * width) / b.width,
                y = ((e.clientY - b.top) * height) / b.height;
              const nearby = display.points
                .map((v) => ({
                  p: v.p,
                  d: Math.hypot(v.xy[0] - x, v.xy[1] - y),
                }))
                .filter((v) => v.d <= (10 * width) / b.width)
                .sort((a, b) => a.d - b.d || a.p[0] - b.p[0]);
              setPicked(nearby.map((v) => v.p));
            }}
          />
          <ul className="mb-map-key">
            {grades.map((g, i) => (
              <li key={g}>
                <i style={{ background: colors[i] }} />
                {g}
              </li>
            ))}
          </ul>
        </div>
        <aside>
          <h2>Inspect an address</h2>
          <p>
            Select a point on the map or{" "}
            <Link href="/mooroolbark">search by address</Link>.
          </p>
          {picked?.length === 0 && <p>No addresses at this point.</p>}
          <ul>
            {(picked ?? display.points.slice(0, 12).map((v) => v.p)).map(
              (p) => (
                <li key={p[0]}>
                  <Link href={`/mooroolbark?pfi=${p[0]}`}>
                    {p[1].replace(/ MOOROOLBARK 3138$/, "")}
                  </Link>
                  <small>{grades[p[5]]}</small>
                  {picked && <Link prefetch={false} href={explorerLink(districtIdentity(p[0]))}>Explore property data</Link>}
                </li>
              ),
            )}
          </ul>
        </aside>
      </div>
    </>
  );
}
