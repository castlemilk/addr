"use client";

import { useId, useState } from "react";
import type { DistrictDrawing, Outline } from "@/lib/mooroolbark";

const layers = {
  property: { name: "Registered land parcel", color: "#62ddff" },
  mapped: { name: "Mapped building", color: "#ffd270" },
  aerial: { name: "Aerial roof", color: "#ff8bdb" },
  sharedAerial: { name: "Whole shared roof detection", color: "#45e6bb" },
  propertyAerial: { name: "Aerial roof over this property", color: "#64d8ff" },
  tree: { name: "Tree crowns", color: "#99ec94" },
  cover: { name: "Roof-covered land", color: "#ffe8a4" },
  proposal: { name: "Review proposal", color: "#ffd399" },
  priorPortion: { name: "Earlier matched portion", color: "#ffae59" },
  neighbours: { name: "Other premises under this roof", color: "#b9a2ff" },
  earlierReview: { name: "Earlier Fieldwork outline", color: "#20c3ff" },
  corrected: { name: "Revised shop roof", color: "#36f5b2" },
};

export function PropertyPhoto({ drawing }: { drawing: DistrictDrawing }) {
  const hasCorrection = drawing.outlines.some((o) => o.kind === "corrected");
  const [on, setOn] = useState({
    property: !hasCorrection,
    mapped: !hasCorrection,
    aerial: !hasCorrection,
    sharedAerial: !hasCorrection,
    propertyAerial: drawing.outlines.some((o) => o.kind === "priorPortion"),
    tree: false,
    cover: true,
    proposal: false,
    priorPortion: drawing.outlines.some((o) => o.kind === "priorPortion"),
    neighbours: false,
    earlierReview: false,
    corrected: hasCorrection,
  });
  const [photo, setPhoto] = useState(true);
  const [fine, setFine] = useState(Boolean(drawing.detailPhoto));
  const [structure, setStructure] = useState(false);
  const propertyClip = useId();
  const { pin, image, outlines, graph } = drawing;
  const hasShared = outlines.some((o) => o.kind === "sharedAerial");
  const lineColor = { ridge: "#fafeff", hip: "#ffc57d", valley: "#80f0e7" };
  const y = (lat: number) =>
    (-Math.log(Math.tan(Math.PI / 4 + (lat * Math.PI) / 360)) * 180) / Math.PI;
  const factor = 111320 * Math.cos((pin[1] * Math.PI) / 180);
  // Sub-millimetre precision keeps SVG attributes identical across JS math runtimes.
  const metres = (n: number) => Math.round(n * 10000) / 10000;
  const project = ([lon, lat]: number[]) => [
    metres((lon - pin[0]) * factor),
    metres((y(lat) - y(pin[1])) * factor),
  ];
  const polygons = (o: Outline) =>
    o.geometry.type === "Polygon"
      ? [o.geometry.coordinates]
      : o.geometry.coordinates;
  const pathOf = (o: Outline) => polygons(o).map((p) => p.map((ring) =>
    ring.map((xy, j) => (j ? "L" : "M") + project(xy).join(" ")).join(" ") + "Z"
  ).join(" ")).join(" ");
  const land = outlines
    .filter((o) => o.kind === "property" || (on.neighbours && o.kind === "neighbours") ||
      (on.sharedAerial && o.kind === "sharedAerial"))
    .flatMap((o) => polygons(o).flatMap((p) => p[0].map(project)));
  const points = [[0, 0], ...land];
  const xs = points.map((p) => p[0]),
    ys = points.map((p) => p[1]);
  const west = Math.min(...xs),
    east = Math.max(...xs),
    north = Math.min(...ys),
    south = Math.max(...ys);
  const height = Math.max(south - north, (east - west) / 1.65, hasCorrection ? 19 : 36) * 1.32,
    width = height * 1.65;
  const left = (west + east - width) / 2,
    top = (north + south - height) / 2;
  const corners = image?.corners.map(project);
  const matrix =
    image && corners
      ? [
          (corners[1][0] - corners[0][0]) / image.w,
          (corners[1][1] - corners[0][1]) / image.w,
          (corners[3][0] - corners[0][0]) / image.h,
          (corners[3][1] - corners[0][1]) / image.h,
          ...corners[0],
        ]
      : null;
  return (
    <figure className="mb-photo">
      <svg
        role="img"
        aria-label="Address pin, property boundary and source outlines"
        viewBox={[left, top, width, height].join(" ")}
      >
        {image && photo && matrix && (
          <image
            href={`/api/scenes/image?id=${encodeURIComponent(image.scene)}&version=${image.image_sha}`}
            transform={`matrix(${matrix.join(" ")})`}
            width={image.w}
            height={image.h}
            preserveAspectRatio="none"
          />
        )}
        {photo && fine && matrix && drawing.detailPhoto && (
          <image data-layer="detailPhoto" href={drawing.detailPhoto.data}
            transform={`matrix(${matrix.join(" ")})`} preserveAspectRatio="none"
            x={drawing.detailPhoto.x} y={drawing.detailPhoto.y}
            width={drawing.detailPhoto.w} height={drawing.detailPhoto.h} />
        )}
        {hasShared && on.propertyAerial && (
          <>
            <defs>
              <clipPath id={propertyClip}>
                {outlines.filter((o) => o.kind === "property").map((o, i) => (
                  <path key={i} d={pathOf(o)} clipRule="evenodd" />
                ))}
              </clipPath>
            </defs>
            <g clipPath={`url(#${propertyClip})`} data-layer="propertyAerial">
              {outlines.filter((o) => o.kind === "sharedAerial").map((o, i) => (
                <path key={i} d={pathOf(o)} fill={layers.propertyAerial.color}
                  fillOpacity={0.46} fillRule="evenodd" />
              ))}
            </g>
          </>
        )}
        {outlines.map(
          (o, i) =>
            on[o.kind] && (
              <path
                key={i}
                d={pathOf(o)}
                data-layer={o.kind}
                fill={layers[o.kind].color}
                fillOpacity={o.kind === "property" ? 0.055 : 0.08}
                fillRule="evenodd"
                stroke={layers[o.kind].color}
                strokeWidth={o.kind === "property" ? 2.5 : 1.8}
                strokeDasharray={o.kind === "mapped" ? "6 3" : undefined}
                vectorEffect="non-scaling-stroke"
                strokeLinejoin="round"
              >
                {o.title && <title>{o.title}</title>}
              </path>
            ),
        )}
        {structure && graph && (
          <g aria-label="Modelled roof faces and lines">
            {graph.faces.map((f, i) => (
              <polygon
                key={i}
                points={f
                  .map((v) => project(graph.vertices[v]).join(","))
                  .join(" ")}
                fill="#f6f4b6"
                fillOpacity={0.045 + 0.035 * (i % 3)}
              />
            ))}
            {graph.edges.map((e, i) => (
              <polyline
                key={i}
                points={[e.a, e.b]
                  .map((v) => project(graph.vertices[v]).join(","))
                  .join(" ")}
                fill="none"
                stroke={lineColor[e.kind]}
                strokeWidth={1.6}
                vectorEffect="non-scaling-stroke"
              >
                <title>{e.kind}</title>
              </polyline>
            ))}
          </g>
        )}
        <circle
          cx={0}
          cy={0}
          r={height * 0.009}
          fill="#fff"
          stroke="#172d3a"
          strokeWidth={1.5}
          vectorEffect="non-scaling-stroke"
        >
          <title>Official address point</title>
        </circle>
      </svg>
      <figcaption>
        <div aria-label="Visible layers" className="mb-layers">
          {Object.entries(layers).map(([key, v]) => {
            if ((key === "earlierReview" || key === "corrected") && !hasCorrection) return null;
            if (hasCorrection && key === "proposal") return null;
            if ((key === "sharedAerial" || key === "propertyAerial") && !hasShared)
              return null;
            if (key === "aerial" && hasShared && !outlines.some((o) => o.kind === key))
              return null;
            if (
              (key === "cover" || key === "proposal" || key === "priorPortion" || key === "neighbours") &&
              !outlines.some((o) => o.kind === key)
            )
              return null;
            const k = key as keyof typeof layers;
            return (
              <button
                type="button"
                key={k}
                aria-pressed={on[k]}
                onClick={() => setOn((s) => ({ ...s, [k]: !s[k] }))}
              >
                <i style={{ background: v.color }} />
                {v.name}
              </button>
            );
          })}
          {image && (
            <button
              type="button"
              aria-pressed={photo}
              onClick={() => setPhoto((v) => !v)}
            >
              Source image
            </button>
          )}
          {drawing.detailPhoto && (
            <button type="button" disabled={!photo} aria-pressed={fine}
              onClick={() => setFine((value) => !value)}>
              {drawing.detailPhoto.label}
            </button>
          )}
          {graph && (
            <button
              type="button"
              aria-pressed={structure}
              onClick={() => setStructure((v) => !v)}
            >
              Roof lines and faces
            </button>
          )}
        </div>
        {image ? (
          <a
            href={`/scenes?scene=${encodeURIComponent(image.scene)}&kind=building&layer=model&status=all`}
          >
            Inspect original scene
          </a>
        ) : (
          <span>Registered roof imagery is unavailable here.</span>
        )}
      </figcaption>
      {structure && graph && (
        <p className="mb-graph">
          {graph.faces.length} modelled faces
          {(["ridge", "hip", "valley"] as const).map((kind) => {
            const count = graph.edges.filter(
              (edge) => edge.kind === kind,
            ).length;
            return (
              count > 0 && (
                <span key={kind}>
                  {" "}
                  · <i style={{ background: lineColor[kind] }} />
                  {count} {kind}
                  {count === 1 ? "" : "s"}
                </span>
              )
            );
          })}
          .{" "}
          {graph.uncertain
            ? "The model marks this roof form as uncertain. "
            : "These lines still need image review. "}
          <a
            href={`/scenes?scene=${encodeURIComponent(graph.scene)}&object=${encodeURIComponent(graph.objectId)}&kind=building&status=all&layer=model`}
          >
            Inspect the roof model
          </a>
        </p>
      )}
    </figure>
  );
}
