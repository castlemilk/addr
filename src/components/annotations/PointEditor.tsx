import { Check, ChevronLeft, ChevronRight, Trash2, X } from "lucide-react";
import { removeVertex, replaceVertex, vertices, type Geometry, type Position } from "../../lib/annotations/model";

type Props = {
  geometry: Geometry;
  index: number;
  imageSize?: { width: number; height: number };
  onSelect: (index: number | null) => void;
  onChange: (geometry: Geometry) => void;
};

/** Edit one point in the same units as the source. Typing stays local until Apply. */
export default function PointEditor({ geometry, index, imageSize, onSelect, onChange }: Props) {
  const points = vertices(geometry);
  const point = points[index];
  if (!point) return null;
  const scales = imageSize ? [imageSize.width, imageSize.height] : [1, 1];
  const units = imageSize ? ["X", "Y"] : ["Longitude", "Latitude"];
  const exact = point.map((value, axis) => value * scales[axis]);
  const display = exact.map(value => String(Number(value.toFixed(imageSize ? 2 : 7))));
  const removable = geometry.type === "LineString" ? points.length > 2 : geometry.type === "Polygon" && points.length > 3;

  return <div className="fw-point-editor" role="group" aria-label="Selected point">
    <div className="fw-point-step">
      <button className="fw-icon-button" aria-label="Previous point" disabled={points.length === 1}
        onClick={() => onSelect((index + points.length - 1) % points.length)}><ChevronLeft size={16} /></button>
      <span>{index + 1} / {points.length}</span>
      <button className="fw-icon-button" aria-label="Next point" disabled={points.length === 1}
        onClick={() => onSelect((index + 1) % points.length)}><ChevronRight size={16} /></button>
    </div>
    <form key={index + "-" + point.join(",")} onSubmit={event => {
      event.preventDefault();
      const form = new FormData(event.currentTarget);
      // An untouched axis retains its full precision.
      const position = display.map((value, axis) => {
        const entered = form.get(units[axis]);
        return entered === value ? point[axis] : Number(entered) / scales[axis];
      }) as Position;
      if (position.every(Number.isFinite) && position.some((value, axis) => value !== point[axis])) {
        onChange(replaceVertex(geometry, index, position));
      }
    }}>
      {units.map((axis, i) => <label key={axis}>
        <span>{imageSize ? axis : i ? "Lat" : "Lon"}</span>
        <input type="number" name={axis} aria-label={imageSize ? `Point ${axis} (pixels)` : `Point ${axis}`}
          min={imageSize ? 0 : i ? -85.0511 : -180} max={imageSize ? scales[i] : i ? 85.0511 : 180}
          required step="any" defaultValue={display[i]} />
      </label>)}
      <button type="submit" className="fw-icon-button" title="Apply coordinates" aria-label="Apply coordinates"><Check size={16} /></button>
    </form>
    {geometry.type !== "Point" && <button className="fw-icon-button fw-danger" disabled={!removable}
      title="Remove point" aria-label="Remove selected point" onClick={() => {
        onChange(removeVertex(geometry, index));
        onSelect(null);
      }}><Trash2 size={15} /></button>}
    <button className="fw-icon-button" aria-label="Close point editor" onClick={() => onSelect(null)}><X size={16} /></button>
  </div>;
}
