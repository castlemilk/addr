import { VICMAP_TREES } from "@/lib/map-estimates/types";

export function TreeHeights({ matched, checked, onChange, markers }: {
  matched: number; markers: boolean; checked: boolean; onChange: (value: boolean) => void;
}) {
  if (!matched && !markers) return null;
  return <>
    {!!matched && <label className="model-option"><input type="checkbox" checked={checked}
      onChange={e => onChange(e.target.checked)}/>Use 2017–18 LiDAR tree heights</label>}
    <p className="model-summary">
      {markers && <>Amber markers show 2017–18 LiDAR heights at 2019 tree positions. Trees may have changed. Markers cast no shadows.{" "}</>}
      {!!matched && <>{matched} {matched === 1 ? "crown matches" : "crowns match"} historical points. Other heights stay unchanged.{" "}</>}
      <a className="underline" href={VICMAP_TREES} target="_blank" rel="noreferrer">Vicmap Tree Urban</a>
      {" "}© State of Victoria · <a className="underline" href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noreferrer">CC BY 4.0</a>
    </p>
  </>;
}
