import { formatReading, type Reading } from "../../../lib/records/types";

const number=(value?:string)=>value!=null && value.trim()!=="" && Number.isFinite(Number(value)) ? Number(value) : undefined;
/** What the source says and what a person recorded, drawn from zero on one scale so the gap is its real size. */
export function comparison(field:Pick<Reading,"kind"|"original">,value?:string) {
  if (field.kind!=="number" && field.kind!=="integer") return;
  const source=number(field.original),seen=number(value);
  if (source==null || seen==null || source<0 || seen<0 || !Math.max(source,seen)) return;
  const top=Math.max(source,seen);
  return {source:source/top*100,seen:seen/top*100,gap:Number((seen-source).toPrecision(6))};
}

export default function Compare({field,value,draft}:{field:Reading;value:string;draft?:boolean}) {
  const bars=comparison(field,value);
  if (!bars) return null;
  const amount=formatReading(field,String(Math.abs(bars.gap)));
  return <div className="pr-compared">
    <p><strong>{bars.gap===0 ? "The same as addr’s reading." : `${amount} ${bars.gap<0 ? "lower" : "higher"} than addr’s reading.`}</strong></p>
    <dl>
      <div><dt>addr</dt><dd><i style={{width:bars.source+"%"}} aria-hidden="true"/><b title={field.original}>{formatReading(field)}</b></dd></div>
      <div data-seen><dt>{draft ? "Your draft" : "Recorded"}</dt><dd><i style={{width:bars.seen+"%"}} aria-hidden="true"/><b>{formatReading(field,value)}</b></dd></div>
    </dl>
  </div>;
}
