import { useMemo, useRef, useState } from "react";
import { ChevronLeft, ChevronRight, Search } from "lucide-react";
import { isDistrictAddress } from "@/lib/explorer/street";
import { addressPartsForLookup } from "@/lib/address-matches";
import { addressLabel, type AddressDetails } from "@/lib/location-lookup";

type Pin = AddressDetails["pin"];
const PAGE_SIZE = 6;
const collator = new Intl.Collator("en-AU", { numeric: true, sensitivity: "base" });

export default function PinAddresses({ pin, onSelect }: {
  pin: Pin;
  onSelect: (option: Pin["options"][number]) => void;
}) {
  const [query, setQuery] = useState("");
  const [start, setStart] = useState(0);
  const list = useRef<HTMLUListElement>(null);
  const options = useMemo(() => pin.options.map(option => {
    const name = addressLabel(option.full_address);
    const district = isDistrictAddress(option.uuid);
    return { option, name, district, searchable: name.toLowerCase() + " " + option.id };
  }).sort((a, b) => collator.compare(a.name, b.name)), [pin.options]);
  const terms = query.toLowerCase().split(/[\s,/]+/).filter(Boolean);
  const matches = terms.length ? options.filter(row => terms.every(term => row.searchable.includes(term))) : options;
  const page = matches.slice(start, start + PAGE_SIZE);

  return <div className="pin-addresses">
    <h1>{pin.count} addresses share this point</h1>
    <p>Choose the address to inspect.{pin.count > options.length && " Use the main search for more results."}</p>
    {options.length > PAGE_SIZE && <>
      <label className="pin-filter">
        <Search size={16} aria-hidden />
        <input type="search" aria-label="Filter addresses at this point" placeholder="Filter by unit or street"
          autoComplete="off" value={query} onChange={event => { setQuery(event.target.value); setStart(0); }}
          onKeyDown={event => {
            if (event.nativeEvent.isComposing) return;
            if (event.key === "Enter" && matches.length === 1) onSelect(matches[0].option);
            if (event.key === "ArrowDown" && page.length) {
              event.preventDefault();
              list.current?.querySelector("button")?.focus();
            }
          }}/>
      </label>
      <div className="pin-pages">
        <span role="status">{matches.length ? `${start + 1}–${start + page.length} of ${matches.length}` : "No matches at this point"}</span>
        <button type="button" aria-label="Previous addresses" disabled={!start}
          onClick={() => setStart(start - PAGE_SIZE)}><ChevronLeft size={17} aria-hidden /></button>
        <button type="button" aria-label="Next addresses" disabled={start + PAGE_SIZE >= matches.length}
          onClick={() => setStart(start + PAGE_SIZE)}><ChevronRight size={17} aria-hidden /></button>
      </div>
    </>}
    <ul ref={list} aria-label="Addresses at this point">
      {page.map(({ option, name, district }) => {
        const { street, locality } = addressPartsForLookup(name);
        return <li key={option.uuid}>
          <button type="button" onClick={() => onSelect(option)}>
            <span>{street}{locality && <small>{locality}{district && `, Vicmap ${option.id}`}</small>}</span>
            <ChevronRight size={16} aria-hidden />
          </button>
        </li>;
      })}
    </ul>
  </div>;
}
