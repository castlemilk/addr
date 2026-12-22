import catalog from "../../gen/property/v1/catalog.json";
import { defaults, type Scenario, type Settings } from "./types";
import { parsePlanting } from "./planting";

export const controls = ["rise", "hour", "season", "trees", "bearing", "planting", "historicalHeights"] as const;

// A shared link may contain other Explorer parameters. Check only scenario
// controls, using the generated operation's defaults and ranges.
export function readInput(params: Pick<URLSearchParams, "getAll">, mode: Scenario): { input: Settings; invalid?: boolean } {
  const fallback = { input: defaults[mode], invalid: true };
  const operation = catalog.operations.find(op => op.operationId === mode);
  const input = { ...defaults[mode] };
  for (const key of controls) {
    const values = params.getAll(key);
    if (!values.length) continue;
    const rule = operation?.parameters.find(param => param.name === key)?.schema;
    if (!rule || values.length !== 1) return fallback;
    const raw = values[0].trim();
    if (key==="planting") {
      if (!("maxLength" in rule) || raw.length>Number(rule.maxLength)) return fallback;
      try { Object.assign(input,{planting:JSON.stringify(parsePlanting(raw))}); }
      catch { return fallback; }
    } else if (rule.type === "boolean") {
      if (raw !== "true" && raw !== "false") return fallback;
      Object.assign(input, { [key]: raw === "true" });
    } else if ("enum" in rule) {
      if (!rule.enum?.some(value=>value===raw)) return fallback;
      Object.assign(input, { [key]: raw });
    } else if ("minimum" in rule && "maximum" in rule) {
      const number = Number(raw);
      if (!/^-?(?:\d+(?:\.\d+)?|\.\d+)$/.test(raw) || !Number.isFinite(number) ||
          number < (rule.minimum ?? -Infinity) || number > (rule.maximum ?? Infinity)) return fallback;
      Object.assign(input, { [key]: number });
    } else return fallback;
  }
  return { input };
}
