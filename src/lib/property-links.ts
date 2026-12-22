import catalog from "../gen/property/v1/catalog.json";

export const layers = catalog.layers;
export type ApiLayer = keyof typeof layers;
export type PropertyOperation = "comparables" | "valuation" | "property" | "propertyRecord" | "layer" | "model" | "terrain" | "groundSection" | "flood" | "heat" | "wind" | "assessment" | "design" | "rainfall" | "stationWind";

export function propertyOperation(id: PropertyOperation | "suburbs" | "suburbProfile" | "suburbBoundary" | "suburbProperties" | "compareSuburbs" | "catalog" | "sites" | "propertyQuality" | "measurementSites" | "measurementAreas") {
  const operation = catalog.operations.find(o => o.operationId === id);
  if (!operation) throw new Error(`Missing property operation ${id}`);
  return operation;
}

// Keep links relative to the current app. The Go handler and the browser use
// the same bindings, including the UUID and layer path parameters.
export function propertyPath(id: PropertyOperation, key: string, layer?: string) {
  return propertyOperation(id).path.replace("{key}", encodeURIComponent(key)).replace("{layer}", encodeURIComponent(layer ?? ""));
}
