import { METRICS, type Metric } from "../explorer/types";
import { propertyOperation } from "../property-links";

// The supported site measurements come from the generated property contract.
export const samplingOperation=propertyOperation("measurementSites");
const metric=samplingOperation.parameters.find(p=>p.name==="metric")?.schema;
if (!metric || !("enum" in metric) || !metric.enum?.length || !metric.enum.every(m=>typeof m==="string" && Object.hasOwn(METRICS,m))) {
  throw new Error("Invalid measurement site catalogue.");
}
export const sampleFields:readonly Metric[]=metric.enum as Metric[];
export const strata=["shared","partial","flat","slope"] as const;
export type Stratum=typeof strata[number];
export type SampleField=typeof sampleFields[number];
