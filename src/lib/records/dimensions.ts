import type { Metric } from "../explorer/types";

export const dimensions = {
  land: "Land & boundaries", buildings: "Buildings", roofs: "Roofs", objects: "Objects & solar",
  trees: "Trees & canopy", ground: "Landscaping", street: "Street & verge", elevation: "Elevation",
  survey: "Survey control", planning: "Planning", flood: "Flood", runoff: "Runoff & drainage",
  utilities: "Utilities", heat: "Heat & shade", wind: "Wind", rain: "Rainfall", imagery: "Imagery & history",
};
export type Dimension = keyof typeof dimensions;
export const metricDimension: Record<Metric,Dimension> = {
  lot:"land", buildings:"buildings", built:"buildings", aerialRoof:"roofs", savedRoof:"roofs",
  solar:"objects", pool:"objects", crowns:"trees", survey:"trees", canopy:"trees",
  strip:"street", frontage:"street", width:"street", remaining:"street", green:"street", dark:"street",
  streetTrees:"street", paths:"street", crossings:"street", planningOverlap:"flood",
  grade:"elevation", relief:"elevation", elevation:"elevation",
};
