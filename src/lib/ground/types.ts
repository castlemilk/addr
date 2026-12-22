import type { PlainMessage } from "@bufbuild/protobuf";
import type { LineString, MultiPolygon, Polygon } from "geojson";
import type { GetGroundSectionRequest, GetGroundSectionResponse, RunoffEntry, RunoffGrid,
  SectionFeature, StreetSection, SurroundingRunoff } from "../../gen/property/v1/ground_section_pb";
import type { Centre } from "../elevation";

export type GroundQuery = PlainMessage<GetGroundSectionRequest>;
export type Profile = PlainMessage<StreetSection>;
export type GroundFeature = Omit<PlainMessage<SectionFeature>, "geometry"> & {geometry: Polygon | MultiPolygon | LineString};
export type DrainGrid = PlainMessage<RunoffGrid> & {origin: Centre};
export type Entry = Omit<PlainMessage<RunoffEntry>, "entry" | "end" | "trace"> & {
  entry: Centre; end: Centre; trace?: LineString;
};
export type Incoming = Omit<PlainMessage<SurroundingRunoff>, "entries" | "grid"> & {
  entries: Entry[]; grid?: DrainGrid;
};
export type SectionReport = Omit<PlainMessage<GetGroundSectionResponse>, "features" | "runoff"> & {
  features: GroundFeature[]; runoff?: Incoming;
};
