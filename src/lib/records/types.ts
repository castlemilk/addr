import type { PlainMessage } from "@bufbuild/protobuf";
import type { Address, PropertyIdentity, AppliedValue } from "../../gen/property/v1/evidence_pb";
import type { GetPropertyRecordRequest, GetPropertyRecordResponse, PropertyReading,
  ReviewedReading, RecordDimension } from "../../gen/property/v1/record_pb";
import type { Geometry, Item } from "../annotations/model";

export type RecordQuery = PlainMessage<GetPropertyRecordRequest>;
export type RecordAddress = PlainMessage<Address>;
export type Identity = PlainMessage<PropertyIdentity>;
export type Applied = PlainMessage<AppliedValue>;
export type Dimension = PlainMessage<RecordDimension>;
export type Kind = "number" | "integer" | "boolean" | "text";
export type Review = Omit<PlainMessage<ReviewedReading>, "geometry"> & { geometry?: Geometry };
export type Reading = Omit<PlainMessage<PropertyReading>, "kind" | "geometry" | "reviewed"> &
  {kind: Kind; geometry?: Geometry; reviewed?: Review};
export type PropertyRecord = Omit<PlainMessage<GetPropertyRecordResponse>, "address" | "page" | "dimensions" | "readings"> & {
  address: RecordAddress; readings: Reading[]; dimensions: Dimension[];
  page: {limit: number; offset: number; total: number; nextOffset: number | null};
};

export const factProject = "property-data";
export const factAdapter = "addr-fact";
export const suburbAdapter = "addr-suburb";
export const suburbProject = "suburb-data";
export const methods = {
  site: "Site visit", survey: "Survey", photo: "Imagery", record: "Document", other: "Other",
};
export type Method = keyof typeof methods;
export type Application = {
  approvedRevision: number;
  peerUuid?: string; peerVersion?: string; groupId?: string;
};
export type Observation = {
  application?: Application;
  independent?: boolean;
  action: "correct" | "confirm" | "flag" | "plan"; value: string; method: Method | "";
  brief?: string; closed?: boolean;
  observedOn: string; evidence: string; share: boolean;
  reference?: Pick<Item, "id" | "projectId" | "revision" | "title">;
};
export type FieldCheck = Item & {
  source: Omit<Reading,"reviewed" | "applied"> & {uuid: string; address: string; center:[number,number]};
  metadata: Observation;
};
export const checkId = (reading: Pick<Reading, "version">) => "fact-" + reading.version;

// Both sides construct the same binding. Never make a previous review part of the source.
export function sourceFor(address: RecordAddress, reading: Reading): FieldCheck["source"] {
  const {key, dimension, subject, label, kind, unit, original, source, version, minimum, maximum, geometry} = reading;
  return {uuid: address.uuid, address: address.name, center: [address.lon,address.lat], key, dimension, subject,
    label, kind, unit, source, version, ...(original != null && {original}), ...(minimum != null && {minimum}),
    ...(maximum != null && {maximum}), ...(geometry && {geometry})};
}

export function valueError(reading: Pick<Reading, "kind" | "minimum" | "maximum">, value: string) {
  if (!value.trim()) return "Enter a reading.";
  if ([...value].length > 512) return "Keep the reading under 513 characters.";
  if (reading.kind === "text") return;
  if (reading.kind === "boolean") return ["true", "false"].includes(value) ? undefined : "Choose yes or no.";
  const n = Number(value);
  if (!/^-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?$/.test(value) || !Number.isFinite(n)) return "Enter a finite number.";
  if (reading.kind === "integer" && !Number.isSafeInteger(n)) return "Enter a whole number.";
  if (reading.minimum != null && n < reading.minimum) return `The minimum is ${reading.minimum}.`;
  if (reading.maximum != null && n > reading.maximum) return `The maximum is ${reading.maximum}.`;
}

export function formatReading(reading: Pick<Reading, "kind" | "unit" | "original">, value = reading.original) {
  if (value == null) return "No reading";
  if (reading.kind === "boolean") return value === "true" ? "Yes" : "No";
  if (reading.kind === "text") return value;
  return Number(value).toLocaleString("en-AU", {maximumFractionDigits: 3}) + (reading.unit ? " " + reading.unit : "");
}
