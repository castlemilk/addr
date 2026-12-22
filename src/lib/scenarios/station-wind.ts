import type { PlainMessage } from "@bufbuild/protobuf";
import type { GetStationWindRequest, GetStationWindResponse } from "../../gen/property/v1/station_wind_pb";
import type { Json } from "../sites/types";

export type WindQuery = PlainMessage<GetStationWindRequest>;
type Report = Json<PlainMessage<GetStationWindResponse>>;
type Reading = Report["stations"][number];
export type Station = Reading & {location:NonNullable<Reading["location"]>};
export type WindReport = Omit<Report,"stations"> & {stations:Station[]};
export type WindMoment = WindReport["timeline"][number];
export type WindReading = WindMoment["readings"][number];
export type Sector = Station["sectors"][number];

export const speedBands = ["under10","from10","from20","from30"] as const;
export const sectorIndex = (bearing:number) => Math.floor((bearing+22.5)/45)%8;
export const frequency = (count:number,total:number) => total ? count*100/total : null;
