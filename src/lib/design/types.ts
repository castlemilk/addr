import type { Message, PlainMessage } from "@bufbuild/protobuf";
import type { LineString, Point } from "geojson";
import type {
  DesignBalance, DesignBoundary, DesignContact, DesignControl, DesignEnvelope, DesignParcel, DesignPlanning,
  DesignProposal, DesignRain, DesignShade, DesignStreetEdge, DesignSun, DesignSurface, GetSiteDesignRequest,
  GetSiteDesignResponse, UtilityEvidence, UtilityRecord, UtilitySource, DesignWater, WaterCatchment, WaterFeature,
} from "../../gen/property/v1/design_pb";
import type { Assessment, Json, SiteGeometry } from "../sites/types";
import type { ScenePoint } from "../scene-types";
import type { Grid } from "../scenarios/types";

type Wire<T extends Message<T>> = Json<PlainMessage<T>>;
export type DesignQuery = PlainMessage<GetSiteDesignRequest>;
export type Route = Point | LineString;
export type RecordLine = Omit<Wire<UtilityRecord>, "paths"> & { paths: Route[] };
export type ServiceSource = Wire<UtilitySource>;
export type Utilities = Omit<Wire<UtilityEvidence>, "records" | "observations"> & {
  records: RecordLine[];
  observations: RecordLine[];
};
export type Terrain = Grid & { unit: "m" };
export type Contact = Wire<DesignContact>;
export type Proposal = Wire<DesignProposal>;
export type GroundInput = { points:ScenePoint[]; type:"paving" | "garden"; retentionMm:number };
export type SurfaceResult = Omit<Wire<DesignSurface>, "applied"> & { applied?:SiteGeometry };
export type Rain = Omit<Wire<DesignRain>, "surface"> & { surface?:SurfaceResult };
export type Sun = Wire<DesignSun>;
export type Shade = Wire<DesignShade>;
export type SunInput = Pick<Sun, "heightM" | "season" | "hour">;
export type Balance = Wire<DesignBalance>;
export type EventInput = Pick<Rain, "rainMm" | "lossMm" | "storageL">;
export type Control = Omit<Wire<DesignControl>, "geometry"> & { geometry?: SiteGeometry };
export type Parcel = Omit<Wire<DesignParcel>, "geometry"> & { geometry?: SiteGeometry };
export type Boundary = Omit<Wire<DesignBoundary>, "geometry"> & { geometry: LineString };
export type StreetEdge = Omit<Wire<DesignStreetEdge>, "geometry"> & { geometry?: LineString };
export type Planning = Omit<Wire<DesignPlanning>, "controls" | "parcels" | "boundaries" | "streetEdges"> & {
  controls: Control[];
  parcels: Parcel[];
  boundaries: Boundary[];
  streetEdges: StreetEdge[];
};
export type Envelope = Omit<Wire<DesignEnvelope>, "remaining"> & { remaining?: SiteGeometry };
export type Setbacks = Pick<Envelope,"setbackM" | "streetSetbackM" | "avoidCodes">;
export type Catchment = Omit<Wire<WaterCatchment>,"geometry"> & { geometry?: SiteGeometry | null };
export type WaterAsset = Omit<Wire<WaterFeature>,"paths"|"distanceLine"> & {
  paths:(SiteGeometry|Route)[];
  distanceLine?:LineString;
};
export type WaterContext = Omit<Wire<DesignWater>,"catchments"|"nearby"|"hydroOutline"> & {
  hydroOutline?:SiteGeometry|null;
  catchments:Catchment[];
  nearby:WaterAsset[];
};
export type Design = Omit<Wire<GetSiteDesignResponse>,
    "assessment" | "terrain" | "utilities" | "rain" | "sun" | "planning" | "envelope" | "water"> & {
  water?:WaterContext|null;
  planning: Planning;
  envelope: Envelope;
  assessment?: Assessment;
  terrain?: Terrain;
  utilities: Utilities;
  rain: Rain;
  sun: Sun;
};
export type DesignDetail = Design & { assessment: Assessment };
