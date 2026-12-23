import * as React from 'react';

export type Season = 'summer' | 'winter';
/** record: solid line. estimate: dashed. said: dotted. checked: solid with a tick. sample: a wave, for made-up readings in previews. */
export type SourceKind = 'record' | 'estimate' | 'said' | 'checked' | 'sample';
/** Why there is no value. */
export type Gap = 'missing' | 'unmapped' | 'hidden' | 'withheld';
export type IconName = 'search' | 'arrow' | 'out' | 'check' | 'plus' | 'right' | 'down' | 'pin' | 'map' | 'save' | 'bed' | 'bath' | 'car' | 'up' | 'dn' | 'chat' | 'clip' | 'cw' | 'ccw' | 'x' | 'sun' | 'trees' | 'house' | 'box' | 'images' | 'waves' | 'wind' | 'rain' | 'lot' | 'slope' | 'news' | 'community' | 'help' | 'warn' | 'info' | 'hidden' | 'minus' | 'edit' | 'download' | 'bell' | 'cross' | 'ruler' | 'date' | 'moon' | 'layers' | 'drop' | 'heat' | 'compass' | 'services' | 'compare' | 'data' | 'filter' | 'street' | 'rules' | 'money' | 'school' | 'shop' | 'book' | 'health' | 'train' | 'wifi' | 'places' | 'undo' | 'team' | 'camera' | 'tag' | 'link' | 'flag' | 'print' | 'copy' | 'play' | 'pause' | 'show' | 'lock' | 'phone' | 'note' | 'reply' | 'bin' | 'train2' | 'shape' | 'area' | 'pick' | 'food' | 'group' | 'clock' | 'mail' | 'tiles';
export interface Member { name: string; avatar: { animal: number; sky: number; accessory: number }; persona?: 'maya' | 'theo' | 'nia' | 'gus' | 'tess' | 'leon' }
/** Mapped shapes in metres around the home. */
export interface BlockShapes { [key: string]: unknown }
/** Corners in metres with their height, and the corners of each roof face. */
export interface RoofShape { points: Array<[number, number, number]>; faces: number[][] }

export interface LogoProps {
  hour?: number;
  season?: Season;
  size?: number;
  wordmark?: boolean;
}
export declare function Logo(props: LogoProps): React.JSX.Element;

export interface IconProps {
  name: IconName;
  size?: number;
  label?: string;
}
export declare function Icon(props: IconProps): React.JSX.Element;

export interface ButtonProps {
  tone?: 'primary' | 'sun' | 'line' | 'quiet';
  size?: 'md' | 'sm';
  icon?: IconName;
  iconAfter?: IconName;
  href?: string;
  disabled?: boolean;
  onClick?: () => void;
  children: React.ReactNode;
}
export declare function Button(props: ButtonProps): React.JSX.Element;

export interface IconButtonProps {
  icon: IconName;
  label: string;
  pressed?: boolean;
  onClick?: () => void;
}
export declare function IconButton(props: IconButtonProps): React.JSX.Element;

export interface SegmentedProps {
  label: string;
  options: Array<string | [value: string | number, text: string, icon?: IconName]>;
  value: string | number;
  onChange?: (value: any) => void;
}
export declare function Segmented(props: SegmentedProps): React.JSX.Element;

export interface TabsProps {
  label: string;
  tabs: Array<[value: string, text: string]>;
  value: string;
  onChange?: (value: string) => void;
}
export declare function Tabs(props: TabsProps): React.JSX.Element;

export interface SectionNavProps {
  label: string;
  links: Array<[href: string, text: string]>;
  current?: string;
}
export declare function SectionNav(props: SectionNavProps): React.JSX.Element;

export interface SiteHeaderProps {
  current?: 'map' | 'suburbs' | 'homes' | 'community' | 'brief';
  hour?: number;
  season?: Season;
  saved?: number;
  account?: Member;
  children?: React.ReactNode;
}
export declare function SiteHeader(props: SiteHeaderProps): React.JSX.Element;

export interface SceneFooterProps {
  hour?: number;
  season?: Season;
  onHour?: (hour: number) => void;
  logo?: string;
  tagline?: string;
  groups?: Array<[string, Array<[label: string, href: string]>]>;
  note?: React.ReactNode;
}
export declare function SceneFooter(props: SceneFooterProps): React.JSX.Element;

export interface WorkbenchBarProps {
  current: string;
  links?: string[];
  children?: React.ReactNode;
}
export declare function WorkbenchBar(props: WorkbenchBarProps): React.JSX.Element;

export interface PlaceTrailProps {
  items: string[];
}
export declare function PlaceTrail(props: PlaceTrailProps): React.JSX.Element;

export interface PlaceSearchProps {
  label?: string;
  modes?: Array<[value: string, text: string]>;
  mode?: string;
  onMode?: (mode: string) => void;
  value?: string;
  onChange?: (text: string) => void;
  results?: Array<{ title: string; sub: string; facts?: string; lot?: string; roof?: string; img?: string; icon?: IconName }>;
  active?: number;
  button?: string;
  note?: string;
}
export declare function PlaceSearch(props: PlaceSearchProps): React.JSX.Element;

export interface SunDialProps {
  hour?: number;
  season?: Season;
  onHour?: (hour: number) => void;
  onSeason?: (season: Season) => void;
  floating?: boolean;
  theme?: 'day' | 'night';
}
export declare function SunDial(props: SunDialProps): React.JSX.Element;

export interface HourBarsProps {
  label: string;
  values: Array<{ hour: number; value: number | null }>;
  at?: number;
  onHour?: (hour: number) => void;
  unit?: string;
  max?: number;
  height?: number;
  showValues?: boolean;
}
export declare function HourBars(props: HourBarsProps): React.JSX.Element;

export interface RoofLinesProps {
  faces?: Array<Array<[number, number] | [number, number, number]>>;
  lines?: Array<{ kind: "ridge" | "hip" | "valley" | "eave" | "edge"; a: [number, number]; b: [number, number]; length?: number; dim?: boolean }>;
  seen?: Array<[[number, number], [number, number], ...unknown[]]>;
  raw?: Array<Array<[number, number] | [number, number, number]>>;
  ring?: Array<Array<[number, number] | [number, number, number]>>;
  marks?: Array<{ kind: "before" | "after" | "person"; a: [number, number]; b: [number, number] }>;
  on?: number;
  line?: number;
  onFace?: (index: number) => void;
  onLine?: (index: number) => void;
  fill?: (index: number) => string;
  label?: string;
  compass?: boolean;
}
export declare function RoofLines(props: RoofLinesProps): React.JSX.Element;

export interface SquareMapProps {
  squares: Array<{ x: number; y: number; name: string; v?: number | null }>;
  on?: number;
  onPick?: (index: number) => void;
  pins?: Array<{ name: string; x: number; y: number }>;
  lit?: (square: object, index: number) => boolean;
  label?: string;
  size?: boolean;
}
export declare function SquareMap(props: SquareMapProps): React.JSX.Element;

export interface ScatterProps {
  points: Array<{ x: number; y: number; name: string; r?: number; tone?: "hi" | "lo" }>;
  x: { label: string; ticks?: number[]; max?: number; format?: (v: number) => string };
  y: { label: string; ticks?: number[]; max?: number; format?: (v: number) => string };
  on?: number;
  onPick?: (index: number) => void;
  guide?: Array<[number, number]>;
  label?: string;
  height?: number;
}
export declare function Scatter(props: ScatterProps): React.JSX.Element;

export interface SpreadProps {
  values: number[];
  value?: number;
  format?: (v: number) => string;
  label: string;
  unit?: string;
  bins?: number;
  max?: number;
  noun?: string;
  children?: React.ReactNode;
}
export declare function Spread(props: SpreadProps): React.JSX.Element;

export interface FlowProps {
  steps: Array<{ label: string; value: number; note?: string; tone?: string; parts?: Array<{ label?: string; value: number; tone?: "good" | "part" | "weak" | "none" }> }>;
  on?: number;
  onPick?: (index: number) => void;
  label?: string;
}
export declare function Flow(props: FlowProps): React.JSX.Element;

export interface FindingProps {
  title: string;
  children: React.ReactNode;
  basis?: string;
  caution?: string;
  href?: string;
  more?: string;
  chart?: React.ReactNode;
  flip?: boolean;
}
export declare function Finding(props: FindingProps): React.JSX.Element;

export interface TrackProps {
  label: string;
  stops: Array<{ label: string; name?: string; tag?: string; say?: React.ReactNode; fill?: number; from?: number; to?: number; alt?: number; sky?: string; img?: string; art?: React.ReactNode; off?: boolean; reason?: string; sample?: boolean }>;
  at?: number;
  onAt?: (index: number) => void;
  glyph?: 'day' | 'drop' | 'tube' | 'sky' | 'photo' | 'art';
  play?: boolean | number;
  ends?: [string, string];
  every?: number;
  hint?: React.ReactNode;
  children?: React.ReactNode;
}
export declare function Track(props: TrackProps): React.JSX.Element;

export interface PictureTrackProps {
  label: string;
  items: Array<{ src: string; name: string; sub?: string }>;
  at?: number;
  onAt?: (index: number) => void;
}
export declare function PictureTrack(props: PictureTrackProps): React.JSX.Element;

export interface ReelProps {
  label: string;
  children: React.ReactNode;
  minis?: string[];
  noun?: string;
  width?: number;
  gap?: number;
}
export declare function Reel(props: ReelProps): React.JSX.Element;

export interface SourceProps {
  kind?: SourceKind;
  children?: React.ReactNode;
  sample?: boolean;
}
export declare function Source(props: SourceProps): React.JSX.Element;

export interface ReadingProps {
  value?: string | number;
  unit?: string;
  state?: Gap;
  reason?: string;
}
export declare function Reading(props: ReadingProps): React.JSX.Element;

export interface FactListProps {
  rows: Array<{ label: string; value?: string | number; unit?: string; state?: Gap; reason?: string; source?: SourceKind; from?: string }>;
}
export declare function FactList(props: FactListProps): React.JSX.Element;

export interface FigureProps {
  value?: string | number;
  unit?: string;
  label: string;
  source?: SourceKind;
  from?: string;
  state?: Gap;
  reason?: string;
  change?: string;
  size?: 'lg' | 'md';
}
export declare function Figure(props: FigureProps): React.JSX.Element;

export interface ShareBarProps {
  rest?: string;
  label: string;
  parts: Array<{ label: string; value: number }>;
}
export declare function ShareBar(props: ShareBarProps): React.JSX.Element;

export interface BarsProps {
  rows: Array<{ label: string; value?: number; text?: string; state?: Gap; reason?: string }>;
  max?: number;
  unit?: string;
  highlight?: number;
}
export declare function Bars(props: BarsProps): React.JSX.Element;

export interface ClaimCheckProps {
  claim: string;
  finding: string;
  verdict?: 'agrees' | 'partly' | 'differs' | 'unknown';
  source?: SourceKind;
  from?: string;
}
export declare function ClaimCheck(props: ClaimCheckProps): React.JSX.Element;

export interface BlockModelProps {
  block?: 'heat' | 'wind' | 'flood' | BlockShapes;
  hour?: number;
  season?: Season;
  turn?: number;
  box?: [x: number, y: number, width: number, height: number];
  pins?: Array<{ at: [x: number, y: number]; z?: number; label: string; kind?: 'address' | 'sale' | 'note' | 'count' }>;
  title?: string;
}
export declare function BlockModel(props: BlockModelProps): React.JSX.Element;

export interface SkyProps {
  hour?: number;
  season?: Season;
  children?: React.ReactNode;
}
export declare function Sky(props: SkyProps): React.JSX.Element;

export interface PinProps {
  kind?: 'address' | 'sale' | 'note' | 'count';
  selected?: boolean;
  children: React.ReactNode;
}
export declare function Pin(props: PinProps): React.JSX.Element;

export interface PlacePrintProps {
  lead?: string;
  whole?: boolean;
  src: string | { dawn: string; day: string; golden: string; night: string };
  title: string;
  trail?: string[];
  hour?: number;
  season?: Season;
  position?: string;
  credit?: string;
  height?: string;
  children?: React.ReactNode;
}
export declare function PlacePrint(props: PlacePrintProps): React.JSX.Element;

export interface PlaceThumbProps {
  src?: string;
  name: string;
  sub?: string;
  href?: string;
  current?: boolean;
  hour?: number;
  season?: Season;
  position?: string;
  size?: 'md' | 'sm';
}
export declare function PlaceThumb(props: PlaceThumbProps): React.JSX.Element;

export interface ChapterLinkProps {
  icon: IconName;
  title: string;
  answer?: string;
  href: string;
  source?: SourceKind;
  from?: string;
  state?: Gap;
}
export declare function ChapterLink(props: ChapterLinkProps): React.JSX.Element;

export interface QuestionListProps {
  label?: string;
  items: Array<{ id: string; icon: IconName; q: string }>;
  value?: string;
  onChange?: (id: string) => void;
}
export declare function QuestionList(props: QuestionListProps): React.JSX.Element;

export interface RoofPlanProps {
  roof?: RoofShape;
  season?: Season;
  on?: number;
  onPick?: (face: number) => void;
  values?: number[];
  unit?: string;
  max?: number;
  tone?: 'sun' | 'water';
  label?: string;
}
export declare function RoofPlan(props: RoofPlanProps): React.JSX.Element;

export interface WindRoseProps {
  values: Array<{ value: number; without?: number; sample?: boolean } | null>;
  say?: (value: any, direction: number) => React.ReactNode;
  at?: number;
  onPick?: (direction: number) => void;
  label?: string;
}
export declare function WindRose(props: WindRoseProps): React.JSX.Element;

export interface GroundSectionProps {
  points: Array<[metres: number, height: number]>;
  marks?: Array<{ at: number; to?: number; label: string; kind?: 'building' | 'path' }>;
  at?: number;
  onAt?: (metres: number) => void;
  unit?: string;
  from?: string;
  to?: string;
  height?: number;
}
export declare function GroundSection(props: GroundSectionProps): React.JSX.Element;

export interface RainDayProps {
  parts: Array<{ label: string; value: number | null; span?: number }>;
  unit?: string;
  at?: number;
  onPick?: (part: number) => void;
  label?: string;
}
export declare function RainDay(props: RainDayProps): React.JSX.Element;

export interface LayerListProps {
  groups: Array<{ name: string; icon: IconName; layers: Array<{ id: string; name: string; hint?: string; state?: Gap; reason?: string }> }>;
  on?: Record<string, boolean>;
  onToggle?: (id: string) => void;
  open?: string;
  onOpen?: (name: string | null) => void;
}
export declare function LayerList(props: LayerListProps): React.JSX.Element;

export interface CompareTableProps {
  columns: Array<{ name: string; sub?: string; img?: string; href?: string }>;
  rows: Array<{ label: string; source?: string; bar?: boolean; format?: (value: any) => React.ReactNode; values: Array<string | number | { state: Gap; reason?: string } | { value: string | number; sample: true }> }>;
  label: string;
  onRemove?: (column: number) => void;
}
export declare function CompareTable(props: CompareTableProps): React.JSX.Element;

export interface SeriesProps {
  values: Array<{ label: string; name?: string; value: number | null; sample?: boolean; state?: Gap; reason?: string }>;
  at?: number;
  onPick?: (index: number) => void;
  unit?: string;
  format?: (value: number) => string;
  height?: number;
  max?: number;
  label?: string;
  every?: number;
}
export declare function Series(props: SeriesProps): React.JSX.Element;

export interface DataTableProps {
  columns: Array<{ key: string; label: string; num?: boolean; sort?: false; gap?: string; format?: (value: any, row: any) => React.ReactNode }>;
  rows: Array<Record<string, any>>;
  label: string;
  on?: string | number;
  onPick?: (id: any) => void;
  sort?: [key: string, direction: 1 | -1];
  empty?: string;
}
export declare function DataTable(props: DataTableProps): React.JSX.Element;

export interface TileGridProps {
  tiles: Array<{ x: number; y: number; state: 'done' | 'running' | 'queued' | 'failed' | 'stopped' | 'strong' | 'fair' | 'weak' }>;
  on?: number;
  onPick?: (index: number) => void;
  label?: string;
}
export declare function TileGrid(props: TileGridProps): React.JSX.Element;

export interface OutlinePhotoProps {
  src: string;
  alt: string;
  marks?: Array<{ id: string; label: string; name?: string; by?: 'model' | 'checked' | 'draft' | 'no'; p: Array<[number, number]> }>;
  on?: string;
  onPick?: (id: string) => void;
  edit?: boolean;
  onMove?: (id: string, corner: number, to: [number, number]) => void;
  onAdd?: (point: [number, number]) => void;
  draft?: Array<[number, number]>;
  box?: [x: number, y: number, width: number, height: number];
  hide?: boolean;
  names?: boolean;
  lines?: Array<{ kind: 'ridge' | 'hip' | 'valley'; p: Array<[number, number]> }>;
  credit?: string;
  style?: React.CSSProperties;
  children?: React.ReactNode;
}
export declare function OutlinePhoto(props: OutlinePhotoProps): React.JSX.Element;

export interface AvatarPickerProps {
  member: Member;
  onChange?: (avatar: Member['avatar']) => void;
}
export declare function AvatarPicker(props: AvatarPickerProps): React.JSX.Element;

export interface ReplyTreeProps {
  items: Array<{ id: number | string; parent?: number | string; member: Member; when?: string; body?: string; source?: string; deleted?: boolean }>;
  onReply?: (item: any) => void;
  onMore?: (item: any) => React.ReactNode;
}
export declare function ReplyTree(props: ReplyTreeProps): React.JSX.Element;

export interface MatchCountProps {
  value: number;
  total: number;
  noun?: string;
  children?: React.ReactNode;
}
export declare function MatchCount(props: MatchCountProps): React.JSX.Element;

export interface PhotoCompareProps {
  before: string | { src: string };
  after: string | { src: string };
  beforeDate: string;
  afterDate: string;
  alt?: string;
  start?: number;
  credit?: string;
}
export declare function PhotoCompare(props: PhotoCompareProps): React.JSX.Element;

export interface HomeCardProps {
  img: string;
  alt?: string;
  price: string;
  street: string;
  place?: string;
  beds?: number;
  baths?: number;
  cars?: number;
  light?: string;
  why?: string;
  open?: string;
  status?: string;
  href?: string;
  sample?: boolean;
}
export declare function HomeCard(props: HomeCardProps): React.JSX.Element;

export interface PersonProps {
  member: Member;
  size?: number;
  when?: string;
  level?: string;
}
export declare function Person(props: PersonProps): React.JSX.Element;

export interface PostCardProps {
  member: Member;
  when?: string;
  place?: string;
  topic: string;
  title: string;
  body?: string;
  score?: number;
  vote?: -1 | 0 | 1;
  replies?: number;
  sources?: string[];
  hour?: number;
  onVote?: (vote: -1 | 1) => void;
}
export declare function PostCard(props: PostCardProps): React.JSX.Element;

export interface HourNoteProps {
  hour: number;
  who: string;
  near?: boolean;
  children: React.ReactNode;
}
export declare function HourNote(props: HourNoteProps): React.JSX.Element;

export interface FieldProps {
  label: string;
  hint?: string;
  error?: string;
  area?: boolean;
  placeholder?: string;
  value?: string;
  defaultValue?: string;
}
export declare function Field(props: FieldProps): React.JSX.Element;

export interface SelectProps {
  label: string;
  options: string[];
  hint?: string;
}
export declare function Select(props: SelectProps): React.JSX.Element;

export interface CheckProps {
  label: string;
  hint?: string;
  kind?: 'checkbox' | 'radio' | 'switch';
  checked?: boolean;
  defaultChecked?: boolean;
  name?: string;
}
export declare function Check(props: CheckProps): React.JSX.Element;

export interface RangeProps {
  label: string;
  value: number;
  min?: number;
  max?: number;
  step?: number;
  unit?: string;
  onChange?: (value: number) => void;
}
export declare function Range(props: RangeProps): React.JSX.Element;

export interface NoticeProps {
  tone?: 'info' | 'caution' | 'problem' | 'checked';
  title?: string;
  action?: React.ReactNode;
  children: React.ReactNode;
}
export declare function Notice(props: NoticeProps): React.JSX.Element;

export interface StatusProps {
  kind?: 'yours' | 'approved' | 'edit' | 'model' | 'queued' | 'source';
  children?: React.ReactNode;
}
export declare function Status(props: StatusProps): React.JSX.Element;

export interface QueueItemProps {
  title: string;
  detail: string;
  status: 'yours' | 'approved' | 'edit' | 'model' | 'queued' | 'source';
  current?: boolean;
  thumb?: React.ReactNode;
}
export declare function QueueItem(props: QueueItemProps): React.JSX.Element;

export interface SaveBarProps {
  changes: string;
  children?: React.ReactNode;
}
export declare function SaveBar(props: SaveBarProps): React.JSX.Element;

export interface EmptyStateProps {
  art?: string;
  title: string;
  children: React.ReactNode;
  action?: React.ReactNode;
}
export declare function EmptyState(props: EmptyStateProps): React.JSX.Element;

export interface LoadingProps {
  children?: React.ReactNode;
}
export declare function Loading(props: LoadingProps): React.JSX.Element;

/** '7:15 am' from 7.25 */
export declare function clock(hour: number): string;
export declare function phase(hour: number, season?: Season): 'dawn' | 'day' | 'golden' | 'night';
export declare const skies: Record<'dawn' | 'day' | 'golden' | 'night', string>;
export declare function roofHours(roof?: RoofShape, season?: Season): number[];
export declare const iconNames: IconName[];
