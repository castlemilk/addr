# Moving the app over

The app had about ten small palettes that grew up side by side. These tables say what each one became. They were
written before the move, so [DESIGN.md](../../../DESIGN.md) is the record of what each page does now. Fieldwork
still has its own look, and homes for sale have no source yet.

## Colours

| In the code before | Becomes |
| --- | --- |
| `--map-paper`, `--review-surface`, `--gs-bg`, `--p-surface`, `--studio-panel` | `card` |
| `--map-ground`, `--review-bg`, `--p-bg`, `.su --paper` | `page` |
| `--map-tint`, `--area-tint`, `--gs-wash`, `--fw-soft`, `--fw-selected`, `--review-raised`, `.su --mint` | `tint` |
| `--map-ink`, `--review-text`, `--fw-ink`, `--gs-ink`, `--area-ink`, `.su --ink` | `ink` |
| `--map-secondary`, `--review-muted`, `--fw-muted`, `--gs-muted`, `--area-muted`, `--studio-muted`, `.su --muted` | `soft` |
| `--map-line`, `--review-line`, `--fw-line`, `--gs-line`, `--area-line`, `--studio-rule`, `.su --edge` | `line` between rows, `edge` around controls |
| `--map-button`, `--map-button-ink` | `action`, `on-action` |
| `--map-accent`, `--review-accent`, `--area-accent`, `--fw-blue`, `--gs-green`, `--studio-accent`, `.su --accent` on a link or button | `ink` with an underline, or `action` |
| The same accents on something selected | `action` for tabs, `sun` for choices, `roof` on a map |
| The same accents on something reviewed | `leaf` |
| `--gs-blue` | `water` |
| `--gs-orange` | `roof-text` for words, `roof` for shapes |
| `--gs-building`, `--gs-strip` | `data-building`, `data-tree` |
| `--review-warning` | `sun` with `on-sun`, or `roof-tint` for a failure |
| `--addr-photo-earlier`, `--addr-photo-later` | `photo-earlier`, `photo-later` |
| `--map-shadow` | Remove it. Use `edge` on floating panels |
| `--fw-radius` | `radius-md` |

## Type

Geist becomes Funnel Sans, with Funnel Display for names and titles. Geist Mono stays for coordinates and file names in the workbench. Sizes below 13px go up to `tick`.

## Parts

| In the code before | Becomes |
| --- | --- |
| Landing nav, suburb and community headers | `SiteHeader` |
| Map, scene, queue, studio and Fieldwork headers | `WorkbenchBar` |
| `AddressSearch` and the suburb search | `PlaceSearch` |
| Community place path, suburb and report breadcrumbs | `PlaceTrail` |
| Report desk section links | `SectionNav` |
| Season and time controls in the light, roof and sunlight study panels | `SunDial` |
| Storm hours, photo years and months | `Track` |
| Rows of suburbs and homes | `Reel`, or `PictureTrack` for ten or fewer |
| Hourly weather and roof light charts | `HourBars` |
| Report and suburb measures | `FactList`, `Figure`, `Reading`, `Source` |
| Suburb homes and travel charts | `ShareBar`, `Bars` |
| Photo history slider | `PhotoCompare` |
| Landscape headers | `PlacePrint`, with `whole` for the full-picture button |
| Place thumbnails | `PlaceThumb` |
| Suburb and property comparison tables | `CompareTable` |
| Roof light, roof rain and roof preview | `RoofPlan`, with `tone="water"` for rain |
| Roof line editor, processing preview and roof comparisons | `RoofLines` |
| Coverage map, confidence map and suburb squares | `SquareMap`, linked to `Scatter` and `Spread` |
| Footer links | `SceneFooter`, drawn on one canvas with no extra packages |
| Coverage and evidence counts | `Flow` |
| Wind rose and wind direction chart | `WindRose` |
| Ground profile and street section | `GroundSection` |
| Recorded rain charts | `RainDay`, or `HourBars` for all 24 hours |
| Map settings, model, water and service layers | `LayerList` |
| Site search totals | `MatchCount` |
| Explorer and report side menus | `ChapterLink`, `SectionNav`, `QuestionList` |
| Community posts and replies | `PostCard`, `Person` (the animals and personas stay as they are) |
| Replies, reports and copied links | `ReplyTree` |
| Sign-up avatars | `AvatarPicker` |
| Rain, river and price history charts | `Series`, with a bar you can pick |
| Feature, address, site and storm tables | `DataTable` |
| Processing map and evidence map | `TileGrid` |
| Outline drawing, scene review, proposals and photo dates | `OutlinePhoto` |
| Queue rows, review states and unsaved changes | `QueueItem`, `Status`, `SaveBar` |

## New parts

`BlockModel` as a page header, `HourNote`, `HomeCard` and `ClaimCheck` have nothing behind them yet. Hour notes can start as community posts with an hour. Homes for sale and claim checks wait for listings addr is allowed to show.
