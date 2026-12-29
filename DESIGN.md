---
version: alpha
name: addr roof review
colors:
  background: "#090f1c"
  surface: "#111b2b"
  raised: "#1b293d"
  border: "#2a3b51"
  foreground: "#edf3f8"
  muted: "#a0b1c5"
  primary: "#67d7e7"
  daylight-page: "#ffffff"
  daylight-tint: "#f2f1fb"
  daylight-line: "#dcdcec"
  daylight-edge: "#7f7da8"
  daylight-ink: "#1c1a45"
  daylight-soft: "#5b5a82"
  daylight-sun: "#ffd21f"
  daylight-sky: "#bfe4ff"
  daylight-roof: "#e2583a"
  daylight-leaf: "#1d6b4b"
  daylight-water: "#1f6fb2"
  daylight-night: "#131130"
  report-paper: "#f7faf7"
  report-ink: "#102f33"
  report-body: "#4d6666"
  report-accent: "#00695b"
  report-edge: "#d2e1dc"
  report-mint: "#e1f2e9"
  photo-surface: "#10282d"
  photo-control: "#19373b"
  photo-earlier: "#ffcd7a"
  photo-later: "#a4f1d6"
typography:
  sans:
    fontFamily: "Geist, system-ui, sans-serif"
  mono:
    fontFamily: "Geist Mono, ui-monospace, monospace"
  daylight-display:
    fontFamily: "Funnel Display, system-ui, sans-serif"
  daylight-text:
    fontFamily: "Funnel Sans, system-ui, sans-serif"
rounded:
  DEFAULT: "6px"
  panel: "8px"
  property-control: "10px"
  property-panel: "16px"
  photo-example: "20px"
spacing:
  workspace: "28px"
  panel-gap: "14px"
components:
  review-button:
    height: "36px"
    backgroundColor: "{colors.surface}"
    textColor: "{colors.foreground}"
---

# addr design system

The processing workspace at `/scenes/processing` uses the workbench
palette below. A single progress strip leads into inventory, coverage map and
queue views. Roof imagery anchors the table; a right-hand inspector opens only
when a roof or tile is selected. Keep tile completion, discovered roof counts,
model evidence and human review status distinct. On narrow screens, the
inspector moves above the results and wide tables scroll within their panel.

## Overview

An inspection workbench for Australian address and roof data. The imagery and roof geometry carry the visual identity; surrounding controls stay quiet. The review queue, side-by-side aerial and 3D surfaces, and source labels organise an iterative correction workflow. Desktop is the primary inspection surface; smaller screens stack the same tools and retain all actions. English (Australia), metric measurements.

## Colors

Runtime ownership: `src/app/reviews/reviews.css`, `--review-*` variables, consumed by the review page. Global scrollbars and focus indicators live in `src/app/globals.css`. Every state pairs its colour with a mark and a text label. See Workbench below.

### Daylight, the public palette

`src/app/daylight.css` owns the public colours as `--addr-*` variables. The home
page, suburbs, briefs, community, saved places, property reports, every `/explore`
view, the property map, the Studio, the workbench and Fieldwork use the same palette.

The design behind it is in [docs/design/daylight](docs/design/daylight/README.md): a guide, every part with an
example, and the main screens. It reads the shared colours from `daylight.css`.

- Ink writes the text and fills the main button. Soft ink is for supporting text.
- Sun marks what is selected. Put ink on it, never white, and never write in it on a light page.
- Roof is for one large phrase, a mapped roof or a pin. Small red text uses `--addr-roof-text`.
- Leaf and water mean trees and water. They never decorate a control.
- Sky sits behind the suburb illustrations, and each picture fades into it.
- `/everything` lists what addr does from `src/lib/features.ts`. Add a line there with any new page.
- The suburb map runs from cream to indigo, always darker as the value rises. Grey means no data.
- Topic and update labels keep one colour each, so people can tell them apart.
- `data-daylight="night"` darkens one section. The same variables then hold the night values.

### Public header and footer

`src/components/shell/SiteHeader.tsx` tops the home page and every `Shell` page. It has one search, one menu,
and Saved. The menu is Map, Suburbs, Councils and Community, and Homes joins once there is one for sale.

- The search finds an address, suburb, street or council. An address opens its report. Pressed while empty, it lists the last places opened and what is saved. `src/lib/recent-places.ts` keeps that list in the browser and nowhere else, and Clear empties it.
- A page is never given two searches. One that is a search itself, like the map or the suburb list, passes `search={false}` and keeps its own.
- Pages that belong to an entry stand in a row under it: Find sites under Map, and the local brief and weekly digest under Community. The entry stays marked on each.
- On a phone the menu is a bar along the bottom with an icon over each name, so every entry is in sight. The current one stands on sun. On a wider screen it is a dark pill.
- Anything else that floats at the bottom of a phone adds `var(--addr-bar,0px)`, and so does a page that fills the screen. The footer's street ends above the bar.
- A page's own tools go under the header, as Community's do.

`AddrMark` is the logo on every public page and in the browser tab.

`PageNote` fills a page that has nothing to show: a wrong address, a fault, or a register this copy
doesn't have. It says what happened and gives somewhere to go. `Loading` is a sun coming up over a line,
and it keeps still with reduced motion.

`src/components/shell/SiteFooter.tsx` closes the home page and each `Shell` page.
A canvas under its links shows a Mooroolbark street that follows the sun of 15 January.

- A sideways drag moves the sun. Nothing on the picture says so, because people should find it.
- After sunset the footer turns to its night colours, and its text with it.
- Keyboard users get a pause button and an hour slider, which show once one has focus.
- With reduced motion the street stands still. It also stops while the footer is out of view.
- The drawing code and its outlines load when the footer is close, not with the page.

### Landing page

A place's print fills the first screen. The question and the search sit on sun
yellow over its corner, and a row of small prints underneath changes the place.
Then come questions about one address, the house you can see through, the layers,
the Studio, suburbs, community and the tools for closer work.

- `PlaceTrack` is a set of radio buttons. Press one, slide across them with a mouse, or use the arrow keys. Nothing on the page says it can be dragged.
- The places in `src/lib/landing-places.ts` all ship with their prints, so the page never waits on the image host. The print says it is an illustration.
- `Questions` links to the part of a real report that answers each one. It repeats no readings.
- Counts of suburbs and addresses come from the installed snapshot. Without it they are left out.

### Suburb page

The suburb's own print runs edge to edge, with its name and main actions on sun yellow over the top corner.
`Masthead` draws it, and Community, the local brief, the weekly digest and the suburb list share it. A pill on the
picture says it is an AI illustration and opens the whole of it, with its source. Links to each section stay at the
top of the window. People, homes and prices come before land, planning and addresses.

- The council's name under the title leads to its page, Compare opens the comparison ready for a second name, and the menu lists homes for sale once there are some. The menu follows the reader, so the current part is in sight on a phone.
- A suburb also opens by its ABS code, `/suburbs/vic/21755`, and moves to its own address. Saved places and the front page's prints use that.
- Give a `Section` a `tone` to colour the full width of the page behind it. Pale and white take turns, and sky is for the one that shows the scan.
- A heading says what the figures show, like "Most are separate houses". `portion` in `format.ts` picks the words, and gives the plain figure when no words are close enough.
- `Towers` stands a count on each square of the scan. It uses the light of half past three on 15 January, like the mark.
- House medians are bars from zero. A dashed line keeps the place of a missing period.
- One large figure per idea. Its label says what it means, and a small line says when.
- A missing reading says "Not available" in an outlined tile. It is never a zero or a sample.
- `Share` splits one bar between parts of a whole. What the source leaves out stays pale and is named in the key.
- `Reel` in `src/components/shell/Reel.tsx` holds a row of places. It moves by drag, swipe, wheel, buttons or arrow keys.

### The landing page's answers

"Ask one address anything" answers with a drawing where the repo records one for 27 Cambridge Road, and with plain
words where it doesn't. Every answer links to the part of the report that shows the working. "Move the sun" stands a real
block, 16 Cambridge Road, and the homes around it under the sun's real position (`src/lib/sun.ts`, `src/lib/landing-block.ts`).
Its background is the light of that hour, so its text sets its own colours. It says that heights are assumed. "Open ground"
leaves out every mapped roof on the lot.

"Read a suburb before you fall for a house" shows Mooroolbark's 257 scanned squares. The Census shares join it only when the
national snapshot is installed.

### Two flood maps

`FloodMaps` sits on a home's street page. It says what the planning map does and doesn't mean, and sets a private
water study beside it where one is [installed](docs/design/site-explorer.md#optional-local-study).

- The maps keep their own drawing, colour and pattern, and share one frame. They are never merged into one shape.
- "Not marked" always comes with a line that this isn't proof. The four-way count needs both maps to cover every block.
- No figure, shape or picture from the study belongs in this repo. The tests use invented blocks.

### Homes for sale

The list follows the sun. Its order, its bars and its words all use the hour at the top of the page. The
[format and the rules](docs/design/homes-for-sale.md) are in their own guide.

- On a phone the filters wait behind one button, so the first home isn’t two screens down. The order stays in sight.
- addr ships with no homes and never invents one. With none to show, `/homes` says so and every link to it stays hidden.
- "Sun" is the share of the block's open ground in direct sun, trees counted. It is addr's own model, not the seller's words.
- A home with no reading is never ranked or filtered as if it had one. The page counts those apart.
- "What the ad says, checked" only holds lines that addr can measure. No reading ever agrees that a home won't flood.

### Reading many places at once

`src/components/views` holds the shared views: `SquareMap`, `Scatter`, `Spread`, `Flow`, `Counts`, `Columns`,
`Finding` and `Rungs`. "Mooroolbark from above" uses them all.

- `Rungs` steps from the whole country to one home. Every step is a page.
- A `Finding` always says what it rests on and what to keep in mind.
- A rate needs 20 roofs in a square. Fewer than that is a small dot with no reading.
- Solar results are called marks. They are never added up as solar homes.
- `python3 scripts/scan_views.py` builds `src/lib/scan/*.json` from records already in the repo.
  `node scripts/test-above-page.mjs` checks the counts against them.

- "From photos to roofs" (`/suburbs/vic/mooroolbark/scan`) narrows every address down to a settled roof. Totals come
  from the installed register, or from the dated record in `src/lib/scan/record.ts`. The page says which.

### A home beside its street

`/reports/[uuid]/street` sets one home against every lot the address list has for its street. Units on a shared lot
count once. A street needs five measured lots before anything is called unusual, and a home near the middle says so.

### How a roof is measured

`/measured` walks one roof from the photo to the figures. `Track` is the shared sideways control: each stop has
a picture, and it moves by drag, flick, arrow keys or play. Leave out any "drag me" label.

- `RoofLines` draws faces, folds and outlines. A solid fold was seen in the photo. A dashed one is a guess.
- The property report draws the same lines from an address's own roof model (`meshFolds`), and only for a roof
  with a height estimate.
- Heights are always called estimates.

### A place through the day

A street or suburb's feed opens on a track of 24 hours. An hour with a note shows its author, and an empty one shows
its light. The writer picks the hour when they post. An address never takes an hour, because when a home is busy or
empty is its residents' business. Hours live in their own table, so an earlier copy of the app still opens the database.

### Suburbs map and list

Australia's print leads, or the chosen state's. A row of state prints follows, then
the list beside the map.

- `Masthead` holds a place's print, name and actions on every place page. `Print` is the small version for lists. A locality without its own print shows its first letter on sky blue.
- The first five answers to a search open under its box, with any council of that name. Enter opens the suburb once its name leaves no doubt. Two suburbs with one name stay a choice.
- A name nothing matches gets the suburbs spelt almost like it, always as a question. `src/lib/suburbs/near.ts` holds the rule, and every search that finds suburbs uses it.
- Bars in the list share one scale: the largest figure in view. A locality without a figure has no bar.
- The page says how many localities have a figure for the chosen measure.
- Suburbs picked to compare bring a bar with them, so the comparison is one press away from anywhere in the list.

### Council view

Two things to do, each with a tab of its own: Analyse my council, and Compare my council. The chosen council, lens and
filters carry across. `docs/design/council-view.md` holds the rules for the figures. The screens share a `Frame` with a
"business" label beside the mark and a way back to the public site, so the view reads as its own side of addr.

- Analysing takes two steps. The overview has the council's main figures, what stands out and all eight lenses. A lens is a page of its own, with the other seven in reach and a way back.
- Every lens is in sight at once, two rows of four. Each one says what it can answer about this council, from this council's figures, or that addr doesn't have the data yet. It never promises more than the lens can show.
- "Where two things overlap" starts from a ready question, then lets someone pick both sides. One sentence gives the answer, above the squares. It counts everyone in the suburbs, so the words are always about suburbs and never about people who are two things at once.
- Each part credits its own publishers underneath, in the words their licence asks for. How far a source reaches stays in the docs.
- A lens asks a question, the groups answer it and the map shows where. Press a group to keep only those suburbs, then add a filter from any other lens.
- The address holds every choice. A link opens the same map, filters and suburb.
- Zone colours name a kind of land. Every other lens uses one ramp from pale yellow to deep violet, because more isn't better or worse. Nothing is red or green for a result.
- A suburb with no reading is grey, has its own group and never passes a range filter. It is never drawn as zero.
- Lists start in name order. Sorting is the reader's choice, and no heading says best, worst, good or bad.
- On a phone the lenses are icons in two rows of four, and the big map comes before the groups and filters.

### Community

Every place opens on the same masthead as its suburb page. A row of nearby
communities follows, then the feed beside a ladder from Australia down to where
you are, with sun on the current step.

- A post is a speech bubble. Its square corner points at whoever wrote it.
- States and suburbs have prints, so they sit in a `Reel`. Streets and homes have none, and stay in a list.
- "Your places", "My threads" and "Replies" are three tabs on one personal page.
- In updates, sun marks a consultation, because the reader can still answer it. Everything else sits on sky.
- Personas keep their label. The member who posts is always named.

### Local brief and weekly digest

Both open on the place's masthead. Every story then leads with the one date it
turns on: when it closes, or when it was published, updated or first seen.

- `When` draws that date. Sun means the reader can still act before it. A closed or past date sits on tint.
- "New" and "Updated" labels compare against the last review saved in this browser. Nothing is sent.
- Housing figures sit beside the stories. Each pair of bars shares one scale, and a missing series says so.

### Saved

One page holds saved homes, places and searches. Everything on it stays in this
browser, and the page says so first. Three tabs hold the lists, and the address keeps the open one.

- Up to four homes sit side by side. Each measure has its own scale, starting at zero. An unknown measure is a dash with no bar.
- A home with a measured roof is drawn from its own model. One without shows a plain house icon.
- Solar marks have no bar, because most are unchecked.
- A saved suburb opens its page, with its local brief beside it, as a home does. A saved street opens its brief.
- Suburbs show their own print. A street uses its suburb's.

### Find sites

- The question comes first. `Ask` sits beside the district's name and count, and hands its text to the
  filter panel already read. Nothing changes until "Apply filters", and a question that can't be read says so.
- `Starts` holds ready searches under it. `startsFor` offers one only if the release has the layer it needs.
  The one in use is yellow, and pressing it again clears it.
- The map keeps its projection, picking and data. `paintDistrict` draws land with no reading in pale
  lavender with faint lines, so "unknown" never reads as a low value.
- Groups differ by pattern as well as colour, on the map and in its key: `markFor` in `src/lib/sites/map.ts`
  decides. Service and sewer pins also differ by shape. Lines start once a lot is large enough to hold them.
  Scales such as slope get darker from low to high.
- The selected site has a yellow line inside an ink one, which stays visible over every layer.
- All `/explore` views share the header, type and colours in `explore.css`. Colours that name a kind of
  thing on a plan (trees, strips, roof, survey points) are unchanged. Photo tools use night navy, with
  yellow for the earlier date and sky for the later one.

Run `node scripts/test-sites-page.mjs` after changing it.

### Property map

- The panel leads with the address, then Property report, Photo history, the Studio and the record editor.
  Layer switches follow under "Show on the map". Nothing that loads late sits above a switch, so one can't
  move under the pointer.
- `--map-*` in `map.css` now point at the shared palette. Dark map sets `data-daylight="night"` on the page,
  so there is one set of panel colours. The record editor is a night panel in both.
- The search sits on yellow. Yellow also marks the selected address and the switch in use. Address points are
  ink circles or white number plates, places are roof-red diamonds, survey marks keep their purple diamond
  with a white centre.
- White dashes run along the planning edge, so it differs from a flood extent without colour. The distance to
  a boundary is dashed and the distance to water is dotted, on the map and in the folded phone panel.
- Camera, picking, terrain, models, basemaps and layer data are as they were.

Run `node scripts/test-map-page.mjs` after changing the panel.

### 3D Studio

- The panel starts with the footprint, then how the model is drawn, what is on it, and the two experiments:
  sun and shadows, and a different roof. It follows the map's day or night palette.
- The scene is navy in both, so photographs and lines read the same. Its floating controls are always night.
- On the photograph the outline is thick yellow, roof edges are thin white and the other outline is dashed
  pale blue. The key draws the same strokes. The lot boundary is yellow in 3D and contours are pale.
- The relief scale gets lighter at every step, so height reads without telling its colours apart.
- Camera limits, picking, geometry, shadows and the GLB file are as they were.

Run `node scripts/test-studio-page.mjs` after changing the panel. It can't draw the WebGL scene.

### Working tools

`.daylight-tool` in `src/app/daylight-tools.css` gives Tailwind's slate, blue, cyan and emerald names Daylight
values, so older markup changes colour without a rewrite. Use it on the root of a tool that already has
Tailwind classes. New markup uses the `--addr-*` variables.

### Workbench

Scene review, review queues, processing, training, imagery dates and the Mooroolbark register.

- Day around the work, night on every photograph and 3D view. Put `data-daylight="night"` on the element that
  holds the picture. `src/app/reviews/reviews.css` owns the `--review-*` names and points them at the palette.
- A review state is a mark as well as a colour: an empty dashed ring for unreviewed, `!` for needs an edit, a
  tick for confirmed, a cross for rejected. On a photo only a confirmed outline is solid. Unreviewed is
  dashed, and needs an edit is dash and dot.
- Yellow is the outline in hand. White dots are the model's own outline when you compare.
- Roof lines: a ridge is thick, a hip thin and a valley dashed, on the photo and in the key.
- Evidence is a full, half or empty disc in a list, and a solid, dashed or dotted line on the coverage map.
  A tile that needs another try has a dashed edge.
- From photo to figures (`HowMeasured.tsx`) lists what each step read for one object: photo, shape, outline,
  roof lines or faces, height, and whether a person has checked it. A step with no reading stays in the list
  and says Not available. A score is described as an order, never as a chance of being right.

### Property report

The home's own roof leads, drawn from its mesh on a sky that runs edge to edge. Below it come three
large figures, then one line per part of the report, then the map with the two photo dates. Each line
links to the part with the figures behind it, and names its source. A solid mark is a record. A broken
one is addr's own estimate. White and pale sections take turns.

- `RoofDrawing` draws the roof from the side or from above. The masthead roof turns by drag or by its two buttons.
- A roof with a measured height has faces, sun and pitch. One without is drawn as a plain shape that says so, and reports none of them.
- Sun runs from night blue to sun yellow. Rain runs from pale to deep water blue. Neither scale is used for anything else.
- Solar counts always read "mostly unchecked".
- Anything with `su-screen` stays out of print and the downloaded report. The lists beside it carry the same figures.
- `Share`, `Bars` and `Figure` live in `src/components/suburbs/Figures.tsx` for every suburb and property page.

## Typography

Public pages in Daylight use Funnel Display for headings and figures, and Funnel
Sans for text. `src/lib/daylight-fonts.ts` loads both on the pages that use them.

Use the app's existing Geist variable for review UI, with system fallback. Address headings are 20–28px, section headings 14px, controls 12–13px. Tabular numerals aid measurement comparisons; monospace is reserved for actual coordinates or code. No promotional headlines in inspection workflows.

## Layout

A 256px review queue beside a flexible workspace. At smaller desktop widths the queue becomes 225px; below 650px it becomes a bounded list above the work area. The document scrolls naturally. Each viewport owns its canvas and horizontal toolbar overflow. Assessment notes and save actions stay in document flow.

## Elevation & Depth

Use borders to separate tools. Keep diagnostic overlays optional so the building remains visible. Avoid decorative shadows or glows.

## Shapes

Six-pixel controls and eight-pixel viewport corners. Status indications combine text with a small dot. Lucide supplies interface icons.

## Components

Review controls share `.review-button`; labels, input, select and textarea styles belong to the review shell. Native selects intentionally retain OS keyboard and popup behaviour. The existing map/CRM controls retain their owners. `RoofReviewCanvas` owns 2D inspection; `Roof3DPreview` owns model navigation.

## Do's and Don'ts

Show provenance next to geometry. Call colour-mask overlap an image check, never surveyed accuracy. Label monocular heights as estimates. Never fabricate property boundaries, neighbouring addresses, or verification status. Preserve focus rings, operable scrollbars, error recovery and reduced motion. Preserve incumbent map styling when improving the studio.

Roof facet and roofline colours retain the existing diagram palette; they are data encodings, separate from control colours.

Manual outline replacement reuses the existing correction panel, native
checkboxes and numeric controls. Two inline steps separate fragment selection
from tracing. Selected sources stay cyan; the reviewer trace uses the editor's
white line/vertex encoding with a faint fill. All actions remain inline and
wrap at narrow widths. Draft protection and cancellation follow the existing
interior-gap workflow.

## App shell

The addr wordmark links to the public page at `/`. There are two menus.

Every public page has `src/components/shell/SiteHeader.tsx`: the map, the
explorer and Find sites included. A page puts its own controls in `tools`. On a
phone the menu is a bar along the bottom. The
explorer keeps a pale bar under it for changing the property or the view.

Every workbench page has `WorkbenchHeader.tsx`, which carries Fieldwork's
menu (`src/components/annotations/admin/menu.ts`), so running addr and
checking its data are one place. From 961 pixels it is a rail beside the page,
icons with hidden names until 1,501. Below that, one button opens it over the
page. Roof review, model candidates and training coverage share the Training
entry. The row over the page holds only the page's own actions and goes when
there are none.

In both, the current page carries `aria-current="page"`. Escape closes an open
workbench menu and returns focus, and the address, scene, suburb or plan supplies the
page heading. Pages with drafts pass their guard through `onNavigate`. It
covers every link, Fieldwork's and home included. A `hrefs.map` override
returns to the captured location. Styles are in `shell.css` and read the public
palette. Run `node scripts/test-site-header.mjs`,
`node scripts/test-workbench-nav.mjs`, `node scripts/verify-shell.mjs`
and `task verify:map-shell` to check them.

## Home search, property reports and dated photos

Keep the home heading in Funnel Display, with its last phrase in the roof colour.
Map, Property report and Photo history share one address field. Changing
the destination keeps the typed query. A report or a comparison needs a
record from the property register. Map also accepts places, councils and
coordinates.

Keep the address, its suburb and the way back visible above the report.
The short section names form a horizontal strip on phones. The short
answers lead with what people come for: land, value, flood and planning.
Planning controls are named in words before their code, and no flood
control never reads as no flooding. Compare the
address with nearby sites and the suburb on one scale per measure. Keep
the counts and units visible. Leave gaps in official price series intact.
Suburb medians and estimates for this address have separate headings.

The public controls adapt Gamma’s ElasticSegment, ArcImageCompare and
LightboxViewer patterns locally. The native range input and dialog give
keyboard users access to the same dates and full screen. Report and home
previews share the viewer’s registered images, lot mask and lighting
exclusions. The public photo colours live in `src/app/globals.css`.
Use amber for the earlier acquisition and mint for the later one. Keep
both dates in the report and viewer controls. On a small preview, hide a
date label when the divider leaves too little room on that side. The
slider still announces both dates. Full screen keeps the street and
the source credits available. Keep the two frames at the same scale
between review points. The grid marks missing overlap. Hatched areas
failed the lighting check. A colour difference is a prompt for inspection.

## Property search, Studio and Fieldwork

The public page in `src/components/landing` uses off-white surfaces, dark
teal type and a labelled property illustration. Each example layer answers a
property question. Compare layers over one registered illustration and keep
the example caption visible. The flood extent and light direction are
illustrative. Map is the default search destination.
Use a north-up plan from the matched parcel and supported building shapes
for search results. Keep house numbers legible over the aerial and model views.
Use a white label for a single address and a dark circle for a group. Retain the
labelled button when there is room for only a point. The selected pin is red.

`src/app/map/map.css` owns the property panel, map controls and boundary tools.
Keep the selected lot visible between the camera controls. Put estimates first,
then switches for available outlines, with provenance in disclosures. The layers under
"Show on the map" sit in groups by subject, each counting what it has on the map. A group starts open. A phone
shows a summary below the map that expands to the full property panel.
The 3D Studio's colours are under Daylight above. Its camera controls belong
beside the viewport and its preview controls sit in a separate panel.

Fieldwork is addr's admin view. `src/components/annotations/admin/AdminFrame.tsx` puts one menu around every
page: Today, Readings, Photos, Corrections, People, and Exports and connections. It opens on Today, which lists what waits
on the person signed in. The current page is sun in the menu. Readings and Photos need the width, so between
961 and 1,500 pixels their menu is icons with the names kept for screen readers. A phone gets the workspace
name on top, five tabs below and the full menu under More. An open reading keeps its list on the left and
its history on the right, and draws addr's number and the recorded one from zero on one scale.

**Send back** returns a reading to the person who should change it. In a team, a reviewer or an owner writes what
needs to change and picks a name. The check then reads "Sent back", leaves the reviewer's list and tops that
person's Today page with the reason. Saving a changed reading, evidence or drawing puts it back in review. Until
then a reviewer can take it back. It isn't offered in a personal space, on a held-out measurement or on a decided
check: an applied reading is reopened first, because that also rolls it back. Suburb checks and photo projects
don't have it. The server keeps the rules (`internal/annotation/README.md`).

Inside addr the menu has a third group, addr, for the scans, roofs and training
that live on the computer running it. Fieldwork on its own never lists it.
**Where addr stands** repeats counts from the workbench's own routes
(`src/lib/annotations/standing.ts`). Each part loads and fails by itself, a
missing count is left out and never shown as zero, and the training count waits
for a press because it reads every saved review. **Data gaps** puts the address,
suburb and model accuracy pages behind three tabs. Their links are unchanged.

**Night colours**, at the end of the menu, darkens Fieldwork and its dialogs. It opens in day and keeps the
choice in the browser. Each stylesheet writes a colour as `light-dark(day,night)`, so give a new colour both
values. Photographs, annotation canvases, maps and measured plans stay in day, because what someone is judging
must not change with the theme. The workbench and sign-in pages keep their own colours.
`node scripts/test-fieldwork-night.mjs` checks the pairs.

**Reported posts** joins the addr group only in a tab opened from the link that
`task community:reports` prints. Hiding the menu entry is not the limit: a
separate service on this computer does every check
([community guide](docs/design/community.md#the-reported-posts-page)). Without it
the page says how to turn it on. Hide is the strongest action, and hidden posts
stay listed with **Put it back**.

Fieldwork pairs a dark image canvas with light queue and inspector panels.
Its shared styles live in `src/components/annotations/annotations.css`. They write the Daylight
values out, because Fieldwork also builds on its own (`apps/annotation-web`), without `daylight.css`.
Ink fills the main action and sun marks what is selected, with ink text on it. The sign-in panel is
sun. Label colours belong to each project, so the palette never changes them. The separate build
carries its own Latin copies of the two faces, with their licence beside them.
On a phone, drawers give the image the full width. Keep the current point,
its coordinates and the action to apply a change together. Human decisions,
model predictions, source history and agent assessments have distinct labels.

## Scene review deck

The scene route follows the Workbench rules above. The
signature interaction is the aerial review card: an object stays registered to
its real image while a directional stamp previews a swipe decision. This is a
review-specific variant, with explicit buttons and keyboard equivalents. A left
swipe requests an edit; a right swipe confirms only the visible outline/class.
Keep the surrounding layer list and measurement inspector quiet. Reuse
`review-*` CSS tokens, native selects and inline save/error feedback. Funnel
Sans is the interface face; tabular/monospace measurements support the object inspector.
The 3D preview is a separate view of the same selection and visibility state.
Scene lighting uses a Z-up sky fill and an oblique key light so adjacent roof
slopes remain distinguishable. Selection tint stays subdued; it must not flatten
the shading used to assess ridges and end faces. Lighting is a view aid only.
Map capture reuses the same header, form controls and status treatment in a
single readable column. Geographic coordinates and width remain visible before
capture. The scene deck keeps swipe decisions separate from outline taps, and
new-object drawing starts with the entire image visible. Header actions wrap on
mobile without introducing horizontal page scrolling.
When an extraction changes, the recovery notice uses the existing inline notice
and button styles. Preview focuses a carried correction in the aerial comparison;
keeping edits creates an ordinary saved revision. Changed-source warnings remain
inline with access to a fresh review and retained history.
Roof proposal controls use a native disclosure within the object inspector.
Opening roof-point editing brings the enlarged roof into view, with a quiet
**Whole image** toggle for context. Marker sizes stay consistent between views.
The proposal source and unresolved image evidence remain visible beside its
controls; generating a shape never adopts approval styling.
Tree structure uses the same native disclosure, select and metric-input controls
in the inspector. 3D object focus sits beside existing rotation and zoom actions,
with pressed state and a **Whole scene** label for the return action.
**Isolate object** / **Show surroundings** uses the same toolbar and pressed state
to remove visual occlusion while inspecting an object, without changing its data.
Vehicle shape extends that disclosure with native body-style selection, decimal
heading/proportions and explicit front/axis buttons. A white aerial direction
arrow supplements the numeric bearing. Fit notices reuse the existing inline
correction treatment; estimated vehicle styles never use approval styling.
Vehicle, road/surface and tilted solar direction arrows end in a small white
and class-colour handle. Its transparent 40-pixel hit area includes the centre,
and keyboard focus uses the shared focus colour. Dragging previews direction;
the hint distinguishes turning the handle from swiping the rest of the card.
No extra toolbar row is added. Prediction arrows retain their read-only display.
In the 3D view, the selected object's height uses a white dashed measurement
line and a cyan-ringed vertical handle with a 44-pixel hit area. The adjacent
label distinguishes thickness from height. Dragging previews the mesh with a
steady camera; releasing commits one edit. The numeric inspector remains the
precise alternative. Prediction and partial-footprint previews omit the handle.
Split/merge extends the same registered image editor. Cyan marks selected source
outlines, amber marks other candidates, and a dashed white line previews the cut.
Keep native checkboxes, numeric coordinates and a bounded choice list accessible.
Replacement provenance appears as an inline notice with links to the new objects.

Groups use the same registered imagery beside a bounded membership list.
Class colours identify outlines; stronger opacity and checked controls identify
members. Prediction comparison retains its dotted white outlines. Create/rename,
cross-layer selection and removal use existing native fields and review buttons;
all changes remain ordinary scene drafts. The layout stacks at smaller desktop
widths and on mobile. Group 3D reuses the existing scene camera toolbar, with
**Focus group** and **Isolate group** naming the scope of each action.

The scene training view uses a compact class-by-split matrix followed by image
rows from the actual captures. Matrix cells link to the corresponding review
work; image thumbnails keep coverage numbers grounded in their source. Numeric
columns use tabular figures and retain separate image/mask counts. On small
screens only the table scrolls horizontally; image actions and native filters
wrap into the existing single-column review layout.

The model-check panel sits with the selected class/split review list. It reuses
the review surface and compact table language, with explicit denominators,
neutral score text and a dash for undefined values. Method and per-image
provenance stay in native disclosures. Avoid green accuracy badges on seed
datasets; a high score with one image is still a small sample.

The scene review card leads the laptop viewport: compact address and filter
controls above it, image progress in the adjacent inspector, and the cross-image
queue directly below the card. At 1280 × 720 the source image and both swipe
buttons should be visible together. Aerial and 3D heights scale with the viewport;
long forms and mobile layouts keep natural document scrolling. The existing
palette, typography and registered swipe-card treatment remain the visual owners.
A quiet **Only review layer** checkbox hides unrelated outlines and meshes during
a class review; turning it off restores the chosen layer visibility.
On phones, **Jump to review** moves directly from setup controls to the same card;
it keeps the document scrollable and leaves the current object and draft intact.

Focused aerial views fit the selected object's bounds to the card's actual
aspect ratio. Long road surfaces should use the landscape width instead of
appearing in a small central square. Keep the existing card height so imagery
and swipe decisions remain visible together. Comparison layers share one frame;
outline editing holds that frame steady. Whole-scene view retains the complete
capture, and the existing zoom/focus buttons own navigation without another
toolbar or a new visual treatment.

Building roof observations live in the existing inspector under **Roof training
feedback**. Use a native roof-family select and one checkbox for image rooflines;
keep estimated heights visibly separate. Stale geometry uses the existing inline
notice. Training coverage shows two rows under Buildings using the established
split table, with saved-check details and exact-object links in a disclosure.
This adds no competing save or approval bar.

The 3D roof-point variant reuses the scene card's native select, metric input and
44-pixel vertical handle. A compact **3D edit handle** row appears above the mesh
for buildings with roof geometry; point choice reveals its numeric height beside
the selector. The row wraps on phones. The selected connected ridge uses the
same green as the aerial roof editor; a quiet line links the height handle to
its measurement. Viewport-edge handles stay reachable rather than disappearing
during an edit. Geometry feedback follows the existing inline notice treatment.

3D comparison extends the existing amber prediction encoding. Solid current
surfaces remain the primary geometry; amber X-ray edges and faint original
surfaces show the model estimate. A compact wrapping legend names both layers
and explains original-only or reviewer-added selections. It uses the existing
muted/amber colours and adds no save controls. The same treatment applies inside
group inspection. Comparison geometry is visual context, never an edit target.

Roof shape learning extends the Buildings coverage section using the existing
split table, native run selector and disclosure controls. Readiness and metrics
use neutral text with visible roof/end denominators. A fitted experimental
candidate does not receive an approval colour. Excluded training/validation
examples link to the ordinary object editor. Provenance and local fitting
instructions sit in a disclosure; the main flow remains visual review.

The main map places **Neighbourhood analysis and parcels** under **Layers**.
It contains the saved/model source switch, class filter and explicit refresh.
House-level analysis starts on the selected address card. Scene review retains
its full editor, a Map link to the captured location and a separate Re-analyse
scene action. Object colours match the scene class legend.

## Focused roof line workspace

Roof-line editing follows `docs/design/roof-editing-workspace-v1.png`: a single
registered canvas beside a contextual inspector, with compact tools above and
one save bar below. The wireframe is a layout reference; generated roof imagery
is never used as data. `RoofLineEditor` owns line visibility, comparison,
selection and notes; `SceneReviewPage` owns scene selection and saving. The
existing `--review-*` variables in reviews.css remain the runtime token source;
scenes.css consumes them without creating a competing panel palette. Roof line
colours remain the existing data encodings. The scene header groups secondary
actions in a native disclosure, and the scene rail can reveal empty classes.

The inspector has a bounded scroller only on desktop. On narrow screens it
stacks below the canvas with natural document scrolling. The save bar stays
reachable at the viewport bottom within the editor; it never conceals the last
form field. Roof type counts, line numbers and lengths use tabular figures.
