# Parts

What each Daylight part is for and how to use it. `parts/props.d.ts` lists every prop, and
`parts/examples.jsx` holds the example that the built page shows under each name.

## Brand

### Logo

The roof-and-shadow mark with the word addr; its shadow falls where the sun puts it at the hour you pass.

Use it top left on every page and nowhere else on that page. Pass `hour` and `season` from the page so the mark agrees with the sun dial. With no hour it shows half past three in January, which is also the fixed version in the Logos group.

- Smallest size 24px high. Keep half the mark's height clear around it.
- The roof is always sun yellow. The word and shadow take `ink`, or white on a dark ground.
- Never add a gradient, an outline or a tagline.

### Icon

One line icon from Lucide, the set addr already uses, at 2px stroke.

Icons sit beside words. Use one alone only inside `IconButton`, which carries a label. Pass `label` when the icon says something the text doesn't. Sizes: 16 in small text, 20 in buttons and lists, 22 in search and notices.

Illustration does the friendly work, so icons stay plain: no fills, circles or two-colour versions.

## Actions

### Button

A pill button for one action, named with a verb.

- `primary`: the main action of the view. One per view.
- `sun`: the one step you most want someone to take in a buying or review flow, like Ask for an inspection or Looks right.
- `line`: everything beside it.
- `quiet`: undo, clear and cancel.

Say what happens: “Keep this shape”, not “Submit”. A button keeps its words while it works, and is disabled only when the reason is on screen.

### IconButton

A round 46px button for a tool everyone recognises: turn, zoom, find me, save, close.

`label` is required. It is read aloud and shown on hover. Pass `pressed` for tools that stay on.

### Segmented

Two to five choices for how you are looking at the same thing.

Use it for map or list, or 15 Jan or 15 Jul. Changing it never loses work or leaves the page. For sections of one page use `SectionNav`, and for swapping a panel use `Tabs`.

## Navigation

### Tabs

Swaps what one panel shows, for up to five panels.

Use it inside a side panel or a card. A full page of evidence scrolls with `SectionNav` instead, so people can find and share any part of it.

### SectionNav

Links to the parts of a long page, stuck to the top while you read.

Name parts by what they answer: Size and shape, How it's changed, Around it. The current part stays in the middle of the row. When the row is wider than the page it fades at the side with more, and you can drag it.

### SiteHeader

The one header for every public page.

The parts are the product: Map, Homes, Suburbs, Councils and Community, beside one search. Find sites sits under Map, and the local brief under Community. Signed-out visitors see Sign in, and members see their animal. Pass the page's `hour` so the mark's shadow moves with it. On a phone the parts move to a second row here. In addr they are a bar along the bottom, and the search takes that row.

### SceneFooter

The end of every public page: all the links, over the sun crossing real roofs.

The picture starts at the page's hour. Pass `onHour` and dragging the sun changes the hour for the whole page, so a page can turn to night from its own footer. After sunset the windows light up.

Links sit above the picture on the page colour, never on it. Nothing on it says that it can be dragged, so people find that for themselves. A pause button and an hour slider appear for anyone using a keyboard. It moves slowly, stops when it's out of sight, and holds still for anyone who has turned motion off. Say in `note` what is real in it.

### WorkbenchBar

The slim night header of the review tools.

The workbench is addr after dark: the same parts on night values, because roof edges and mask lines read better there. It wraps the map tools, scene review, queues, processing, training and Fieldwork, which each had a header of their own.

### PlaceTrail

Shows where a place sits, from Australia down to the home, and gets you back up.

Every page about a place carries it. The levels are the ones communities use: country, state, suburb, street, home. Keep the filters someone arrived with when they go back up.

### PlaceSearch

Finds any address, street or suburb, and shows the shape of the land in the results.

One field for everything, because people don't know which kind of place they typed. Results name the place first, then where it is, then one or two facts that tell similar results apart. An address draws its lot and roof when they are mapped. `modes` lets the map page choose what opening a result does.

If nothing matches, say what was searched and offer the nearest suburb.

### ChapterLink

One part of a long report, with its answer already showing.

The overview of a property report is a grid of these. The title names the subject, the line under it answers the question in one sentence, and the source says how sure that is. People should learn something from the grid before they open anything.

Use it for parts of one report, not for general navigation.

### QuestionList

Questions people ask about a place, one of them open.

It drives a panel beside it. Write each as someone would say it: “Could it flood?”, not “Flood overlays”. Five to twelve questions. The open one sits on `sun`.

Also used for saved searches, where the question is the search.

## Light and time

### SunDial

Moves the sun, and with it every shadow, sky and hour on the page.

This is addr's signature control. One dial drives a whole page: the block, the header picture, the light figures and the notes for that hour. It opens at the hour it is now, in January from October to March and July otherwise.

- Drag it, or use the arrow keys. It moves in quarter hours.
- After sunset the handle becomes a ring.
- `floating` pins it to the bottom of map and home pages. Leave 120px clear under the last content.
- It shows where the sun is, not the weather. Never put cloud or temperature on it.

### HourBars

One bar for each daylight hour, with the hour you are looking at picked out.

Use it for sun reaching a roof or a yard, and for station weather by hour. Bars are buttons that set the page's hour. An hour with no reading is hatched and says “not measured”, so it can't be taken for zero.

### Track

A line of stops you move along by hand, where every stop carries its own small picture.

Use it when the order matters and people want to feel the change: the hours of a storm, the months of the year, the years with a photo. The whole run stays in view. The stop under the hand grows, the yellow tag names it, and the sentence below says what it means.

- `glyph`: `day` for daylight over 24 hours, `drop` for rain, `tube` for a level, `sky` for the sun's height at an hour, `photo` for dated pictures.
- A stop with nothing recorded is `off` and gets a dashed ring with its reason. People can still land on it.
- `play` adds a Play button. Taking hold of the line stops it.
- It leans a little past each end, carries a flick on, and always settles on a stop. Arrow keys, Home and End work. An up-and-down swipe or wheel stays with the page.
- With reduced motion it goes straight to the stop.

For readings that need exact heights, use a `Series`. For one number with no picture behind it, use a `Range`.

### Sky

A ground that takes the colour of the sky at the hour you pass: peach at dawn, blue by day, gold before sunset, indigo at night.

Put a block, a map or the top of a home page on it. It also switches the text and controls inside to day or night values, so they stay readable whatever theme the page is in. Use it once on a page, near the dial that drives it. The colour is the hour, not the weather.

### RoofPlan

A roof from straight above, each face coloured by one measure.

The default measure is hours of direct sun between 8 am and 5 pm, on the `sun-0` to `sun-4` scale. Pass `values` for any other, like litres of rain with `tone="water"`. Faces are numbered so the drawing, the table and the 3D model agree.

- It assumes nothing is in the way. Say so beside it, and give addr's full figure with trees when there is one.
- North is always up. The 3D model is the one that turns.
- Colour is never alone: the hours are in the label and in the text for the face you pick.

## Evidence

### RoofLines

One roof seen from above, in metres, with north up. Every layer is optional, so the same part shows a first guess, the lines seen in the photo and a person's correction.

- `faces` are numbered and can be picked. Pass `fill` to colour them by pitch, sun or anything else.
- `lines` are ridges, hips, valleys and gutter edges. Valleys are dashed blue, because water runs along them.
- `seen` (green) is what the photo shows. `raw` (dashed coral) is the outline as first found.
- `marks` holds one correction: `before`, `after` or `person`.

Say what is a guess and what a person drew, in words next to the plan. The colours alone don't say it.

### SquareMap

A place cut into equal squares. Size and colour carry the same reading, so it still works without colour.

Pass `v` from 0 to 1, or nothing when the square is too thin to read. `lit` fades the squares that aren't part of the selection. Link it to a `Scatter` by sharing `on`. Drag, tap or use the arrow keys.

### Scatter

Every place as a dot, with one measure along the bottom and one up the side.

Use it to show whether two things go together, and say so when they don't. Give the number of places beside it, and never call a pattern a cause. `guide` draws the middle value as you move across. Pressing anywhere picks the nearest dot.

### Spread

Where one place sits among all the others.

Always say how many others there are. `noun` names them. Leave out the comparison when fewer than about twenty places have the reading.

### Flow

A count that gets smaller step by step, and why.

Use it to be plain about how much is known: how many addresses there are, how many can be seen, how many match one roof. Picking a step explains it. Split a bar with `parts` and name each one.

### Finding

One thing worth noticing, said in a sentence, with what it rests on and what to keep in mind.

The title is the finding, not a topic. `basis` gives the count. `caution` says what would make it wrong. Never use it to rank or label the people who live somewhere.

### Source

Says where a fact came from, with a line you can recognise at a glance.

- **Solid**, `record`: a public record. Name it and its date.
- **Dashed**, `estimate`: addr worked it out from imagery or models.
- **Dotted**, `said`: a person or an agent said it.
- **Solid with a tick**, `checked`: a named reviewer has confirmed it.

The same lines draw outlines on maps and blocks, so a dashed roof there and a dashed source here mean the same thing. Put a source under every figure that someone could rely on. Never move something up the scale because several people said it.

### Reading

A value with its unit, or a plain statement of why there isn't one.

A gap is an answer. The states never share words or look like zero:

- `missing`: nobody has measured it.
- `unmapped`: the layer doesn't cover this place.
- `hidden`: the photo can't see it, under a tree or deep shade.
- `withheld`: too few records to show without pointing at someone.

A measured zero is a value: show 0 and what was counted. Don't print a dash, N/A or an empty cell.

### FactList

Rows of measured facts, each with its source or its gap.

Order rows by what decides something, not by which data set they came from. Up to eight rows, then group them under headings. Values line up on the right in even figures. Keep the unit the source used.

### Figure

One large number that carries a section, with the sentence that makes it mean something.

Two to four across a page, once near the top. The label is a plain phrase that names what was counted, where and when. If a change matters, say it in words with its period. Never colour a change green or red: a rising price is good news for one reader and bad for the next.

### ShareBar

Parts of a whole, as one bar with every part named.

Use it for homes by type or how people travel. Largest first, five parts at most, and join the rest. What isn't stated keeps its own piece, so the bar always adds up. The parts differ in lightness as well as colour.

### Bars

Compares one place with a few others on one measure.

The place you are reading about comes first in sun yellow and the rest share one quiet colour. Say the measure and unit in the heading above. Start at zero. Up to eight rows.

### ClaimCheck

Holds a line from a listing up against what addr can measure.

Quote the claim exactly. Then give a verdict, one sentence with the measurement, and the source.

- `agrees`: Holds up.
- `partly`: true for part of the day, the year or the lot. Say which.
- `differs`: Does not hold up.
- `unknown`: Cannot tell yet. Say what would settle it.

Check facts only: light, size, slope, distance, trees. Leave taste alone, and never guess why an agent wrote it.

### CompareTable

Two to four places side by side, one measure to a row.

Suburbs carry their picture at the top. `bar` adds a small bar scaled to the row, which shows size without saying which is better: never colour the highest or crown a winner. A missing reading keeps its cell and gives the reason.

On a phone it scrolls sideways and the page doesn't.

### Series

Any run of readings on one measure: 24 hours, 13 months, 20 years.

- A gap is an outlined box on the ground line, never a bar of zero.
- A sample is outlined in terracotta and never filled, and its caption says so.
- The picked bar takes `sun`. Its reading sits underneath in words.

Label every second or fourth bar with `every` when there are more than ten. For a home's day in the sun, use `HourBars`.

### DataTable

Many things of one kind, one to a row: roofs, features, addresses, runs.

Press a heading to sort. Numbers sit right and start from the highest. A missing reading sorts last, whichever way the column runs. The first column opens the row, and the open row turns `sun`.

Two to four places on many measures are a `CompareTable`, not this.

### MatchCount

How many places fit a search, out of how many could be checked.

The second number matters as much as the first. It counts only places with a real reading, and the line under it says what was left out.

## Places

### PictureTrack

A line of pictures that all stay in view. The one under the hand opens and the rest make room.

Use it to choose between five and ten places when the picture does the talking, with something bigger changing above it. Names show only on the open picture, so keep a heading nearby that says which place is chosen. It moves the same way as `Track`. For more than ten, use a `Reel`.

### Reel

A row of cards wider than the page, with the whole row in miniature underneath.

The bracket shows which cards are in view. Drag the cards, the bracket, or use the arrows, a sideways swipe or the Tab key. Pictures slide a little inside their frames as they pass, which goes away with reduced motion. When every card fits, the strip hides itself.

- Pass `minis`, one small picture for each card, in the same order.
- Pass `noun` so the count reads as words: “4 to 8 of 26 suburbs”.
- Use it for things to browse. Never put steps, prices or warnings in a row that hides some of them.

### BlockModel

A standing model of a real block, with shadows for any hour.

It leads home, street and map pages. The home you are looking at has the `roof` colour and its neighbours are pale. Everything on it comes from mapped shapes: lots, roofs, trees and the slope. Shadows lie where the sun puts them.

- Stand it on a `Sky` with the same hour.
- Draw estimated shapes with a dashed edge.
- Six pins at most. Beyond that, group them.
- Offer turn buttons and keep north known. Always have a written version of what the light shows.

### Pin

Marks a place on a map or a block. Its square corner points at the spot.

- `address`: an address or place name.
- `sale`: a home for sale, with its price.
- `note`: something a neighbour said.
- `count`: several places together.

The selected pin takes `roof` whatever its kind. Zoomed out, pins join into counts. They never cover each other.

### PlacePrint

The header picture of a suburb, street or community: an illustration with the name on a block of sun.

Give it one print, or four of the same view for morning, day, late sun and night, and it follows the page's hour. addr has its own print for each of its 15,329 suburbs, for every state and for Australia. One print still follows the hour: it warms before sunset and darkens after it.

`lead` adds one sentence about the place. `whole` adds a button that opens the picture uncropped, with its credit.

The line in the corner always says the picture is not a record of the place. Prints stay out of reports, maps and evidence, where only real photos, plans and models belong.

### PlaceThumb

A small picture of a suburb with its name, for lists of places.

Every suburb, town, state and Australia itself has its own print in addr, so a list of places is a row of pictures. The square corner points at the name. Pass `hour` and the picture takes the light of the page. With no `src` it shows a pin on `tint`, never another suburb's picture.

- `md` for places to open, `sm` in tight lists.
- One line of detail at most: a state, a count, or how much addr holds there.

### PhotoCompare

Two dated photos of the same ground, with a line you slide between them.

Use it only for photos of one place from one angle. Dates are always on the picture: the earlier one on yellow at the left, the later one on blue at the right. Say who took them below. Describe what changed in words too.

The pictures in this example are illustrations standing in for aerial photos.

## Reading the land

### WindRose

How open a place is to the wind from eight directions.

Each wedge is the share of paths with no house or tree in the way, looking out from 1.5 m above the ground. The dashed outline shows the same without trees. It says where wind could reach, never how hard it blows, so don't put speeds on it.

A direction with no reading is a dotted outline and says “Not measured”.

### GroundSection

The ground along one line, from the street to the back fence.

Drag along it to read the height at any point. Heights are stretched so a gentle fall can be seen, and the source line should say so. Marks name what the line crosses: the road, the path, the boundary, the house.

Give the survey date. Old contours don't know about new retaining walls.

### RainDay

Rain through a day, in the parts the gauge recorded.

Bars can cover different lengths of time, so each one names its hours. Pick a bar to carry that rain into a roof or a block. A gap is hatched, never a zero.

Name the gauge, the date and the time zone under it. Rain on the home can differ from the gauge.

### LayerList

Everything the map can show, in groups that open one at a time.

Groups follow what people look for: buildings, trees, water, rules. Each says how many are on. A layer that can't be shown stays in the list with the reason, so nobody wonders if it was forgotten.

It lives in a panel over the map, and in the page above the map on a phone.

## Workbench

### TileGrid

A district as squares, each with the state of the work or the strength of the evidence there.

Pick a square to open it. Arrow keys move between them. Failed squares carry a cross and running ones a dot, so the colours aren't doing it alone. The key counts each state.

Evidence bands say how much backs a reading up. They aren't accuracy, so don't turn them into a percentage.

### OutlinePhoto

Outlines on a photo from above: to look at, to correct, or to draw.

- White dashes: a model's guess. Solid green: a person has checked it. Yellow: the one in hand. Faint coral dashes: turned down.
- `edit` puts a handle on every corner. Drag it, or tab to it and use the arrow keys.
- `onAdd` turns pressing the photo into drawing. The first point is bigger, because that's where the shape closes.
- `lines` draws ridges in yellow, hips in blue and valleys in coral.

Every line has a dark edge so it reads on grass, tile and bitumen. Say the photo's date and maker in `credit`.

### QueueItem

One item in a review queue: a small crop, its name, why it is here, and its state.

Shown on the workbench's night ground. Put what makes it worth looking at in the second line, like “Two faces overlap”, not a file name or a score. J and K move through the list.

### SaveBar

Holds unsaved review work, and says plainly that it is not saved yet.

Say what changed (“Moved 1 corner, flipped 1 edge”) and offer undo beside save. It leaves when the work is saved or thrown away, and never by itself.

## Community

### AvatarPicker

Eight animals, eight backgrounds and five things to wear: 320 faces, and none of them a photo.

The small details vary with the username, so two people who pick the same animal still differ.

### ReplyTree

A conversation in branches. Each answer sits under what it answers.

Folding a branch keeps the count. A deleted reply leaves its place so the answers to it still make sense. A persona is named as one, with the member who posted it. Cite the record a reply leans on with `source`.

### Person

Who is speaking: a member's animal, or a Q&A persona's portrait, with the name and when.

Members pick a native animal, a sky and an accessory, never a photo. A persona is a writing voice, so the line under it always names the member who posted it: “Persona by @blue-wren”.

### PostCard

A discussion about a place, with its topic, sources and votes.

Every post belongs to a place, which shows under the name. Attached sources list before the votes, because a claim with a notice behind it matters more than a popular one. If the post is about a time of day, pass `hour`: reading it can move the page's sun there.

Votes sort the list. They are never shown as proof, so keep them small and plain.

### HourNote

Something a person who lives here noticed at an hour of the day.

These make a street page: parking at 7:15, kids at 3:30, the breeze after six. Keep each to a sentence or two about the street, never about a person or household. The note nearest the page's hour turns yellow.

## Homes

### HomeCard

A home for sale: photo, the hour its light is best, price, rooms, and one reason to look.

The yellow corner holds one fact only addr knows, usually light. Below come the price, rooms and address, and then a sentence that is true of this home and not of the next one. Write “Offers over”, “Auction 14 Feb” or “Price on request” in full, exactly as advertised.

The photo is always the agent's or owner's. Never use a print or a model render in its place: with no photo, show the block. `sample` marks example homes and stays until there is a real, permitted listing source.

## Forms

### Field

A labelled text box, one line or several.

The label stays above the box. The placeholder only shows an example. An error says what to do next, below the box, with an icon as well as colour. Keep what someone typed when something fails.

### Select

A menu for one choice from a list of six or more.

With five choices or fewer use `Segmented` or radio buttons, so people can see them all.

### Check

A tick box, radio button or switch with its words beside it.

A tick box waits for a button. A switch takes effect at once, such as turning a map layer on. The whole row can be pressed.

### Range

A slider with its value written beside the label.

Use it where roughly is good enough: slope, price, distance. Say plainly what homes with no reading do when it moves.

## Status

### Notice

A message about the page, in the page, where it matters.

- `info`: worth knowing.
- `caution`: read this before you rely on it.
- `problem`: something failed. Say what still works.
- `checked`: a person has confirmed it.

Lead with what it means for the reader. Leave notices up until the thing they describe changes.

### Status

The state of one piece of review work.

Yellow always means it is waiting on you. A model's guess is outlined, never filled, because nobody has agreed with it yet. Don't use this for listings or posts.

### EmptyState

Says why there is nothing here and gives the next step, with one small drawing.

Use bench for a quiet street, letterbox for no posts or homes, camera for no photo, and map for a place that isn't covered. The heading is the fact. The text says what would change it.

A gap inside a page of evidence uses `Reading`, without a drawing.

### Loading

A small sun coming up over the horizon, with words for what is on its way.

Name the thing: “Measuring the roof”. Show the parts of the page that are ready and use this only where one is not. If it takes more than ten seconds, say so. With reduced motion the sun sits still.
