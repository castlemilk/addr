# How addr looks and sounds

addr holds what is known about an address: its land, its light, its suburb and the people who live around it. People come to look for a home, to understand a suburb, or to talk about their street, and they should be able to move between those three without noticing a seam.

The look is called Daylight, and it rests on one idea: **light is information**. Where the sun falls decides which room is warm, which yard is worth having and which side of the street people walk on. So addr shows every place at an hour of the day, and one control, the `SunDial`, moves that hour through the whole page.

## Four rules that decide most things

1. **The place comes first.** Its name is the largest thing on the page, and the block or its picture is the first thing you see.
2. **Every fact shows where it came from.** Record, estimate, someone's word, or checked by a person. Each has its own line (`Source`).
3. **A gap is an answer.** “Not measured” is never a zero, a dash or an empty space (`Reading`).
4. **Shadows are sunlight.** Nothing in the interface casts a shadow for decoration. If you see one, it tells you where the sun is.

## How addr sounds

Like a neighbour who has read the documents: plain, warm and exact. Short sentences, everyday words, sentence case, and the unit always with the number.

| Say | Instead of |
| --- | --- |
| The yard is sunny until 6 pm in January | Optimal solar exposure |
| Not measured | N/A, 0, a dash |
| No flood overlay is mapped here. That is not a promise it won't flood | Flood safe |
| Does not hold up: the living room faces south | False claim |
| Keep this shape | Submit |
| Too few records to show | Insufficient data |

- Give the date of anything that can go stale.
- Call a home for sale a home, not a property or a listing. “Property report” is the one exception.
- addr is always lower case, even at the start of a sentence.
- Never score a suburb, rank its people or say who lives there in a way that sorts them.
- No exclamation marks in evidence. They're fine in a welcome.

## Colour

White pages, deep indigo words, and large flat areas of sun and sky. Colour marks light, place or evidence. It never decorates a card.

- `page`, `card` and `tint` are the grounds. `ink` is for reading and `soft` for sources and dates.
- `sun` is the brand. Give it one large area on a screen: the block behind a place name, or one band. After that it marks light, the price of a home for sale, or something waiting on you. Text on it is always `on-sun`.
- `sky` stands behind blocks and maps. On pages with a dial, `Sky` swaps it for the hour: `hour-dawn`, `hour-day`, `hour-golden`, `hour-night`.
- `roof` is the thing you are looking at now: this home, this hour, this pin. One at a time. For words, use `roof-text`.
- `leaf` means a person has checked it, and nothing else. It never means good, up or go.
- Prices and changes stay in `ink`. A rising price is good news for one reader and bad for the next.

Direct sun uses its own scale, `sun-0` to `sun-4`. It runs from dark to light, so it reads without colour vision. Maps draw land with `data-lot`, `data-ground`, `data-tree`, `data-building` and `water`.

## Day and night

Both themes hold the same tokens. Day is for the public pages. Night comes on after sunset on the dial and for readers whose device is set to dark, and it is always on in the workbench (`WorkbenchBar`), where roof edges and mask lines need a dark ground.

At night the main button turns to `sun`, and the dial turns from indigo to `sun`, like a lamp. Put `data-theme="night"` on any element to turn just that part. Blocks of `sun` set their contents back to day by themselves.

## Type

Two matching families, both free to use and hosted with the app.

- **Funnel Display** says place names, titles, prices and large figures: `place`, `title`, `heading`, `subheading`, `figure`. It is wide and a little odd, so keep it large and short.
- **Funnel Sans** does all the reading: `lead`, `body`, `strong`, `small`, `tick`.

Titles sit tight (`-0.025em` or closer) and never in capitals. Figures use even-width numerals so columns line up. Nothing is smaller than 13px. Text is left-aligned and runs to about 70 characters.

## Shape and space

- Cards, photos and panels have a `radius-lg` curve with **one square corner**. The square corner points at the place the thing is about: a pin's at its spot on the map, a card's at the heading it belongs to, a home's photo at its address. Buttons, tabs and chips are full pills because they point at nothing.
- Pages are mostly open. Use a card only when something has to be picked up, compared or posted. Facts sit in rows on `line`.
- Sections breathe: `space-9` above and below on a wide screen, `space-7` on a phone. Things that belong together sit within `space-3`.

## The four kinds of picture

They must never be mistaken for each other.

| Picture | Where it goes | Where it never goes |
| --- | --- | --- |
| **Print**, an illustration | Suburb, street and community headers, lists of places, empty states, the home page | Reports, maps, homes for sale, anywhere it could pass for a record |
| **Block**, drawn from mapped shapes | Homes, streets, the map | As decoration, or with shapes that aren't mapped |
| **Photo**, dated | Reports, homes for sale, comparison | Without its date and source |
| **Avatar**, a native animal or a drawn persona | Beside a post | As the face of a real person |

**Every place has its own print.** addr already holds 15,338 of them: one for each suburb, town and locality, each state, and Australia. They are the face of the brand, so lead with them. The home page opens on one, a suburb page opens on its own, and a list of places is a row of them (`PlaceThumb`). Never borrow another suburb's picture. If one hasn't loaded, show the pin. They are drawn at golden hour, and the page's hour cools or darkens them.

Prints have one style: a screen-printed Australian street or landscape in terracotta, eucalyptus, butter and sky, with clean outlines and a light grain. No signs, no lettering, no house numbers, no recognisable people. When a street has its four prints, they follow the dial.

Spot drawings (bench, letterbox, camera, map, gum, magpie) are one object with a short green shadow, on nothing. One to a page.

## Icons

Lucide at a 2px stroke, always beside a word. `Icon` lists the set in use. Lucide has no roof face or lot split, so draw those as a small plan of the real shape rather than inventing a symbol.

## Moving

Things move when the hour does: shadows turn, the sky changes, the bars pick a new hour. Buttons and tabs change colour in 160ms. Pages don't slide, fade in or bounce. With reduced motion the hour jumps straight to its new place.

Movement belongs to the hand. A run of hours, months, years or places is something people take hold of: `Track` for stops in order, `PictureTrack` for a few places, `Reel` for a long row of cards. All three follow the finger, carry a flick on and settle on a stop. Charts of hours and years can be swept the same way.

- Keep the whole run in view, in miniature if it must be. Nobody should have to guess what's past the edge.
- Only a sideways move belongs to the row. Up and down always belongs to the page.
- Nothing moves on its own except after someone presses Play.
- Every row works with arrow keys and says where it is.

## Everyone can use it

- Text is at least 4.5:1 on every ground its token names, in both themes. Control edges and focus rings are at least 3:1.
- Everything you can press is at least 44px tall, or 40px inside a group.
- Every drawing that carries a fact has the fact in words nearby. A block says what its shadows show.
- State never rests on colour alone: a tick, a line style, a hatch or a word goes with it.
- The dial works with arrow keys and reads out the hour and the height of the sun.

## Samples

A design often has to show a reading before addr has it. A made-up reading always carries the wave: `Source kind="sample"`, or `sample` on a bar. It's outlined, never filled. If a whole section is made up, one `Notice` at the top says so and names what will replace it.

Never put a sample on a page people can use, and never let one stand beside a real reading without its wave.

## Charts and drawings

- When a page looks across many places, start with a `SquareMap` and link it to a `Scatter` or a `Spread`, so picking a place in one picks it everywhere. Give what stands out its own `Finding`: the sentence, what it rests on, and what would make it wrong.
- End every public page with a `SceneFooter`. Its links stay on the page colour and the sun crosses real roofs below them. Keep it slow, tie it to the page's hour, and say what is real in it.
- Show how much is known with a `Flow` before showing what's known. If a model's count fails a check, hold it back and say so. A map of its mistakes looks just as convincing as a map of the truth.
- A roof seen from above is `RoofLines` when the lines matter, and `RoofPlan` when each face carries a figure.
- Ask what the reading is before drawing it. One number is a `Figure`. A share of a whole is a `ShareBar`. A few places on one measure are `Bars`. Hours are `HourBars`. A direction is a `WindRose`. A line across the ground is a `GroundSection`. Faces of a roof are a `RoofPlan`. Several measures on several places are a `CompareTable`. Many things on a few measures are a `DataTable`. A run of hours, months or years is a `Series`, or a `Track` when each stop has a picture. Squares of a district are a `TileGrid`.
- The home or hour you're looking at takes `sun` or `roof`. Everything else takes `bar`. Nothing is coloured good or bad.
- Water has its own scale, from pale to `water`. The sun scale is only for sun.
- A chart that can be touched also works from the keyboard, and says its reading in words underneath.
- If a reading was tested in only some directions, hours or places, draw the untested ones as gaps.

## A property report

An address has too much in it for one page. The report opens with three `Figure`s and a grid of `ChapterLink`s, each answering its question in a sentence. Each part has a page of its own, in this order: sun and shade, rain and flood, heat and wind, ground, house and roof, trees, street edge, pipes and services, planning rules, photo history, value, around it, sources and data.

Every part ends with what it can't tell you.

## On the workbench

Work on the left, the thing itself in the middle, its measures and the decision on the right. `OutlinePhoto` is the thing itself for anything seen from above. White dashes are a guess, green is checked, yellow is in hand.

Nothing on the workbench reaches the public pages until a person has agreed with it. A test score belongs to a test set, so say which one. Never show it as the chance that one roof is right.

## How a page is put together

1. `SiteHeader`, then the place: a `PlacePrint` for a suburb or street, or a `BlockModel` on `Sky` for a home.
2. One sentence that says why this place is like it is.
3. Two to four `Figure`s, with sources.
4. The evidence, in the order people decide: light, size, what changed, what applies here, what's nearby.
5. People: `HourNote`s, `PostCard`s and what is being discussed.
6. A way on: up to the suburb, across to homes for sale, or into the street.

Homes for sale is the only part with no source yet. Until addr has listings it is allowed to show, use sample homes and keep the word “Sample” on them.
