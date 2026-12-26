# The council view

The council view is for people who look after a whole council: councillors, planners and the businesses that work with them. It shows every suburb in one council through a lens, groups and filters the suburbs, finds where two things overlap, and compares up to four councils.

| Address | What it is |
| --- | --- |
| `/council` | Analyse my council: find a council by name or state |
| `/council/<state>/<council>` | Step one, the overview: main figures, what stands out and the eight lenses |
| `/council/<state>/<council>/<lens>` | Step two, one lens: the map, groups and filters, where two things overlap, and the suburbs table |
| `/council/compare` | Compare my council: find a council to start from |
| `/council/compare?with=vic/yarra-ranges,vic/maroondah` | A council beside its neighbours, and up to four councils side by side |

`<lens>` is `land`, `people`, `homes`, `work`, `business`, `overlays`, `services` or `prices`. The rest of the address holds the measure (`by`), the filters (`where`, `own`), the suburb (`pick`), the councils carried between the two halves (`with`), and the overlap (`down`, `across`, `at`). A link to a council that has a measure or a filter goes straight to the lens that shows it.

The pages read the national suburb release and nothing else. They store nothing and need no account.

## Where it sits

The view has its own frame, with a "business" label and a way back to the public site. To put it somewhere else, move `src/app/council` and change `COUNCILS` in [`src/lib/council/links.ts`](../../src/lib/council/links.ts). Every link follows. `SIDE` in the same file is the label.

It isn't in the public build. That build leaves out flood, bushfire and zoning outside Victoria until their terms are settled, and these pages lean on all three.

## Which suburbs belong to a council

The release says what share of a suburb's people live in each council.

- A suburb is in a council from 5% of its people. Slivers below that come from outlines that don't quite meet.
- A suburb on the border is in both councils. Its people, homes and land are split by the same share, and the page says so on that suburb. "Leave out suburbs that are mostly in another council" keeps those with half or more.
- The council's land uses its official area. A total for some of its suburbs shows only where all of them add up to within 10% of that area, which holds for 459 of 543.
- 541 councils have a page. So do the unincorporated areas where people live, like the Australian Capital Territory. Rows such as "No usual address" don't.

## The lenses

[`src/lib/council/lenses.ts`](../../src/lib/council/lenses.ts) holds every measure and its groups. Groups have fixed edges, so "20% to 40%" means the same in every council.

| Lens | Measures | Reaches |
| --- | --- | --- |
| Land type | Largest zone, and the share zoned for homes, rural, conservation, parks, and services | NSW, VIC, SA, TAS and ACT |
| People | Age, couples with children, living alone, born overseas, only English at home | Nearly everywhere (2021 Census) |
| Homes | Rented, being paid off, owned outright, flats, rent, homes per km² | Nearly everywhere (2021 Census) |
| Income and work | Household income, unemployment, labour force, degrees, ABS advantage decile | Nearly everywhere (2021 Census) |
| Business land | Zoned for centres and industry, supermarkets, pubs and bars | Zoning in the same five, shops everywhere |
| Overlays | Bushfire, flood, heritage, land under 5 m, height above sea level | Bushfire everywhere but NT. Flood in VIC, and parts of NSW, SA, TAS and ACT |
| Getting to things | Distance to a supermarket, station, secondary school and hospital, GP clinics, parks | Everywhere |
| House prices | Median house price and its change over a year | VIC and metropolitan Adelaide |

This table is for us. The pages don't show it: a lens with nothing to show for a council says so in its own words.

[`hooks.ts`](../../src/lib/council/hooks.ts) writes what each lens says on its tile. It reads the council's own figures, names no suburb, and asks only about what has a reading there.

A suburb without a reading is "No reading". It has its own group, a range filter never keeps it, and an average leaves it out. A suburb that is mapped but has none of something is 0%.

## Where two things overlap

[`overlap.ts`](../../src/lib/council/overlap.ts) cuts any two measures into three levels each, at the same edges as the groups, and puts every suburb in one of the nine squares.

- It opens on a question about the lens, like "Which suburbs with an older population are far from a hospital?" A question shows only where the council has readings for both sides and at least one suburb in the answer. Up to four show.
- Either side can be any measure with a reading here. The largest zone is a name and not an amount, so its shares stand in for it.
- A square counts whole suburbs. "Rented homes and bushfire-prone land" finds suburbs with many rented homes and a lot of bushfire-prone land. It can't say that the rented homes are the ones on that land, and the page says so.
- "Show them on the big map" turns the square into two filters.

## Credits

[`credits.ts`](../../src/lib/council/credits.ts) names the publisher, the dataset and the licence under each part, from the sources the release lists for the suburbs in view. A map that list doesn't know is still named, as the release names it. Add its credit there when a new source joins the release.

## Sums

- People, homes and land are added up, by share.
- "Typical" is the middle suburb by people, so one large suburb counts for more than a small one. Land and overlays are averaged by area.
- "What stands out" only counts people and suburbs. Each one opens the filter that shows its suburbs.
- The spreadsheet holds the suburbs in view with every measure, its gaps left empty and the sources at the end.

Suburb figures describe the suburb. They don't describe any one home, and mapped hazards don't replace a council's own overlays.

## What it can't show yet

| Missing | What would fill it |
| --- | --- |
| Land zoning in QLD, WA and NT | Each state's planning scheme layer |
| Number of businesses and jobs | ABS counts of businesses, and Census place of work |
| How land is used, as against zoned | ABS mesh block categories, or the national land use map |
| Wards | Each electoral commission's ward outlines |
| Flood in QLD, WA and NT, and most of NSW | State or council flood layers with terms that allow it |

## Check it

```sh
node scripts/test-council.mjs
```

It builds an invented release in a temporary directory and checks membership, sharing, groups, filters, sums, overlaps, credits, the spreadsheet and every page. The figures in it are invented and stay in the test.
