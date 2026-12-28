# Homes for sale

`/homes` lists homes in the order of the sun they get at the hour you choose. `/homes/<id>` shows one of them: its
day in the sun, its ground, and what its ad says beside what addr has measured. The same homes appear on the map, on
suburb pages and in property reports.

addr has no listings of its own. **You supply a file, from a source that lets addr show it.** With no file, `/homes`
says there are none yet and nothing else on the site links to it. Don't copy homes from another site without its
permission, and don't put made-up homes in a running copy: a sample looks just like a real one.

## Install a file

1. Save the file as `data/listings/homes.json`. Set `ADDR_LISTINGS_FILE` to keep it elsewhere. Git ignores `data/`.
2. Put the photos in a `photos` folder beside it.
3. Run `task homes:check`. It says how many homes would show, and what is wrong with any that wouldn't.

addr reads the file again whenever it changes, so there is nothing to restart. Take the file away and the homes go.

## The file

```json
{
  "format": 1,
  "source": {
    "name": "<who supplies the listings>",
    "licence": "<the words they ask you to show>",
    "link": "<https address, optional>",
    "mayShow": true,
    "asOf": "<YYYY-MM-DD>",
    "showUntil": "<YYYY-MM-DD>"
  },
  "homes": []
}
```

`mayShow` is your word that the source lets addr show its homes in public. Without it, nothing in the file is used.
After `showUntil` every home comes down until there is a newer file.

| A home's field | What goes in it |
| --- | --- |
| `id` | Small letters, numbers and dashes. It becomes the page's address, so keep it the same from file to file |
| `street`, `suburb`, `state`, `postcode` | The address as text. `state` is short, like `VIC` |
| `property` | Optional. addr's own record for this address: the last part of its report's link |
| `kind` | A few words, like the source's own type and style |
| `price` | The price as the seller words it |
| `low`, `high` | Optional numbers in dollars, for the price order. Homes without them go last |
| `beds`, `baths`, `cars`, `landM2` | Optional numbers. Leave out what isn't known. Don't write 0 for it |
| `status` | `for-sale` or `under-offer`. Leave sold homes out of the file |
| `text` | Optional. The ad's own words |
| `photos` | A list of `file` and `alt`. `file` is a name in the `photos` folder |
| `opens` | A list of `date`, `from` and `to`, in the home's own local time. Past ones drop off by themselves |
| `agent` | `name`, and an optional https `link` where people can ask about the home |
| `until` | Optional. The last day to show this home |

One bad home is left out and the rest still show. A home with the same `id` as an earlier one is left out too.

## What addr adds

Only a home with a `property` gets addr's readings, a place on the map and links to its report. addr checks that the
postcode, the street name and every number match that record first. If they don't, the home still shows, without them.

- **Sun** is the share of the block's open ground in direct sun, from 6 am to 8 pm on 15 January and 15 July. It uses
  the [same model](../../src/lib/scenarios/simulate.ts) as Sun and shade, with trees counted and no cloud. Each home
  is worked out once and kept for ten minutes, or until the file or a property register changes. Corrections accepted in
  Fieldwork count here, as they do in the report.
- **Land, slope, trees and flood planning controls** come from the same records as the property report.
- **What the ad says, checked** looks for a few phrases about sun, level land, trees and flooding, and compares
  `landM2` with the mapped outline. [The rules](../../src/lib/homes/claims.ts) are short. A phrase that addr can't
  measure stays in the ad. No reading ever agrees that a home won't flood.

Nothing is sent when someone asks about a home. The button opens the agent's own link.

`node scripts/test-homes.mjs` tests all of this with homes that exist only inside the test.
