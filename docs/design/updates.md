# Location updates

[Open Mooroolbark](http://127.0.0.1:3008/community?view=updates&place=21755). Choose **Updates** beside a suburb, street or property, or switch from **Discussions** in Community. Select a headline to visit the publisher. **Details** shows the link, dates, location evidence and earlier versions. **Discuss** opens an editable post. On eligible records **Draft Q&A** offers a question and a short exchange in [fictional voices](community.md#write-a-qa-with-personas). A member reviews the text and chooses whether to publish.

## Check a local brief

Open [27 Cambridge Road](http://127.0.0.1:3008/brief?place=32db808e-1bd3-454c-a020-8512ee05b6e5) or search for a suburb, postcode, street or registered address in [Local brief](http://127.0.0.1:3008/brief). Select a result when several places share a name. A link to a brief always opens that place. With no place in the URL the brief starts at the most recently saved place or a labelled example.

- Look at the location above each headline. A road project may affect only one stretch of the road. The brief shows up to three recent notices, starting with the closest geographic match. Among council notices it prioritises upcoming deadlines, headlines naming the suburb, and housing and infrastructure news. A mention never changes the geographic scope. Where local coverage is missing, the brief labels any wider updates separately. **All updates** opens the full feed.
- Suburb figures come from the installed release. Approvals and rent cover the named council area. A suburb can overlap multiple councils. When local figures are unavailable, approvals may cover the entire state or territory. **Sources and dates** shows attribution and when each feed was checked. **Reload local brief** reads the installed archive. It doesn't contact the publishers to refresh it.
- A suggested question goes to the suburb’s **Topics** page for review. If a public thread already leads with that source, **Join discussion** opens it. Nothing is posted automatically. A discussion at a specific address stays out of other properties’ briefs. The other-member count excludes the author and all labelled personas.
- **Save** records the current highlights when both notices and discussions are available. On a return visit, look for **New** and **Updated**. Open **See the version you reviewed** to check an earlier source, then **Mark reviewed** to accept the current highlights. An item may stop appearing because it aged out or a more relevant one took its place. A failed load leaves your previous review intact.

Saved places and reviews stay in local storage for this browser and site. The brief requests one public place at a time. It sends no review history, starts no subscription and sends no email. Removing a saved place or clearing site data forgets its review. Community **Following** is separate and belongs to your account.

## Read the weekly digest

Open [Weekly digest](http://127.0.0.1:3008/brief/weekly) from Local brief or Saved. A place must be saved in this browser on this site. A first visit offers search and a Mooroolbark example. The digest checks the archive for each saved place. It never sends an array of saved places, cookies, the referring page, alert preferences or a record of what you read. A request still identifies the single place being checked.

- **Local notices**, **Housing** and **Discussions** filter the list. Use **Show council-wide updates** to hide or restore broad notices for this visit. The same link appears once across saved places. A shared council item can offer a choice of suburb forums.
- The period covers today and the six preceding calendar days in Sydney. It includes new releases, first sightings in undated automatic feeds and material corrections. A confirmed closing date today or in the following six days also qualifies. An undated manual project stays out of the digest on first import. Old back issues, a new review date, an attribution change, a location correction or a feed moving a date alone do not warrant a revision alert. A permit’s issue date stays labelled **Issued**.
- Council-wide headlines are selected for relevance to homes, services, public places, planning and transport. **All updates** still includes the wider archive. A project tagged with a single locality by a council must also match exactly one locality within its service area. Multiple names, ambiguous matches and bad location data stay at council level. An explicit suburb in a headline remains a mention. Check the original for the exact site.
- Automatic feeds need a successful check in the last 24 hours. Manually selected items need an operator review in the last seven Sydney calendar days, or a substantive edit in the last seven days for older records without a review date. A failed check holds back the notice. A quiet digest, a pending source check and an unavailable archive have different messages. **Check again** retries the installed archive. Operators can run `task updates -- refresh --due` to contact publishers.
- A discussion qualifies through a new member post or a reply from another member writing as themselves. An author’s own replies, persona-only exchanges and hidden or deleted contributions do not generate member-reply alerts. Existing threads keep the author and any persona attribution.

**Set up alerts** is optional. Select a weekday and topics, then choose **Turn on alerts**. On or after that weekday, a visit to the homepage, Community, Local brief or another page with the shared navigation shows a link when there are matching items. **Mark digest read** dismisses that week’s alert. Each saved brief still has its own **Mark reviewed** control. **Edit alerts** lets you change the filters or turn off alerts, even if all saved places have since been removed.

For a reminder outside the app, download and import the optional calendar file. It creates a generic weekly event at 9 am local time with a link to this site's digest. It contains no saved places. A calendar cannot check the archive, so this reminder also fires in quiet weeks. Remove the event in the calendar to stop it. The site sends no email or push notifications.

In a quiet week, **From your local brief** can offer one recently checked project and a link to the matching suburb discussion or draft question. This background item never adds to the weekly count, triggers a reminder or counts as a change in the pilot. It disappears if its review expires, the archive check fails or either Local notices or Discussions is turned off.

The [Mooroolbark pilot](local-brief-pilot.md) explains how to check coverage and voluntarily measure return visits without uploading browsing history.

## Read the feed

- **All levels** includes the selected place, its descendants, and broader areas that contain it. **Closest first** puts local items ahead of wider notices. **Latest first** orders by date. Australia opens in date order.
- Choose **This suburb only** for direct items, **Within this area** to include streets and properties, or a specific level for one slice of the feed. Level counts can overlap when a notice names multiple places. A link appears once per result set.
- Use **Sources** to inspect the feeds and filter by one publisher or relay. Search includes titles, summaries, references, publishers and location labels. A zero count means no matching records have been collected.
- **Following → Updates** combines the current account’s saved places. Choose a specific place to start a discussion. Following does not send email or share the saved list with publishers.
- **First seen** is the archive date when the source has no publication date. Issue, registration, publication, update, commencement and closing dates are separate. Check the original instrument for the provisions that apply to your case. A proposal can still change.

### From a source to a thread

Open [Topics](http://127.0.0.1:3008/community?view=topics&place=21755) to browse questions based on saved records. For example, [Kilsyth housing](http://127.0.0.1:3008/community?view=topics&place=21354&topic=Housing) can show two sets of approvals or rents, one for each council. Each figure covers its own council area. Do not add them together as a suburb count.

The app selects records for the place and its broader areas, favouring closer matches. A suburb can also use street notices. A national question never takes a street or property item as its lead. Rules match the subject, publication age and any known closing date. Browsing uses saved records only. The [optional local writer](community.md#optional-local-ai) runs only when explicitly started and receives a draft only when the editor chooses an AI action. The [community guide](community.md#start-a-discussion-from-local-news-or-data) covers editing, attached sources, replies and duplicate discussions.

The suggestions exclude future dates, expired consultations with known deadlines and withdrawn URLs. Headlines that flag alerts, warnings or boil water notices stay readable without a suggested Q&A. An earlier notice and an all-clear can both appear in the archive. A project marked as closed, upcoming or awaiting date confirmation stays in Updates and is excluded from Topics. Check the publisher for dates when none are listed. Road and lane closures, changes to opening hours, online service disruptions and bin collection delays in the council and ACT directorate feeds can prompt a discussion for up to seven days. Check the publisher for current traffic conditions. Consultations without a deadline age out after 45 days. Most other items age out after 120 days, with shorter windows for building approvals and the cash rate and longer windows for legislation and population estimates. Earlier records stay searchable under **Updates**.

### How matching works

The engine reuses Community’s location identities from the [installed suburb release](suburb-intelligence.md). Scopes accept `AU`, state or territory codes such as `VIC`, five-digit ABS locality codes such as `21755`, streets such as `21755:CAMBRIDGE ROAD` and registered address identifiers. A verified peer resolves to the same property. Units keep separate identities. Use `LGA:27450` for the Yarra Ranges council area.

The [Cambridge Road project](https://www.yarraranges.vic.gov.au/Our-services/Planning-building-and-development/Council-projects-works/Cambridge-Road-Mooroolbark-Pavement-Reconstruction-Works) names Mooroolbark and Montrose. Its reviewed scopes are the [Mooroolbark street](http://127.0.0.1:3008/community?view=updates&place=21755%3ACAMBRIDGE+ROAD) and [Montrose](http://127.0.0.1:3008/community?view=updates&place=21736), where the installed register lacks street records. The notice also appears as street context at [27 Cambridge Road](http://127.0.0.1:3008/community?view=updates&place=32db808e-1bd3-454c-a020-8512ee05b6e5). The similarly named [street in Kilsyth](http://127.0.0.1:3008/community?view=updates&place=21354%3ACAMBRIDGE+ROAD) has a different locality code and receives no such match.

Councils overlap the geographic tree. [Kilsyth](http://127.0.0.1:3008/community?view=updates&place=21354) spans two councils. Use the **Council areas** options to select one. Matches come from suburb boundaries. Verify which council covers a specific property.

The council RSS importer checks the publisher and website against a single jurisdiction. It skips conflicting attributions and unsafe links. A headline can narrow a notice to one suburb when it starts with the suburb name followed by “residents”, ends in “in” or “at” followed by the name, or puts the name after a comma, colon or spaced dash. The name must identify one locality in that council area. For example, [Brisbane’s lane closure](https://www.brisbane.qld.gov.au/about-council/news-and-community-updates/community-service-announcements/december-2026/lane-closure---bowen-hills) names Bowen Hills after a comma. These entries say **Suburb mentioned**. Ambiguous lists stay at council level. A headline alone never creates a street or property match.

### Check older council headlines

After a change to headline matching, refresh the feeds, then run `task updates -- rematch-councils`. The second command works offline. It checks older notices that may have dropped out of a rolling feed. For instance, the Queensland and Brisbane feeds both carried the same Spring Hill road closure. If just one copy changes from council to suburb, other Brisbane suburbs still see the old copy.

This check is limited to dated, council-wide Council News Wire entries from the current feed configuration and locality release. It checks the publisher, council and headline again before narrowing the location. It keeps the item ID, first-seen time, original dates and history. The source’s last successful fetch, any errors and its cache headers stay unchanged. Running it again with identical input makes no revisions.

## Run an import

Use the repository’s Node and pnpm versions, `pnpm install --frozen-lockfile` and an installed suburb release. The default import reads public feeds and selected local metadata. Run from the repository root.

```sh
task updates -- refresh
task updates -- status
task updates -- refresh --due
task updates -- refresh --source federal-register
```

The first command checks the configured sources. **Refresh updates** in the browser reloads the saved records. The web app never requests remote feeds. There is no background job.

Use `--due` for repeat runs. After a successful import it skips state and territory council feeds and the Yarra Ranges and Maroondah council feeds for 30 minutes. Regional and supplemental council feeds and other built-in remote sources wait six hours. Custom feeds wait one hour. Local collections can be replayed at any time. Consumer Affairs Victoria is only requested from 03:00 to 08:45 UTC, including on a forced refresh. An outside-hours skip keeps the existing records. Sources more than a day behind are flagged.

Run `task updates -- refresh --source abs-approvals` or `task updates -- refresh --source vic-rents` for a single release. The source IDs and refresh results are available through `task updates -- status`.

### Included sources

| Publisher or relay | What the importer reads |
| --- | --- |
| [Council News Wire](https://councilnewswire.au/rss/) | Eight state and territory feeds, 74 [regional feeds](../../scripts/updates/regions.json), Yarra Ranges, Maroondah and 67 [other council feeds](../../scripts/updates/council-feeds.json). Headlines link to the original publisher. A story may arrive through several feeds. |
| [Shaping Yarra Ranges](https://shaping.yarraranges.vic.gov.au/consultations) and [roads](https://shaping.yarraranges.vic.gov.au/roads), [Maroondah](https://yoursay.maroondah.vic.gov.au/), [Knox](https://haveyoursay.knox.vic.gov.au/), [Melbourne](https://participate.melbourne.vic.gov.au/) | Public project listings. If a closing day and month lack a year, the importer looks for the same date on the project page or in the feedback form on that council’s site. It leaves the date unconfirmed when years conflict. |
| [The Conversation Australia](https://theconversation.com/au/business) | Selected business, [housing](https://theconversation.com/topics/housing-376) and [environment](https://theconversation.com/au/environment) headlines with original bylines. |
| [Australian Building Codes Board](https://www.abcb.gov.au/news), [Infrastructure ministers](https://minister.infrastructure.gov.au/), [Consumer Affairs Victoria](https://www.consumer.vic.gov.au/latest-news) | Building standards, national infrastructure announcements and rental or property market releases. |
| [NSW Government](https://www.nsw.gov.au/ministerial-releases), [Queensland Government](https://statements.qld.gov.au/), [ACT Government](https://www.cmtedd.act.gov.au/open_government/inform/act_government_media_releases/all_media_release_rss_feeds) | Selected ministerial and ACT directorate announcements about housing, infrastructure, transport and the environment. For Queensland consultations, the importer checks the matching statement for a single explicit closing date. Missing or conflicting dates leave the notice in Updates until confirmed. The closing date for Queensland statements follows the Brisbane calendar. For example, [the dual name consultation](https://statements.qld.gov.au/statements/106643) lists 21 January 2027. Check the original for precise times. |
| [Federal Register of Legislation](https://www.legislation.gov.au/help-and-resources/using-the-legislation-register/data-share-and-reuse) | Selected housing, building and environment titles among the newest 500 registrations. Distinct register IDs preserve different versions. |
| [WA Legislation](https://www.legislation.wa.gov.au/legislation/statutes.nsf/feeds.html) | Selected housing, land and planning Acts from the Acts as passed feed. |
| [ABS](https://www.abs.gov.au/media-centre/media-releases), [Reserve Bank](https://www.rba.gov.au/media-releases/), [National Housing Supply and Affordability Council](https://nhsac.gov.au/news) | Selected market releases, monetary policy decisions and national housing news. |
| [State Revenue Office Victoria](https://www.sro.vic.gov.au/news), [NSW Planning](https://www.planning.nsw.gov.au/news) | Selected property-related releases, planning information and consultations. |
| [City of Melbourne building permits](https://data.melbourne.vic.gov.au/explore/dataset/building-permits/api/) | Latest 100 rows. Excludes future dates and unresolved locality or postcode matches. Groups repeated references by certificate type. A building with multiple units stays at street level unless one unit can be confirmed. |
| [Planning Victoria](https://www.planning.vic.gov.au/guides-and-resources/legislation-regulation-and-fees/updating-the-planning-and-environment-act), [Yarra Ranges Council](https://www.yarraranges.vic.gov.au/Our-services/Planning-building-and-development/Council-projects-works) | Two manually reviewed link collections in `scripts/updates/`. Refreshing these reimports the local metadata. Review the linked pages before changing dates or scopes. |
| [Pilot locations and sources](local-brief-pilot.md#where-to-start) | Six councils, the Victorian School Building Authority and NSW Government. The [project list](../../src/lib/updates/local-projects.ts) keeps each question separate from the official notice. Only the notice enters the archive. |

This is a growing archive. A feed may have a short window, change format, omit a date or cover only some councils. Refresh before items leave that window. Do not assume complete legal or geographic coverage. The archive stores public metadata and links. Article bodies, images, permit descriptions and applicant names are excluded from the import fields. Check source terms and attribution before adding or republishing material.

### Government data

Choose [Government data](http://127.0.0.1:3008/community?view=updates&place=21755&kind=data). Each headline names the geographic area and period. The date above it identifies the release or update. Published figures can describe an earlier month, quarter or year.

| Source ID | Measure and coverage |
| --- | --- |
| `abs-approvals` | [Building approvals](https://www.abs.gov.au/statistics/industry/building-and-construction/building-approvals-australia/latest-release) by council area, state or territory and Australia. Monthly approvals can lapse before construction. |
| `abs-regional`, `abs-population` | Annual [council population estimates](https://www.abs.gov.au/statistics/people/population/regional-population/latest-release) and quarterly [state and national estimates](https://www.abs.gov.au/statistics/people/population/national-state-and-territory-population/latest-release). |
| `abs-prices` | Quarterly [mean dwelling prices](https://www.abs.gov.au/statistics/economy/price-indexes-and-inflation/total-value-dwellings/latest-release) for the entire residential stock by state or territory and Australia. |
| `abs-completions` | Quarterly [completed dwelling units](https://www.abs.gov.au/statistics/industry/building-and-construction/building-activity-australia/latest-release) across all sectors by state or territory and Australia, original series. |
| `abs-buyers` | Quarterly [first home buyer loan commitments](https://www.abs.gov.au/statistics/economy/finance/lending-indicators/latest-release) for owner-occupiers, excluding refinancing, by state or territory and Australia, original series. |
| `vic-rents` | [Homes Victoria](https://discover.data.vic.gov.au/dataset/rental-report-quarterly-quarterly-median-rents-by-lga) quarterly median weekly rents for new lettings by council area. The source link downloads the Excel workbook. Look up the referenced cell on **All properties**. |
| `cash-rate` | The [RBA cash rate target](https://www.rba.gov.au/statistics/cash-rate/), its effective date and the prior decision. Earlier observed versions remain under **Details**. |

The importer checks the ABS release page against the matching Data API series and validates dimensions, units, period and geography. Each ABS observation links to its selection in ABS Data Explorer. The Homes Victoria importer checks the DataVic listing and the latest workbook. It accepts one checked redirect from the department’s download alias to its own Excel file. Missing and suppressed values are omitted. Zero counts are preserved where reported. A failed or mismatched release leaves the last successful records in place.

## Add a source

Use an operator-controlled file. Only include information that can be made public. To check a file in isolation, set `ADDR_UPDATES_DIR` to a fresh private directory before running the command. The app and importer must use the same directory to share results.

### Reviewed records

Use `reviewedOn` for the Sydney date an operator checked the linked page. Only a manual source can set it. Leave publication and update dates blank if the publisher gives neither. Replaying a file does not renew the check. Edits on the first day a reviewed project enters the archive keep its original publisher date for weekly selection. A material change on a later day can appear as a revision. Confirm the location, project stage, dates and public access before updating a record.

Works and planning notices up to 400 days old can appear in a brief for 30 days after review. Transport changes can appear for 45 days after their start, within the ordinary 120-day window. A prepared pilot question requires a current seven-day review, the matching publisher, location, link and copy. Editing the question cannot change an archived notice. If a project changes, check the draft when updating the notice.

A local file can contain one source and a list of items. The example below uses reserved example links and illustrates the schema. Replace them with the real source and item URLs before importing.

```json
{
  "source": {
    "id": "district-projects",
    "name": "Example project office",
    "url": "https://example.org/projects",
    "places": ["LGA:27450"],
    "category": "works"
  },
  "items": [
    {
      "id": "project-42",
      "url": "https://example.org/projects/42",
      "title": "Feedback on a proposed crossing",
      "summary": "The project office is collecting feedback on two crossing locations.",
      "category": "consultation",
      "stage": "proposal",
      "places": ["21755:CAMBRIDGE ROAD"],
      "publishedOn": "2026-11-18",
      "closesOn": "2027-01-15"
    }
  ]
}
```

```sh
task updates -- import items.json
```

Keep the same source and item IDs when editing a record. Omit the item ID to use its cleaned URL. A source ID uses lowercase letters, digits and hyphens. Use a distinct ID for each feed. Items inherit their source’s category and places by default. A narrower item must be inside a declared source area. A notice can have up to 32 explicit targets.

| Field | Values |
| --- | --- |
| `category` | `news`, `data`, `council`, `legislation`, `planning`, `works`, `consultation`, `market`, `transport`, `environment` |
| `stage`, optional | `proposal`, `registered`, `compilation`, `enacted`, `withdrawn`, `closed`, `upcoming`, `unconfirmed` |
| Calendar dates, optional | `publishedOn`, `registeredOn`, `issuedOn`, `updatedOn`, `effectiveOn` and `closesOn` in `YYYY-MM-DD` format |
| `summary`, optional | A plain-text description of up to 600 characters that you have permission to publish. RSS and HTML imports omit article descriptions. |
| `observation`, optional | A single-area `data` record can include a measure, period, nonnegative integer value and an optional earlier period and value. Measures are `approvals`, `population`, `meanPrice`, `weeklyRent`, `completions` and `firstBuyerLoans`. Monetary values are in Australian dollars. |
| Attribution, optional | `credit` on the source, `reference` and `publisher` on a record |

For example, an October observation can use `{"measure":"approvals","period":"2026-10","value":38,"previous":{"period":"2026-09","value":25}}`. Quarterly and annual periods use `2026-Q2` and `2025`.

Use `withdrawn` for an explicit withdrawal and keep the original identifier. A withdrawal in one source blocks new attachments of that URL through other feeds. Absence from a rolling feed leaves the archived link in place. A proposal cannot have a confirmed effective date.

### RSS, Atom and JSON

Pass a local array of trusted public HTTPS sources. This replaces the source list for that invocation only. Remote JSON contains an `items` array in the format above. RSS and Atom entries inherit their configured area and category. Use one feed per coverage area when the feed has no item-level geography.

```json
[
  {
    "id": "example-council",
    "name": "Example council",
    "url": "https://example.org/news",
    "feed": "https://example.org/news.xml",
    "format": "rss",
    "places": ["LGA:27450"],
    "category": "council"
  }
]
```

```sh
task updates -- refresh --sources feeds.json
task updates -- refresh --sources feeds.json --source example-council --due
```

Use direct feed URLs without credentials, redirects or access tokens. Supported formats are `rss`, `atom` and `json`. Fetches use a 20-second timeout, a 4 MiB limit and conditional HTTP requests where supported. There is no network import, source registration or metadata mutation endpoint in the web process.

## Storage and recovery

`data/updates/updates.sqlite` is a local SQLite archive separate from community, property and Fieldwork data. Keep it on persistent storage with SQLite locking and WAL support. The app opens a read-only snapshot for each request. Use SQLite’s online backup facility for live backups.

Each source commits independently after validation. A failed fetch or rejected batch records a failure, preserves the last successful records and leaves other sources free to refresh. Check `task updates -- status`, fix the feed or parser, then rerun that source. A nonzero process exit means at least one source failed. The public API exposes status without error bodies or machine paths.

A material correction creates a revision and replaces the indexed locations in one transaction. Stable input adds no revision. Identities are source-specific. Duplicate links across publishers collapse before pagination. The API exposes the latest 50 versions per item, including the current one. Records store their location paths at import time. Review retired or reassigned identities before changing geographic releases.

## Read and verify

- [Public feed](http://127.0.0.1:3008/api/updates?place=21755) accepts `place`, `q`, `kind`, `source`, `scope`, `sort` and `offset`. Pages contain up to 12 records. Sort by `local` or `latest`. Scope accepts `all`, `here`, `within`, `country`, `state`, `council`, `suburb`, `street`, `property` or a specific council key such as `LGA:27450`.
- `GET /api/updates?history=ID` returns the versions of a public record. Use the ID from the feed.
- `GET /api/community?view=topics&place=21755` returns suggested questions, sources, partial council matches, freshness and links to existing discussions at this exact place. The **Topics** tab filters this list by subject in the browser.
- `GET /api/community?place=21755&starters=1` adds up to four unpublished suggestions on the first unfiltered page. It skips sources with existing discussions in that place.
- `GET /api/community?view=updates&place=21755` adds discussion links and a list of update IDs eligible for Q&A drafts. A signed-in `post` command to `POST /api/community` can include `sources` with one to three `{id, revision}` objects. The server resolves the original title, URL, location and figures. A modified, mismatched or withdrawn source returns 409. A competing discussion about the same lead item or URL in the same place returns 409 with its thread ID.
- `GET /api/community?view=updates&following=1` requires a signed-in community session. It derives followed places from that account.
- `task test:updates` runs offline with a synthetic register and disposable accounts. `task test` includes it.
- After `pnpm build`, run `task verify:community` with the local suburb release installed. It runs an isolated Chrome journey for reading, filtering, failed imports, revision history, following and posting a source-linked discussion.
