# A first neighbourhood for Local brief

**Start with Mooroolbark.** A homeowner should be able to save their place and answer “What changed near my home since I last checked?” A buyer should be able to do the same for every home on a shortlist.

Try [27 Cambridge Road](http://127.0.0.1:3008/brief?place=32db808e-1bd3-454c-a020-8512ee05b6e5). Open the [council’s pavement repairs notice](https://www.yarraranges.vic.gov.au/Our-services/Planning-building-and-development/Council-projects-works/Cambridge-Road-Mooroolbark-Pavement-Reconstruction-Works) to check the section and the proposed dates. A street match alone cannot establish an impact on number 27.

1. Save the property. Open the [Mooroolbark brief](http://127.0.0.1:3008/brief?place=21755) and save the suburb too. Both briefs include the [Place Plan](https://shaping.yarraranges.vic.gov.au/mooroolbark-place-plan). Only the suburb brief includes works on a different street in Mooroolbark.
2. Compare [Cambridge Road in Kilsyth](http://127.0.0.1:3008/brief?place=21354%3ACAMBRIDGE+ROAD). Its [park funding notice](https://shaping.yarraranges.vic.gov.au/pick-my-park/local-park-projects-win-pick-my-park-funding) refers to a bike space. The Mooroolbark pavement works should be absent.
3. Open [Weekly digest](http://127.0.0.1:3008/brief/weekly). Shared stories appear once. Hide council-wide updates to isolate closer matches. Review the crossing question in the suburb forum. Check the source, edit the question and choose whether to publish. If someone already started a thread, join it.
4. Try [Ringwood](http://127.0.0.1:3008/brief?place=22174) in a fresh browser. Save the suburb and open Weekly digest. On the audit date the [Greenwood Avenue path](https://www.maroondah.vic.gov.au/Development/Developing-Maroondah/Maroondah-projects/Greenwood-Avenue-streetscape-enhancements) was useful background. Its question appeared under **From your local brief** with zero new items and no alert.

## Where to start

On 22 December 2026 the installed suburb release (`b7af9162`) had 38,756 distinct registered addresses in 19 localities. Six localities had a street or suburb notice after refreshing the feeds. The [13 individually checked projects](../../src/lib/updates/local-projects.ts) brought the total to 19. These are matches to a locality or a street within it. Never use the address counts as an estimate of affected homes.

**Only two localities had a direct weekly update.** Another six had council-wide news alone. The other 11 had a quiet week. The table shows an example from the full brief alongside the closest *weekly* match from any official source. The weekly update may be about a different subject.

| Locality | Addresses | Example from the brief and original source | Weekly match |
| --- | ---: | --- | --- |
| [Mooroolbark, VIC](http://127.0.0.1:3008/brief?place=21755) | 11,011 | [Cambridge Road pavement repairs](https://www.yarraranges.vic.gov.au/Our-services/Planning-building-and-development/Council-projects-works/Cambridge-Road-Mooroolbark-Pavement-Reconstruction-Works) | Direct |
| [Ringwood, VIC](http://127.0.0.1:3008/brief?place=22174) | 7,134 | [Shared path on Greenwood Avenue in Ringwood](https://www.maroondah.vic.gov.au/Development/Developing-Maroondah/Maroondah-projects/Greenwood-Avenue-streetscape-enhancements) | None |
| [Docklands, VIC](http://127.0.0.1:3008/brief?place=20766) | 4,996 | [Bourke Street building permit](https://data.melbourne.vic.gov.au/explore/dataset/building-permits/table/?refine.council_ref=BP-2026-768&refine.permit_certificate_type=Building+Permit) | Council only |
| [Mitcham, VIC](http://127.0.0.1:3008/brief?place=21706) | 2,725 | [Proposed laneway discontinuance and sale at Burnett Street](https://www.whitehorse.vic.gov.au/news-and-media/public-notice-proposed-laneway-discontinuance-and-sale-burnett-street-mitcham) | None |
| [Croydon, VIC](http://127.0.0.1:3008/brief?place=20682) | 2,628 | [Main Street works in Croydon](https://yoursay.maroondah.vic.gov.au/croydon-main-street-revitalisation) | None |
| [Southbank, VIC](http://127.0.0.1:3008/brief?place=22315) | 2,524 | [Southbank Boulevard final inspection](https://data.melbourne.vic.gov.au/explore/dataset/building-permits/table/?refine.council_ref=BP-2026-234&refine.permit_certificate_type=Certificate+of+Final+Inspection) | Council only |
| [Ringwood North, VIC](http://127.0.0.1:3008/brief?place=22176) | 2,189 | [Glenvale Road design](https://www.maroondah.vic.gov.au/Development/Developing-Maroondah/Maroondah-projects/Glenvale-Road-reconstruction-and-upgrade) | None |
| [Wantirna, VIC](http://127.0.0.1:3008/brief?place=22685) | 1,362 | [Wantirna precinct in the planning review (PDF, p. 24)](https://www.knox.vic.gov.au/sites/default/files/2026-10/2026-10-26-AgendaMeetingofCouncil.pdf#page=24) | Council only |
| [Pyrmont, NSW](http://127.0.0.1:3008/brief?place=13297) | 1,158 | [Contract awarded for Pyrmont metro station](https://www.nsw.gov.au/ministerial-releases/pyrmont-metro-contract-awarded) | None |
| [Vermont, VIC](http://127.0.0.1:3008/brief?place=22627) | 951 | [New learning building for Vermont Primary School](https://www.schoolbuildings.vic.gov.au/vermont-primary-school) | None |
| [Ultimo, NSW](http://127.0.0.1:3008/brief?place=14024) | 836 | [Bay Street depot renewal in Ultimo](https://www.cityofsydney.nsw.gov.au/building-facility-upgrades/renewing-bay-street-depot-ultimo) | None |
| [Donvale, VIC](http://127.0.0.1:3008/brief?place=20774) | 480 | [Playground renewal at Daniel Reserve in Donvale](https://yoursay.manningham.vic.gov.au/daniel-reserve-playspace-upgrade) | None |
| [Melbourne, VIC](http://127.0.0.1:3008/brief?place=21640) | 476 | [Flinders Street building permit](https://data.melbourne.vic.gov.au/explore/dataset/building-permits/table/?refine.council_ref=BP-2026-860&refine.permit_certificate_type=Building+Permit) | Direct |
| [Vermont South, VIC](http://127.0.0.1:3008/brief?place=22628) | 136 | [Funding for the Terrara Park play space in Vermont South](https://www.whitehorse.vic.gov.au/news-and-media/our-parks-were-picked) | None |
| [Kilsyth, VIC](http://127.0.0.1:3008/brief?place=21354) | 117 | [Funding for a bike space on Cambridge Road](https://shaping.yarraranges.vic.gov.au/pick-my-park/local-park-projects-win-pick-my-park-funding) | Council only |
| [Heathmont, VIC](http://127.0.0.1:3008/brief?place=21165) | 23 | [New footpath proposed for Milton Street and Pleasant Drive](https://www.maroondah.vic.gov.au/Development/Developing-Maroondah/Maroondah-projects/Milton-Street-and-Pleasant-Drive-footpath-works) | None |
| [Chippendale, NSW](http://127.0.0.1:3008/brief?place=10906) | 5 | [Proposed late-night trading areas](https://www.cityofsydney.nsw.gov.au/policy-planning-changes/your-say-planned-special-entertainment-precincts) | None |
| [West Melbourne, VIC](http://127.0.0.1:3008/brief?place=22757) | 4 | [Hawke Street greening in West Melbourne](https://participate.melbourne.vic.gov.au/hawke-street-greening) | Council only |
| [Balmain East, NSW](http://127.0.0.1:3008/brief?place=10166) | 1 | [Route 444 between Balmain East Wharf and Leichhardt](https://www.nsw.gov.au/ministerial-releases/new-bus-route-from-balmain-east-to-leichhardt) | Council only |

Check the boundary on [Glenvale Road in Ringwood North](http://127.0.0.1:3008/brief?place=22176%3AGLENVALE+ROAD) and [the same road in Donvale](http://127.0.0.1:3008/brief?place=20774%3AGLENVALE+ROAD). Only the first should have the reconstruction notice. Also check Vermont against Vermont South. The school and park are different projects.

## Check coverage

Run `task brief -- coverage --registered` to reproduce the register totals and list the matching localities. Use `task brief -- coverage 21755 21354` for the Cambridge Road pair, or `task brief -- coverage` for all localities. Each run reads the installed data, checks the scope of each item, rejects duplicate weekly links and omits community activity from the counts.

| Across Australia on 22 December 2026 | Localities |
| --- | ---: |
| Localities with a housing figure at any available level | 15,329 |
| At least one notice in the brief, including broader coverage | 14,977 |
| A notice specific to the suburb or a street within it | 184 |
| Housing figures alone | 352 |
| At least one weekly notice, including council coverage | 8,256 |
| A weekly notice specific to the suburb or a street within it | 37 |

There were 453 distinct weekly links. A council-wide story can appear in many localities. A headline that mentions a suburb without a reliable location match stays council-wide. These are selected highlights as of the audit, and will change as records arrive, expire or are corrected.

The local archive held 21,005 records and 17,523 distinct links from 192 source collections. Ten collections require manual review. [State Revenue Office Victoria](https://www.sro.vic.gov.au/news) returned HTTP 403 on the refresh. Its older records remained in the archive and could not trigger a weekly alert.

## What to learn in the first month

1. **Can people tell what applies to them?** Ask participants to identify the affected stretch of road and the geography of the housing figures using the original sources. Check whether they can distinguish a suggested question from a neighbour’s published reply.
2. **Is there a reason to return?** With an opt-in group, measure the share of people who save a place, return on a later day and open a new or revised item within 30 days. Record separately how many received no change at all. A lack of new material calls for better sourcing.
3. **Does the forum help?** Start with one public works question a resident can answer firsthand. Count replies from other members separately from the author’s labelled personas. Keep permit records out of generated conversations.

## Invite a real reply

Open the Cambridge Road question from the Mooroolbark brief. Check the current council notice, then use **Start discussion** to edit the post. If a thread already exists, use **Join discussion**. Keep the public conversation at suburb level and use **Copy link** on the published thread. A link to a private shortlist or a local preview will not help a neighbour access it.

An invitation for people who use the road could read as follows.

> Where do you cross Cambridge Road on foot? If you use the stretch between Durham Road and Swansea Road, which crossing works best for you, and what would make the trip easier during repairs? A nearby intersection is enough. Please leave out home addresses and personal details.

If the first reply mentions a particular crossing, ask what makes it work at that spot. Check any claims about construction dates against the council page. Do not use a writing persona to simulate a second resident.

## Run the opt-in test

Save a place with a complete review, open **Weekly digest**, expand **30-day pilot** and select **Join on this device**. A place saved from somewhere else can get its first review through **Mark reviewed** on its brief. Alerts and participation are independent choices. [Weekly alerts](updates.md#read-the-weekly-digest) use the archive when you return. You can also import a generic reminder into your own calendar.

Day zero is the day of consent. On Sydney calendar days 1 through 30, Local brief or Weekly digest can record a return to a place reviewed on an earlier day. The browser stores the start day and the furthest step reached. An incomplete place check cannot establish a return for that place. A changed item must be in the displayed selection. A deadline on an unchanged weekly item does not count as a change. A link click records an opening. It cannot tell us how much someone read.

After day 30, choose **Download my result**. Each participant can decide whether to share the file. It has a study version and four yes/no fields. It contains no address, name, identifier, date, URL, post text or event history. **Leave pilot and erase result** removes the local pilot record. Previously downloaded files remain with the person who saved them.

With one volunteered file per participant, run `task brief -- pilot results/*.json` locally. The denominator is completed files supplied, excluding trials still running. The numerator is people who returned and opened a changed item. The report separates people who never returned, returned without a change, saw a change but did not open it, and opened a change. A missing file is unknown. A voluntarily supplied sample cannot establish site-wide retention. Exports are anonymous, so two copies of a result under different filenames cannot be distinguished from two identical answers.
