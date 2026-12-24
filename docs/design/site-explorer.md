# Explore a property or a drawn area

Open [Site explorer](http://localhost:3008/explore?view=sites) with the Mooroolbark district installed. Start with a search, pick an outline, or choose a worked address in **Examples**. Use **Open property** for imagery and 3D Studio. **Map** opens the navigation map at the same address. Choose [Site design](site-design.md) to inspect service crossings, move a proposed footprint, test a rain event and compare shade.

## Screen a development site

From [Mooroolbark](http://127.0.0.1:3008/suburbs/vic/mooroolbark#properties), choose a street and **Screen development sites**. Open **Filters → Land, buildings and adjoining sites**. Combine dimensions and slope with a zone, a separate control, heritage, a corner candidate or the area of a pair. A measurement must be present to pass a numeric filter. Choose **Save search** in the results to keep the applied filters in this browser.

Open **Development screen** on a result for frontage, equivalent depth, area outside the existing footprint and the shared edge for each adjoining site. Follow **Site design** to sketch a footprint. **Project feasibility** uses the footprint and your own storeys, dwelling count and cost assumptions. A warning identifies any area outside the selected envelope. Budget inputs stay in the browser and are excluded from shared links and site reports. See [the 27 Cambridge Road worked check](suburb-intelligence.md#reference-checks).

## Check one address

1. [50 Kipling Avenue](http://localhost:3008/explore?view=sites&site=vicmap-addr-50998375&focus=site&clips=1) has an 873.3 m² lot. The planning control covers 215.9 m² and misses the supported building footprint. The roof outline may extend beyond that footprint. With the [optional local study](#optional-local-study) installed, the panel adds the study area, the area both layers share and their combined area.
2. [7 Hyde Park Walk](http://localhost:3008/explore?view=sites&site=vicmap-addr-50999134&focus=site&clips=1) has 302.7 m² under a planning control. With the local study, compare the source, study and acceptance dates before drawing conclusions.
3. At [89 Brice Avenue](http://localhost:3008/explore?view=sites&site=vicmap-addr-172866768&focus=site&clips=1), turn on **Unconfirmed**. Keep this outline separate from supported building measurements. At [29 Cambridge Road](http://localhost:3008/explore?view=sites&site=vicmap-addr-201930573&focus=site), use the overlapping outlines list to inspect another site at the same location.

The flood comparison requires both sources. In the standard release only the planning map is available. An absent study, missing building or incomplete coverage is unknown. A measured zero means that the checked shapes did not overlap in this snapshot. None of these results establishes flood safety, level, depth, compliance or insurance eligibility. The **Water scenario** explores a hypothetical connected surface on interpolated bare ground. Its relative height has no assigned probability.

With local utility coverage, select **Drainage map** on the **Flood maps** tab. [Compare the pin with all catchments on the site](site-design.md#compare-catchments-across-a-site) and inspect nearby water features. The catchment outlines are independent of the flood study and planning controls.

## Describe a selection

Open [Filters](http://127.0.0.1:3008/explore?view=sites&panel=filters). Try “Which sites on Cambridge Rd have a slope of at least 10% and canopy below 15%?” Choose **Review filters**. Check the street, slope and canopy, then adjust the values and choose **Apply filters**. The [15 matching sites](http://127.0.0.1:3008/explore?view=sites&panel=results&streetName=Cambridge+Road&minGrade=10&canopyBelow=15) come from 262 Cambridge Road sites in the current release. A missing measurement fails a numeric condition.

The reader recognises a limited set of phrases locally. It knows the district’s street names, the available planning codes and explicit metric thresholds. It keeps the existing drawing, replaces the filter fields on a successful review and waits for you to apply them. If you change your question, choose **Review filters** again or **Clear question** to keep the fields as they are. The URL, API and exports use the fields. The question stays in the browser. Try these other examples.

- “Find sites where both photos cover at least 80%” finds 71 sites on the two installed photo pairs.
- “Sites with roof photo differences and photo overlap ≥ 80%” uses current roof outlines to narrow the review.
- “Survey drains on Kipling Avenue and retained after inset” finds four sites on the local infrastructure snapshot.
- “Kipling Avenue with flood planning controls” selects 40 of 97 sites with a positive intersection.
- “SBO covering at least 1% of the site and buffered terrain” combines a whole-site code threshold with terrain coverage.
- “Find sites with nature strip at least 5 metres wide” selects 1,103 measured sites.
- “Cambridge Road with no flood risk” has no matching filter. The reader leaves the current fields alone. Mapped coverage cannot establish safety. Unsupported conditions, disjunctions, duplicate thresholds and missing units also require clarification.

Street matching uses the official Vicmap street field. Each of 9,917 sites counts once even if several addresses match. There are 26 sites on multiple streets. Each search puts the marker, label and link at the first registered address on the requested street. The local release has 43 such alternate markers. For example, 6–10 Kipling Avenue shares a site with 372 Hull Road, about 716 m away. The export keeps `matched_address` and `matched_uuid` alongside the representative address. The [API guide](property-api.md#select-sites) covers identifiers, release versions and pagination.

## Find sites near public water features

Choose **Vicmap Hydro** in the map layer list or open [sites touching a mapped water area](http://127.0.0.1:3008/explore?view=sites&panel=results&hydroLayer=waterbodies&maxHydroDistanceM=0). Six sites have 22 linked addresses. Open one record to compare the whole-site intersection with nearby source shapes and export the geometry. On a shared site, the marker follows the street filter. Distance always uses the complete lot.

The [public layer guide](vicmap-hydro.md) lists nine search groups, examples, download commands and accuracy checks. These filters work without a local Melbourne Water extract. Compare **Water areas** with the separate flood planning and study filters before drawing any conclusion about the site.

## Find sites by drainage

Open [Drainage](http://127.0.0.1:3008/explore?view=sites&theme=drainage&panel=results&catchmentSplit=multiple) in **Map layer** with the [local files](site-design.md#run-and-check-locally) enabled. The map starts with the 616 sites that overlap multiple catchments. Change **Site coverage** to **Two or more shares above 1%** to keep 248. The difference includes small slivers where the mapped edges almost coincide. Choosing a catchment tests the whole site, so the address pin can fall in another catchment.

1. Try [sites within 30 m of a mapped waterway](http://127.0.0.1:3008/explore?view=sites&theme=drainage&panel=results&waterLayer=mw_waterways&maxWaterDistanceM=30). There are 250 sites. At **0 m** there are 25. Colour shows the distance to the closest matching feature. Zero means an overlap or boundary touch. Without a water layer the colour shows the number of catchments.
2. Choose **Filters** to set a custom distance up to 150 m, draw an area or combine these fields with a street or other measurement. Try “Kipling Avenue with catchment 5560 and within 30 m of a retarding basin”. Review and apply the fields. The [one matching site](http://127.0.0.1:3008/explore?view=sites&theme=drainage&panel=results&streetName=KIPLING+AVENUE&catchmentCode=5560&waterLayer=mw_retarding_basins&maxWaterDistanceM=30) has seven addresses.
3. Select **Water** to inspect Brice Avenue basin 113, 20.2 m from the site. Widen the search to 150 m to see Greenslopes basin 124 at 86.1 m. Choose **Drainage results** to restore the original search. From **Whole site**, select an area and **Find sites in this catchment** to start a new search across the district.
4. **Export** writes the catchment codes, names and percentages in the same order, plus the nearest matching feature ID, distance and count when filtered by water layer. Each row keeps source details and the drainage version. Use the [individual water map](site-design.md#export-drainage-to-gis) for the actual drainage geometries or [replay the selection](property-api.md#search-by-drainage) with Connect, HTTP or MCP.

The map measures horizontal gaps with the [same method as Vicmap Hydro](vicmap-hydro.md#measure-and-export). These historical layers cannot establish a connection, drainage capacity or flood risk. Missing layers are marked unavailable. Keep exports local.

## Find service crossings

Open [Service crossings](http://127.0.0.1:3008/explore?view=sites&theme=utilities&panel=results&utilityLayer=vic_easements_approved) in **Map layer**. Choose a provider layer, then combine it with a street, terrain, planning or drawn area filter. Colours refer to whole sites. Dots mark registered addresses when there are few enough to show. Use **Inspect** for the source line and **Service results** to return to your filters.

A crossing requires positive mapped length inside the site. Points, lines that only touch the edge and unverified community mapping are excluded. The second selector asks how sensitive the result is to the site boundary. **Retained** means at least 1 m of a single line remains after moving the boundary 2 m inward. **Below** means every line falls short. **Unavailable** means no inset fits. These are screening choices. They provide no legal setback, easement width, depth or proof of a service connection.

1. [Kipling Avenue](http://127.0.0.1:3008/explore?view=sites&theme=utilities&panel=results&utilityLayer=mw_drains_survey_2021&streetName=KIPLING+AVENUE) has 12 sites with survey drains. Four retain at least one line. At 34 Kipling, record `5253660` runs 24.1 m inside. At 18 Kipling, 18.29 m lies inside but the line fails the inset test.
2. [6–10 Kipling Avenue](http://127.0.0.1:3008/explore?address=425155761&addressUuid=vicmap-addr-425155761&view=design&streetName=KIPLING+AVENUE&utilityLayer=mw_drains_survey_2021&utilityInset=retained&tool=services&service=mw_drains_survey_2021%2F5232819) has eight mapped drains across the shared site. Use the arrows to step through the matching layer. Select **Show whole site** to see the full outline shared by seven addresses, then **Show on map** to return to the line.
3. [Approved easements with no usable inset](http://127.0.0.1:3008/explore?view=sites&theme=utilities&panel=results&utilityLayer=vic_easements_approved&utilityInset=unavailable) returns 19 Ambleside Close. The line clips the site by about 2 cm. Verify the original source and title before relying on this result.
4. [Overhead lines](http://127.0.0.1:3008/explore?view=sites&theme=utilities&panel=results&utilityLayer=ga_power_lines) shows three sites along a mapped 66 kV route. This layer has no local distribution circuits. The installed recycled water service layer returns zero sites. A missing snapshot instead gives an unavailable message and a reset action.

In **Export**, the CSV and GeoJSON files carry the site totals per line layer, the first record ID, inset outcome, source terms and snapshot digest. Utility coordinates and raw depth fields are excluded. See the [API and MCP examples](property-api.md#search-by-provider-line) for the source keys and district counts. Keep the exports local and follow the terms displayed for each provider.

## Find sewer records to review

With the [optional utility snapshot](site-design.md#run-and-check-locally), choose **Sewer checks** in **Map layer** or set **Sewer level checks** under **Filters**. The results selector switches between all flags, flags inside the lot, flags only at the edge or nearby, and incomplete checks. You can also ask for “Sites with sewer flags inside on Cambridge Road” and review the proposed filters.

1. [Start with Cambridge Road](http://127.0.0.1:3008/explore?view=sites&theme=sewer&panel=results&streetName=CAMBRIDGE+ROAD&sewerReview=inside). Three sites match in the 13 December snapshot. Select the address to see its outline, or use **Inspect** to open the first [matching record in Site design](site-design.md#review-sewer-levels). **Sewer results** returns to the same filters.
2. Choose 255 Cambridge Road. This single site includes eight separate pieces and nine addresses. The dot marks the representative address. Choosing a linked address moves the selection to its own registered point. The colour and counts apply to the whole site. A dot never locates a pipe.
3. [Switch to Shakespeare Avenue](http://127.0.0.1:3008/explore?view=sites&theme=sewer&panel=results&streetName=SHAKESPEARE+AVENUE&sewerReview=outside). Ten sites have flags only at the edge or nearby. The same record can appear near several sites.
4. [Check incomplete records on Kipling Avenue](http://127.0.0.1:3008/explore?view=sites&theme=sewer&panel=results&streetName=KIPLING+AVENUE&sewerReview=incomplete). At 18 Kipling Avenue, historical ground is unavailable for the selected pipe.

[Across the district](http://127.0.0.1:3008/explore?view=sites&theme=sewer&panel=results&sewerReview=flagged) there are 1,067 sites with flags. At least one flagged feature falls inside 694 of them. The remaining 373 have flags only at the edge or nearby. A further filter selects 819 sites with incomplete checks. A site can have both kinds of records. No match cannot rule out a buried service.

**Export** adds the chosen filter, counts by relation, first matching source ID, provider, date, checksum, restrictions and version to CSV and GeoJSON. Utility geometry and raw levels stay out of these files. Keep exports local. See [API and MCP examples](property-api.md#search-by-sewer-check) for reproducible queries.

## Compare dated photos

From [home search](http://127.0.0.1:3008/?open=report#search), select **Property report** and enter **19 Cambridge Road, Mooroolbark**. The report shows the two dated photos beside the lot plan when a verified pair is available. Drag the divider there, then choose **Compare aerial images**. The **Photo history** shortcut in the section bar goes straight to the same viewer. The map and Explorer also link to the report for the selected address.

Use **Split** to move the divider or **Side by side** to pan and zoom the two photos together. On a narrow screen **Pair** stacks the dates. Select a date for a single photo. Focus the divider and use the arrow keys to move it by one percentage point, or hold Shift for ten. **Full screen** keeps the address, date selection and review controls in view. Choose **Sources** to check the credit for each date. Escape closes the credits first, then returns to the same spot on the page.

At [216–218 Hull Road](http://127.0.0.1:3008/explore?view=history&address=29531), move the divider between **20 Dec 2023** and **6 Nov 2025**. Use the date buttons to see the same spot on one photo at a time. Both are Esri World Imagery Wayback acquisitions. The saved reference image sets the grid. Its capture date is unknown.

1. Start with **Whole lot**. Both dates cover 89.15% of the sampled lot. Of the 3,087.26 m² visible twice, 2,250.99 m² pass the lighting check. The dark background shows missing coverage. Hatching marks possible shadow or glare. Hiding the pattern keeps the same exclusions.
2. Choose **Paths & paving** and check point 2 on both dates. The flag covers 4.9 m². Point 6 is inside a current crown outline. The six patches together cover 30.9 m². **Fit lot** returns to the complete outline. **Reset view** also clears the comparison overlays.
3. **Copy link** keeps the date view or divider position, the selected point and its comparison version. A fresh link starts at the fitted scale for that lot or point. If a new comparison has replaced it, the viewer opens on the whole lot and explains the mismatch. **Review GeoJSON** includes the mapped lot and one point inside each patch. Each point represents a group of pixels, without claiming a precise change boundary.
4. [Find other sites](http://127.0.0.1:3008/explore?view=sites&panel=results&theme=photos&minPhotoPercent=0) with **Photo overlap** in the map menu. Use 0 for any shared area, 80 to require 80% or 100 for a full lot. The percentage always uses the entire lot, including when you draw a smaller area. The district snapshot has 104 sites with paired photos, 55 with full overlap and 103 with some usable pixels.
5. Choose [Any flagged area](http://127.0.0.1:3008/explore?view=sites&panel=results&theme=photos&photoReview=flagged). A numbered marker groups nearby points. Select it to zoom in, then choose a dot to inspect the same pixel on both dates. **Review points** hides or shows the markers. The lot colour always measures photo overlap. **Fit photo sites** brings all matching lots back into view.
6. [Filter for paths and paving](http://127.0.0.1:3008/explore?view=sites&panel=results&theme=photos&photoReview=paving). Only point 2 at Hull Road matches. Each **Review** link opens the largest matching patch. Step through the other points on the lot with the arrows. **Photo results** brings back the search filters.
7. **Export** includes the original dates and credits. **Site evidence layers** includes all review points on each matching site, including the five non-paving points at Hull Road. A shared lot counts once, using its representative district record. Keep the comparison and its version together. A marker identifies one pixel inside a patch, so its position alone cannot describe the patch boundary.

| Example | What the photos support |
| --- | --- |
| [19 Cambridge Road](http://127.0.0.1:3008/explore?view=history&address=29785) | The full lot appears on both dates. Open ground looks brown on one date and green on the other, including within a mapped building footprint. Confirm any building interpretation separately. |
| [27 Cambridge Road](http://127.0.0.1:3008/explore?view=history&address=29790) | Only 6.61% appears on both dates. **Zoom to overlap** shows the corner. There are no flags across the 39.48 m² compared. The remaining area is unassessed. |
| [Unit 5, 21–25 Cambridge Road](http://127.0.0.1:3008/explore?view=history&address=29861) | The shared area is too dark or bright. Flagged area is unknown. |
| [16 Cambridge Road](http://127.0.0.1:3008/explore?view=history&address=30288) | No verified photo pair overlaps the lot. Other property tools remain available. |

The [reader](../../src/lib/history/read.ts) takes a single pair with the largest shared area and skips duplicate acquisitions and failed registrations. Current building footprints and aerial traces, crowns and paving provide context for [the pixel comparison](../../src/lib/history/measure.ts). The reported source position accuracies are 5 m and 8.47 m. Subpixel alignment checks describe how well the images match each other locally. They do not establish survey accuracy. Different seasons, lighting, viewing angles, vehicles and vegetation can affect the result. No review changes a model, annotation or training label.

The archive is optional. See [installation checks and API examples](property-api.md#review-dated-photos). Without it a photo search explains what is missing. Remove the photo filters to resume the ordinary district search.

## Compare roofs on the results page

Choose **Compare roof sun** in **Results**. The app checks one matching address per site on the current page, up to 20 sites. At the end, the largest qualifying areas appear first. Choose another page and start a new comparison to check those sites. Date, hours and the tree switch reuse the measurements already loaded. A network failure pauses the comparison. Retry resumes at that address. Stopping or leaving the page cancels pending reads.

In the Cambridge Road example above, five models support the estimate, five have no supported shell and five lack sufficient surroundings. Four of those incomplete models explicitly link to other addresses. [237 Cambridge Road](http://127.0.0.1:3008/explore?view=sites&site=vicmap-addr-53123881&focus=site&detail=roof&roofStudy=sun) has the largest qualifying roof in this selection. At four hours, 510.3 m² qualifies in July and 643.3 m² in January. **Comparison CSV** keeps all 15 rows with the selection, original row numbers, lot keys, linked and chosen address IDs, district version, source warnings, method and reasons for missing values. A shared roof is shown in full. One building can appear against several sites, so adding individual areas can count a roof twice.

## Find a mapped control

Open [SBO across Mooroolbark](http://127.0.0.1:3008/explore?view=sites&panel=results&planningCode=SBO). On the December snapshot, the Special Building Overlay intersects 922 sites. Choose **Filters**, enter **1** under **Min. site coverage (%)** and apply. The [filtered selection](http://127.0.0.1:3008/explore?view=sites&panel=results&planningCode=SBO&minControlPercent=1) has 824 sites. For a smaller example, [VHR](http://127.0.0.1:3008/explore?view=sites&panel=results&planningCode=VHR) reaches 35 sites. Four of those intersections cover under 1%.

- **Mapped control** offers the installed zones, overlays, bushfire prone areas (BPA) and Victorian Heritage Register (VHR) records. Use the other filters to combine the code with slope, building information, flood evidence or vegetation. A drawing selects sites. The coverage threshold always uses each whole site. Even a valid code can return zero matches. If the planning index is unavailable the filter explains the gap.
- **Whole sites** colours each site by the percentage covered. **Clipped areas** shows the mapped area within it. Select a result and use **Inspect** to open the code in [Site design](site-design.md#check-planning-and-boundaries). At 372 Hull Road, NRZ1 has three source records and one combined area. Coverage counts their union.
- **Export** includes the code, mapped area, percentage, source, date and planning version under `matched_` columns. `matched_repaired_ids` identifies features that needed a geometry repair before clipping. The repair may fall elsewhere on the same feature. **Site evidence layers** includes the merged polygon with `kind=control`. Use the original GeoJSON for measurements. The map simplifies coordinate precision for display. **Flood controls** in the totals always refers to the separate flood subset.

## Apply several conditions

Use **Filters** to combine building evidence, terrain, planning or study overlap, canopy and street frontage. The [planning example](http://localhost:3008/explore?view=sites&flood=planning&minGrade=10&canopyBelow=10&strip=estimated) finds 16 sites with a positive planning clip, at least 10% slope, under 10% canopy and a nature strip estimate. With the private study installed, [either flood source](http://localhost:3008/explore?view=sites&flood=either&minGrade=10&canopyBelow=10&strip=estimated) applies the same limits to both layers. A missing canopy estimate never qualifies as low canopy.

Use the box or polygon tool to narrow the search. A polygon may have 3–64 distinct vertices and cannot cross itself. A site must share positive lot area with the drawing. An address pin, touching edge or nature strip alone cannot qualify it. Choose **Results** to open a matching address. The link preserves the filters, drawing and selected site.

**Area totals** distinguishes the whole sites from the area inside the drawing. Both count each location once per layer, even where a unit lot sits inside a larger title. Counts always describe matching whole sites. Across the full district, 10,352 numbered addresses share 9,917 outlines. Their individual areas sum to 10,759,139 m². Counting overlaps once gives 10,419,351 m².

**Export** downloads all matching pages as CSV, lot GeoJSON or GeoJSON with the contributing evidence polygons and mapped trails. The original shapes stay whole. In a spatial query, the `within_` fields report measurements cut to the drawing. Preserve the snapshot, coverage flags, identifiers and credits. The same panel provides a [GET request and MCP call](property-api.md#select-sites). Use the property API for individual model meshes, trees and sample grids.

## Inspect terrain, vegetation and roofs

- [Terrain coverage](http://localhost:3008/explore?view=sites&theme=coverage) shows what is available at each site's first address. A grid can use 1, 2 or 3 m spacing. The [469 lot-only sites](http://localhost:3008/explore?view=sites&theme=coverage&ground=lotOnly) have complete in-lot coverage but lack the surrounding terrain for a scenario. Another 8,754 have both. The remaining 60 graded sites cannot export a complete supported grid and 634 have no elevation. On **Terrain**, turn on the grid and select a sample to read its interpolated elevation in metres AHD. **Ground GeoJSON** downloads the same centres and levels. The [ground guide](ground-elevation.md) explains the limitations.
- [27 Cambridge Road](http://localhost:3008/explore?view=sites&site=vicmap-addr-50999467&focus=site&detail=street) has an unusually wide 26.5 m estimated strip in a road reserve. The district median is 4.25 m. [36 of 5,502 measured sites](http://localhost:3008/explore?view=sites&minStripWidth=26.5&theme=strip&panel=results) have a strip at least as wide. The comparison uses only the measured sides of each site. At this address a mapped trail crosses 35.2 m of the strip. Check each road edge, reserve coverage, detected paving and historical tree points. Possible paving is the union of detected paths and crossings within the strip. A trail line has no assumed width. A mapped reserve boundary cannot confirm the kerb position. Missing strips remain unknown.
- [Tree evidence](http://localhost:3008/explore?view=sites&theme=trees&review=trees) flags 810 sites with zero detected canopy and five or more older survey points. Check the imagery dates. [Seasonal shade](http://localhost:3008/explore?address=30288&view=scenarios&scenario=heat&daylight=addedShade) compares identical time samples with and without crowns. [Wind exposure](http://localhost:3008/explore?address=28756&view=scenarios&scenario=wind&bearing=45) compares obstruction by direction. Both are geometric estimates.
- On [Roof](http://localhost:3008/explore?view=sites&site=vicmap-addr-50999467&focus=site&detail=roof), select a face on the map or diagram and change the rainfall. At 10 mm the 321.53 m² projected roof receives about 3,215 L. The CSV includes each facet’s area, aspect, pitch and gross rain volume. Drainage connections, losses and storage capacity are unknown.

## Compare heat and wind

- In [Heat · 2018](http://127.0.0.1:3008/explore?view=sites&theme=heat&site=vicmap-addr-50999467&focus=site), switch between **Surface heat** and **Tree cover**. Choose a site to compare the block containing its pin with the suburb and with estimated lot canopy. Select the block’s sites or [combine thresholds](heat-and-wind.md#find-low-canopy-lots-in-warmer-blocks) with a drawn area.
- Choose **Wind exposure** to inspect observations by season and local hour. [Test a direction at 28 Central Avenue](heat-and-wind.md#test-observed-wind-directions) with and without trees. Wind frequency at a station and estimated open paths on a lot have separate denominators. Select **Station CSV** to export both.
- In **Recorded rain**, [inspect weather at both ends of a gauge hour](heat-and-wind.md#replay-a-storm-hour). Test a measured direction in the wind map. A return link keeps the selected gauge, date and hour.
- See the [installation and evidence checks](heat-and-wind.md#install-and-verify) for coverage and source limits. Both archives are optional. A missing archive leaves the geometry comparisons available.

## Try a planting

Open [the change at 16 Cambridge Road](http://localhost:3008/explore?address=30288&view=scenarios&scenario=heat&treeView=change&planting=%5B%7B%22lon%22%3A145.311376994%2C%22lat%22%3A-37.790938718%2C%22heightM%22%3A8%2C%22diameterM%22%3A6%2C%22baseM%22%3A2%7D%5D) or open **Heat → Test new trees → Try summer example**. The example places one 8 m tree with a 6 m crown starting 2 m above ground. It tries up to 50 open cells and picks the one that adds the most shade at 3 pm on 15 January. Check the ground in person. A clear model cell may already contain vegetation or a service.

1. Choose **Existing**, **Proposed** or **Change**. The percentage in the side panel describes the proposal. The map lists both percentages. At this address, 344 of 732 m² of open ground was shaded and 375 m² would be shaded. The difference is 31 m².
2. Open **Edit planting**. Add up to eight trees. Select a number to change its height, crown width or crown base. **Move** accepts a tap on the map or arrow keys on the button. The trunk snaps to the model grid. Two trees can share crown space but must occupy different cells. Turn on historical heights to test older matches. Open the method below the chart for the matched source identifiers and heights as CSV.
3. Return to **Time & season → New shade hours**. The example adds at least an hour to 68 m². **All tree shade hours** compares the entire canopy with no crowns. The duration estimate uses ten observations an hour apart with half weight at the two endpoints.
4. Switch to **Wind** and open **Compare wind directions**. From the northwest, open sightlines drop from 16.79% to 14.06%. The northeast has no change. The open paths indicate geometric exposure. Actual temperature and wind speed are unknown.
5. Use **Copy link** to reopen the trial. The coordinates and sizes are in the URL. **Planting GeoJSON** contains the snapped tree points and all existing and proposed readings. Filter on `kind=sample` before counting area. The [API example](property-api.md#test-a-planting) reproduces the comparison.

Proposals are separate from mapped trees and roof annotations. No growth, suitability, excavation, service clearance or local planting checks are implied.

## Compare recorded rain on a roof

On **Flood maps** or **Roof**, select **Recorded rain**. Compare stations, choose a checked day and select an hour. **View rain by facet** opens the map with the accumulated depth. At [27 Cambridge Road](http://127.0.0.1:3008/explore?view=design&address=29790&tool=storms&rainDate=2022-10-26&gauge=229249A&through=8) select a roof face, export **Facets CSV**, then follow **Open property** to see the same measurement on the aerial image. Each row includes the source and time window. **Manual rain** restores the adjustable depth. A shared roof covers more than one address.

**Test on site** instead opens the [whole-lot comparison](site-design.md#explore-recorded-rain), using mapped building footprints. The [API example](property-api.md#replay-recorded-rain) shows how to use the preferred roof key for a verified correction. Creek gauge levels and mapped flood layers remain separate from these calculations.

## Compare roof sunlight

Open [27 Cambridge Road on the map](http://localhost:3008/explore?view=sites&site=32db808e-1bd3-454c-a020-8512ee05b6e5&focus=site&detail=roof&roofStudy=sun) or [the aerial view](http://localhost:3008/explore?address=29790&layer=roofs&roofStudy=sun). In the property page choose **Buildings**, then **Sunlight**. The roof colours show mean direct sun from 8 am to 5 pm. Select a face on the map, image, diagram or table. The same outline and facet numbers apply to both rainfall and sunlight.

1. Choose **15 July**, include tree crowns and leave the minimum at four hours. Of 377.6 m² of sloped roof, an estimated 312.8 m² receives at least four hours. Reducing the threshold to 3.5 h gives 334.9 m² and increasing it to 4.5 h gives 281.4 m². Excluding trees raises the four-hour result to 364.0 m². Neighbouring buildings, the roof itself and terrain still cast shade.
2. Choose facet 11 with crowns included. It averages 3.8 h in July and 8.4 h in January. About 4.1 m² of this 10 m² plane reaches four hours in July. Counting only whole facets would miss that patch.
3. Change the minimum hours and select **Area** to rank qualifying surface. Select **Mean**, **Pitch** or **Aspect** to change the ordering. Area and mean hours answer different questions. The table, diagram and map update together. Date, crowns, hours and the selected facet carry between views and survive reload.
4. Open **Model and coverage** for warnings. **Sunlight CSV** includes both dates with and without crowns, the selected threshold, the per-face area that passes, how much changes either side of the threshold, triangle references and assumptions. [Model API](property-api.md#compare-sunlight-on-a-roof) exposes the original half-hour area distributions.

Check aerial evidence and dimensions before relying on these estimates. They include fixtures and ignore panel layout, roof access, weather and electrical losses. At [34 Kipling Avenue](http://localhost:3008/explore?view=sites&site=28374&focus=site&detail=roof&roofStudy=sun) the ground data stops too close to the lot for this calculation. Rainfall remains available.

## Build and verify

Follow the [register setup](property-explorer.md#reproduce-the-indexes) and [terrain setup](ground-elevation.md#rebuild-the-local-estimates). Use the project's Node, pnpm and Python environments. With the district, street, tree survey, elevation and planning sources installed, run these offline commands.

```sh
task map:planning
task property:analysis
task serve:properties SERVER_PORT=18091
```

The [builder](../../scripts/ml/site_analysis.py) validates input digests, calls the [same ground sampling functions](../../scripts/site-ground.mjs) as the API, computes polygon intersections and atomically installs `data/property-register/analysis.sqlite`. Rebuild after changing a source or the derivation. Existing cursors belong to the previous release. Install the reader and restart the app after changing the code or contract.

### Optional planning index

Install the standard district site index first. Keep its matching street and planning snapshots on disk. Verify the [street files](property-explorer.md#reproduce-the-indexes) with `task map:street-sources -- --offline`. Fetch the extra public records, build the read-only database and check the results against the downloads. Skip the download when repeating the build from the same frozen snapshot.

```sh
task map:constraint-sources
task property:constraints
task map:check-constraints
```

The [download script](../../scripts/ml/vicmap_constraints.py) fetches [approved parcels](https://discover.data.vic.gov.au/dataset/vicmap-property-parcel-polygon-with-approved-parcel-detail), [boundary lines](https://discover.data.vic.gov.au/dataset/vicmap-property-cadastral-area-boundary-line), [bushfire prone areas](https://discover.data.vic.gov.au/dataset/designated-bushfire-prone-area-bpa), the [heritage register](https://discover.data.vic.gov.au/dataset/victorian-heritage-register) and [property-to-parcel links](https://discover.data.vic.gov.au/dataset/vicmap-property-parcel-and-property-join-table). It uses a fixed district bounding box and batches of public property identifiers for the link table. It checks page totals, identifiers, CRS, timestamps and hashes. The [offline builder](../../scripts/ml/site_constraints.py) reads the full verified zone and overlay snapshot used by `task map:planning`. Refresh those planning layers only when needed with `task map:planning -- --refresh` and rebuild the affected district indexes together.

The service detects `data/property-register/constraints.sqlite` when it matches the register, planning and street releases. Both the standard and optional study configurations can use it. The December build checked 9,917 outlines. It identified 7,340 sites with at least one street edge for setbacks, 337 with multiple linked parcels and 1,805 with a fieldnote point. Of those 7,340 sites, 6,718 have an existing frontage profile. A [road reserve check](site-design.md#what-the-lines-can-tell-you) covers another 622 sites and 634 addresses. These additional matches support setbacks only. Nature strip width and kerb identification require separate evidence. Boundary coverage was complete for 9,790 and partial for one. It withheld lines for 125 shape mismatches and one vertical record. Source snapshots and exports stay local. Keep source credits with results.

The [offline audit](../../scripts/ml/verify_constraint_sources.py) starts with each original map feature and finds the sites it intersects. It compares the resulting areas, shapes, IDs and repair flags with the index. The December check covered 27,198 matches, 11,011 parcel references, 81,232 boundary references and 4,565 fieldnote points, counted per site. Four linked parcel records needed geometry repairs. Three had sufficient agreement with the site to display. Where the two street matching methods both returned a result, the audit checked that the reserve path included every previously identified edge on the same street. All 1,821 comparisons passed. Of the 27,198 matches, 1,438 used at least one repaired source feature.

### Optional local study

The standard index contains no Melbourne Water study polygons. The [private loader](../../scripts/ml/flood_study.py) accepts only the reviewed fixed-window snapshot of the [existing-condition 1% AEP layer](https://spatial.planning.vic.gov.au/server/rest/services/planning_flood_control/MapServer/11). It checks SHA-256 for `ids.json`, `attrs.json` and `extents.geojson`, compares every returned identifier and attribute, verifies the event and geometry types and records the source dates. These local inputs and generated indexes are excluded from Git.

For an authorised local copy of that bundle, use the following commands in place of the standard build and serve steps.

```sh
task property:analysis -- --study-dir "$STUDY_DIR"
ADDR_LOCAL_FLOOD_STUDY=1 task serve:properties SERVER_PORT=18091
```

This produces `analysis-local.sqlite`. The flag selects it explicitly. The service refuses a non-loopback bind with this flag. It has no authentication, so the website passes on a property read only when the browser asking is on the same computer ([src/lib/local](../../src/lib/local/here.ts)). Suburb reads and address search have no study in them and still open from other devices. Redistribution rights for this study are unconfirmed. Keep the snapshot, its derivatives and study-enabled downloads local. Areas and counts measured from it are derivatives too, so leave them out of these docs and out of the check scripts.

With the study running, a Mooroolbark home's street page sets the two maps side by side, at `/reports/<address>/street#flood`: one block on each map, then how many blocks are on one map, both or neither. It never merges them. Another device can't open it, or any other property read: the website answers those with 403. The page also checks its own address, so a copy that reached one some other way would still leave the study out. A public server won't start with the study on it ([public site](../public-site.md#what-stops-a-launch)).

The checks compare this build with values in `data/property-register/flood-study-expected.json`, which Git ignores. They fail if the study is installed and the file is missing, incomplete or from another study release. With the private build and the app running, record it once:

```sh
ADDR_PROPERTY_API_URL=http://127.0.0.1:3008 scripts/ml/.venv/bin/python -m scripts.ml.study_expected --record
```

This copies what the build reports now, so compare it with a reviewed source before you rely on it. Add `--replace` after reviewing a new study release.

Set `ADDR_PROPERTY_PORT=18091` when building or starting the development app with that separate property service. With a matching browser app running, `task verify:sites WEB_PORT=3008` checks site measurements and dissolved totals against GEOS, compares proposal overlaps and water balances on 80 varied sites, then exercises Chrome. `task verify:properties WEB_PORT=3008` also checks Protobuf, Connect, JSON, read-only MCP and the scenarios. Run against each installed release in turn.

The [original review](property-analysis-review-2026-12-13.md) records the initial data and validation work. Vicmap © State of Victoria, Department of Transport and Planning, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Study © Melbourne Water Corporation. Supported building outlines use [Microsoft Global ML Building Footprints](https://github.com/microsoft/GlobalMLBuildingFootprints).
