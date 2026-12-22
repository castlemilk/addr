# Compare neighbourhood heat, shade and wind

Use the map to find a block, measure shade on an individual lot and test wind directions observed at nearby stations. These three comparisons have different locations, dates and units.

## Find low-canopy lots in warmer blocks

1. Open [27 Cambridge Road](http://127.0.0.1:3008/explore?view=sites&theme=heat&focus=site&site=vicmap-addr-50999467). **Surface heat** shows the average land surface difference between a mesh block and a non-urban native vegetation baseline. The address pin falls in block 20653860000 at +7.76°C. Mooroolbark’s separate suburb reading is +7.00°C. The difference between them is 0.76°C.
2. Switch to **Tree cover**. The historical block has 17.2% tree cover. The estimate for this lot is 27.2%. Check **Tree cover by height** for the breakdown in the source. Neither area is a substitute for the other.
3. Choose **Explore tree shade hours**. At 3 pm on 15 January, the model estimates that 41.5% of sampled open ground is shaded. Including the estimated crowns adds 355 m². Try [an 8 m tree at 16 Cambridge Road](site-explorer.md#try-a-planting). That block’s surface difference is +6.72°C. The model calculates the area and duration of shade. It cannot predict a cooling effect in degrees.
4. Open [warm blocks with little tree cover](http://127.0.0.1:3008/explore?view=sites&theme=heat&minHeatC=8&blockTreesBelow=15&canopyBelow=10&panel=results). The same query works in **Describe a selection** with “Find sites with block heat ≥ 8°C and block trees below 15% and lot canopy below 10%”. On the checked register, 730 sites with 771 linked addresses match. Use **Export** for CSV or GeoJSON. A site appears once even if multiple addresses share the lot.
5. Check [275 Cambridge Road](http://127.0.0.1:3008/explore?view=sites&theme=heat&focus=site&site=vicmap-addr-51340551). Its pin is outside the mapped blocks even though two blocks cover 33.9% of the lot. The heat panel leaves the pin reading blank. Shares use the whole lot as denominator. Tiny overlaps can reflect differences between boundary surveys.

### Source and scope

[Cooling and Greening Melbourne](https://www.planning.vic.gov.au/guides-and-resources/Data-spatial-and-insights/cooling-and-greening-melbourne-map), © State of Victoria, Department of Transport and Planning. The [2018 mesh blocks](https://discover.data.vic.gov.au/dataset/metropolitan-melbourne-urban-heat-islands-and-urban-vegetation-2018) use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Check the suburb layer separately before redistribution. addr selects a district window, joins registered points and outlines, and simplifies the display coordinates.

The [research report](https://www.planning.vic.gov.au/__data/assets/pdf_file/0032/655826/UHI-and-HVI2018_Report_v1.pdf) describes summer 2017–18. The [data dictionary](https://www.planning.vic.gov.au/__data/assets/pdf_file/0016/630124/data-dictionary-vegetation-and-heat-mapping-metro-melbourne.pdf) lists 2015–16 for the heat field. The app uses the published label **2018** and leaves the precise observation dates unresolved. This historical comparison does not measure current air temperature or the temperature of a particular roof.

## Test observed wind directions

Open [28 Central Avenue](http://127.0.0.1:3008/explore?view=scenarios&address=28756&scenario=wind&bearing=45). The map looks upwind from 1.5 m above open ground. Arrows point downwind. Open **Compare wind directions** below the map to check all eight bearings or download **Comparison CSV**. These sightlines depend on the property model. You can use them while observations are loading or unavailable.

Under **Wind at nearby stations**, select a station, a clock hour, a season and a minimum air temperature. Choose a direction on the wind rose or in the adjacent rows to update the map. Use the link beside the map controls to return to the readings.

| At 3 pm, 2020–24 | Approx. distance | Station elevation | Usable wind reports | Calm | Most frequent sector | Air ≥ 30°C |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| [Scoresby](https://www.bom.gov.au/clim_data/cdio/metadata/pdf/siteinfo/IDCJMD0040.086104.SiteInfo.pdf) | 10.4 km | 80 m | 1,787 | 32 | N · 438 (24.5%) | 97 |
| [Ferny Creek](https://www.bom.gov.au/clim_data/cdio/metadata/pdf/siteinfo/IDCJMD0040.086266.SiteInfo.pdf) | 10.5 km | 512.9 m | 1,801 | 44 | N · 397 (22.0%) | 26 |
| [Viewbank](https://www.bom.gov.au/clim_data/cdio/metadata/pdf/siteinfo/IDCJMD0040.086068.SiteInfo.pdf) | 19.2 km | 66.1 m | 1,794 | 36 | SW · 452 (25.2%) | 124 |

- For the 28 Central Avenue comparison, keep the fitted roof surfaces in `data/roof-review-loop/address-surfaces-v1`. Without them the local northeast result changes to 35.90% with tree crowns and 77.79% without. Removing only the optional service and flood-study data leaves the result unchanged.
- At Scoresby, northeast winds account for 110 of 1,787 reports (6.2%). At the property, 35.81% of modelled sightlines towards the northeast are open. Turn off **Include tree crowns** and that changes to 77.51%. The wind statistics stay the same. Open paths measure geometric shelter, without estimating wind speed, gusts, turbulence or the probability of wind reaching the site.
- **Compare stations and check the readings** pairs reports at the same instant. Of 1,717 matched 3 pm hours with a direction at both Scoresby and Ferny Creek, 718 fall in the same sector and 16 in opposite sectors. The comparison excludes calm hours at either station. An air filter tests each station independently, so both must reach the threshold for a pair.
- [Try a warmer sample](http://127.0.0.1:3008/explore?view=scenarios&address=28756&scenario=wind&bearing=0&windHour=15&windMinC=30). Read the count before comparing percentages. A blank chart means there were no qualifying reports. **Station CSV** includes all three stations and eight directions each, the settings and the modelled open paths. The expandable source section links to station records, individual years and JSON.

### Time, quality and location

[NOAA NCEI Integrated Surface Database](https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database) supplies FM-12 observations via the [public Global Hourly archive](https://registry.opendata.aws/noaa-isd/). The sample covers 1 January 2020 through 31 December 2024 in Australia/Melbourne. This five-year sample is shorter than a [Bureau of Meteorology climatological wind rose](https://www.bom.gov.au/climate/averages/wind/wind_rose.shtml). Annual and seasonal counts reflect observation gaps.

Each of the 43,848 UTC hours has a Melbourne label. The first eleven slots use the 2019 UTC file. The repeated autumn hour counts twice. The skipped spring hour has no slot. Summer selects December, January and February **within the chosen calendar years**. Rainfall uses [a different clock and reporting interval](site-design.md#explore-recorded-rain).

The [ISD format](https://www.ncei.noaa.gov/nerms/api/document/5b2ced2e766e4f7091d66ab228a58813/download) gives direction from true north clockwise and speeds in tenths of m/s. Use normal winds with quality code 1 for direction and speed, plus explicit calm reports with checked zero speed. Reject ambiguous zeroes, missing or suspect wind pairs. A missing or suspect air reading only prevents inclusion when an air threshold is set. The air summary uses checked readings at included hours. Speeds are binned before rounding. Include calm in the denominator for each of the eight sectors.

Distances are approximate from the **registered pin** to the Bureau’s GPS positions, matched by WMO number in its 28 July 2026 metadata. The NOAA CSV has a different position for each station. For example, it lists 561 m at Ferny Creek. Both sets of coordinates occur in the independent fixed-width headers, to the precision of that format. The API preserves both. This does not establish exact sensor positions at every hour of the study.

## Replay a storm hour

Open [27 Cambridge Road during the October 2022 storm](http://127.0.0.1:3008/explore?view=design&address=29790&tool=storms&rainDate=2022-10-26&gauge=229249A&through=8#hour-weather). The **26 October** gauge day ends at 09:00 AEST. Its eighth hour falls on **25 October**, between 16:00 and 17:00 AEST. The Brushy Creek gauge recorded 41.8 mm during that hour and 45.4 mm since 09:00.

The station clocks show 17:00 to 18:00 AEDT for the same hour. The two columns are readings at those instants. A gust, peak or change between them may go unrecorded.

| Station | Start · 17:00 AEDT | End · 18:00 AEDT |
| --- | --- | --- |
| Ferny Creek | From 130° at 5.4 km/h · 17.2°C | From 320° at 7.56 km/h · 14.2°C |
| Scoresby | From 160° at 7.56 km/h · 21.2°C | From 50° at 7.56 km/h · 17.3°C |
| Viewbank | From 240° at 12.96 km/h · 18.3°C | From 100° at 9.36 km/h · 17.7°C |

1. Pick **Test 130°** or **Test 320°**. Only the direction carries over to the property model. With the estimated crowns included, the map finds 15.53% and 25.98% open sightlines respectively. These are two scenarios using the available property geometry. They cannot establish the wind at the site during the storm.
2. Change the hour to inspect other reports. The map keeps its direction until you choose another. Select **Back to recorded rain** to see that hour on the original gauge. Choose **Five-year wind rose** for longer-term context.
3. Download **Weather CSV** for all 25 instants at each station, including the opening observation. Each row includes both clocks and the station source. **Hourly CSV** on the rain chart contains the corresponding 24 intervals. Match the gauge date and end step. Step 0 has no preceding interval.

The installed rain and wind archives overlap on gauge dates in February 2011 and from 1 January 2022 to 24 August 2025. Availability varies by station. A missing or suspect wind gives no direction to test. Calm is a checked zero speed. A valid air temperature can appear even when wind is unusable. The rain test still requires a checked gauge day. At [34 Kipling Avenue](http://127.0.0.1:3008/explore?view=design&address=28374&tool=storms&rainDate=2022-10-26&gauge=229249A&through=8#hour-weather), nearby readings remain visible despite gaps in the terrain needed for a wind map.

### Earlier and later recordings

Open [5 February 2011](http://127.0.0.1:3008/explore?view=design&address=29790&tool=storms&rainDate=2011-02-05&gauge=229249A&through=8#hour-weather). Use **Jump to a reading** to see the eight observations at each station. Missing observations at the intervening hours remain blank in the export. The gauge day stays under review, so it cannot be applied to the site.

The station number alone can give the wrong location for a historical event.

- [Ferny Creek 086266](https://www.bom.gov.au/clim_data/cdio/metadata/pdf/siteinfo/IDCJMD0040.086266.SiteInfo.pdf) opened on 16 March 2011. All 224 [NOAA observations during the February replay](https://www.ncei.noaa.gov/pub/data/noaa/2011/948720-99999-2011.gz) have a header near −37.883°, 145.333° at 561 m. The [former Dunns Hill station](https://www.bom.gov.au/climate/averages/tables/cw_086372_All.shtml) operated until July 2011. Its [Bureau wind summary](https://www.bom.gov.au/clim_data/cdio/tables/pdf/windrose/IDCJCM0021.086372.9amJan.pdf) gives −37.8775°, 145.3364° and 561 m. The February replay uses this site as an **inferred match**. It keeps the NOAA identifier and coordinates in the source data. Later years use the newer site.
- [Scoresby’s February 2011 headers](https://www.ncei.noaa.gov/pub/data/noaa/2011/958670-99999-2011.gz) show 90 m, while the [Bureau station sheet](https://www.bom.gov.au/clim_data/cdio/metadata/pdf/siteinfo/IDCJMD0040.086104.SiteInfo.pdf) and [annual NOAA CSV](https://noaa-global-hourly-pds.s3.amazonaws.com/2011/95867099999.csv) give 80 m. The UI shows the Bureau value and lists the discrepancy under **Historical station locations**.

The last reports in the [2025 Ferny Creek](https://noaa-global-hourly-pds.s3.amazonaws.com/2025/94872099999.csv), [Scoresby](https://noaa-global-hourly-pds.s3.amazonaws.com/2025/95867099999.csv) and [Viewbank](https://noaa-global-hourly-pds.s3.amazonaws.com/2025/95874099999.csv) files are at 07:00 AEST on 25 August. That day ends two hours later. [24 August 2025](http://127.0.0.1:3008/explore?view=design&address=29790&tool=storms&rainDate=2025-08-24&gauge=229249A&through=8#hour-weather) is the last complete window. The [successor GHCNh collection](https://www.ncei.noaa.gov/products/global-historical-climatology-network-hourly) was checked for these stations on 14 December 2026. Its 2025 and 2026 annual PSV directories did not list the matching station IDs. The five-year wind rose keeps its original 2020–24 window.

## Install and verify

Start with the [local property register and site analysis](property-api.md#rebuild-and-verify). The installers fetch missing public files for a fixed map window or station and year. They send no selected address. Both archives remain local under `data/observations/mooroolbark`. A clean checkout requires installation. The property reader checks the content hash on replacement. The heat layer also checks the address and site inputs. Rebuild it after changing either register.

```sh
task map:heat
task map:wind
task map:check-heat WEB_PORT=3008 -- --download --live
task map:check-wind WEB_PORT=3008 -- --download --live
```

Replace `3008` with the running app or property server port. For subsequent offline comparisons omit `--download --live`. The first flag retrieves missing check files. The second compares with the local HTTP service. See the [API examples](property-api.md#read-heat-and-station-wind) to reproduce a selection. `task verify:properties` also tests the browser, Connect clients and MCP.

| Check on 14 December 2026 | Result |
| --- | --- |
| Public heat layer | 562 mesh blocks and 8 suburbs intersect the extraction window. The 2018 layer uses 2016 ABS mesh block codes. |
| Registered points | 10,286 of 10,352 pins matched one block. 66 were outside. Repeating the join in the provider’s native Vicgrid coordinates produced the same pin matches. |
| Registered lots | 9,867 of 9,917 lots had a positive overlap. 50 were partly covered and 50 were outside. 1,021 crossed more than one block. |
| Area check | 11,041 positive shares agreed on block identity. The largest difference between coordinate representations was under 0.016 percentage points. |
| Wind and air | Checked timestamps and both fields on 167,583 reports in 24 CSVs against the [fixed-width files](https://www.ncei.noaa.gov/pub/data/noaa/). This includes UTC hours outside the local selection. Verified all 150,558 stored station slots, including gaps. The 131,544 slots in the original five-year comparison were unchanged. |
| Wind API | Recomputed all sectors, speed bands, air summaries and paired directions in 45 selections, including all hours, seasonal selections, temperature limits and the five individual years. |
| Storm replay | Checked 2,091 complete weather days against the fixed-width source. The 1,360 days shared with the installed rain archive included 97,920 hourly endpoints across three stations. There were 80,484 directions, 13,479 calm reports, 3,943 gaps and 14 rejected wind pairs. The opening instant is excluded from the totals. |

The checks compare independent calculations and different representations of the same public sources. They cannot establish actual heat or wind at a property. Dated, local measurements held apart from model development are still needed for that.
