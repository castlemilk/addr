# Maintain property data in Fieldwork

Start with [27 Cambridge Road](http://127.0.0.1:3094/annotations?properties=1&addressUuid=32db808e-1bd3-454c-a020-8512ee05b6e5&reading=roof.height). A reviewer can see the source, plan a check, record a measurement, then decide whether to share it with addr. A changed source gets its own check. The original and the complete revision history stay available.

## Review suburb evidence

With an [active national release](../design/suburb-intelligence.md#build-verify-and-release-locally), open [Suburb evidence](http://127.0.0.1:3094/annotations?properties=1&suburbs=1) in the integrated addr workspace. The standalone Fieldwork build can connect to workspaces independently. The suburb dashboard needs the addr host for its public evidence and map routes.

1. Expand **Sources and freshness** for the release, source vintage, age on the day of the check, counts and latest refresh result. Select a missing-data count or filter the map by indicator and state. Measured, estimated and unavailable readings come from the public release. Verified readings require an approved check for that indicator in this workspace and release.
2. Choose a queue. Review unmapped parcels, unresolved register links, out-of-boundary pins, property attributes, planning changes since the prior release, price movements of at least 30% year on year, or authorised comparable sales. Empty queues can indicate that an input is unavailable. A flag warrants investigation.
3. Open a reading and inspect the original evidence. Confirm it, propose a correction or flag it. Record method, date and supporting observations. Link the exact revision of a supporting Fieldwork item when available. Save for review. Reviewers can approve saved evidence or reject it with a reason. A follow-up flag cannot be approved as a verified reading.
4. Reopen **Workspace checks** to inspect prior revisions. Restore a previous revision into the editor, then save it as a new revision and review it. The original history remains intact. A new public release requires a fresh check against its own evidence.

The `suburb-data` project and `addr-suburb` adapter keep SAL checks private. Each reading is bound to a SAL, field and release. It cannot be shared, applied as a public property correction or hard deleted. Agent work goes through `SaveAgentReview` and stays separate from the human decision. The public quality route exposes machine-generated queues, coverage and a bounded import status. It never returns review notes or workspace identities.

## Start a local workspace

The repository needs its normal Go, Node, pnpm and Task setup and the [local register](../../README.md). From the repo root, run

```sh
task fieldwork:local
```

Open the [queue](http://127.0.0.1:3094/annotations?properties=1) or [Explorer](http://127.0.0.1:3094/explore?address=29790). The task starts a loopback Fieldwork service, a read-only property API and Next.js in development mode. Stop all three with Ctrl-C. Another Next development session in the same checkout can hold the dev lock. Use one dev session per checkout. The full navigation map and the address CRM also use the normal geo service configured for the app.

| Setting | Local default | Purpose |
| --- | --- | --- |
| `FIELDWORK_WEB_PORT` | 3094 | addr and the embedded Fieldwork editor |
| `ADDR_PROPERTY_PORT` | 18233 | Property API and Connect |
| `ADDR_FIELDWORK_PORT` | 18238 | Local annotation service and opt-in review reader |

The local task supplies `NEXT_PUBLIC_FIELDWORK_URL=/annotations` and `NEXT_PUBLIC_FIELDWORK_PORT`. A saved browser connection takes priority. Check **Exports and connections → Change the connection** before saving. Private data persists in `data/fieldwork-local/checks.db` and `data/fieldwork-local/assets/`. These paths are ignored by Git. Back up the whole directory with the service stopped. The local service uses unauthenticated dev mode on loopback. Keep it private.

For an existing installation, set the two public variables **before building** and enable the reader with `ADDR_FIELDWORK_PORT` on the property worker only when the two services use the same local workspace. The reader can contact only the loopback service. It never forwards a browser or MCP credential. It is disabled by default. An unrelated hosted workspace needs a separate authenticated integration.

Standalone Fieldwork can also open **Full record JSON** from Explorer. Choose **Readings → Open record** and select the downloaded file. This requires a complete, single-address export. Fieldwork checks the field and revision IDs, value bounds, geometry and dimension totals before opening it. Review decisions in the file are discarded. These checks cannot establish the authenticity of a file. Use a trusted export, and get a fresh one before rechecking the source. A live connection to addr verifies the source before saving.

## Check a local register refresh

Build in a new directory to keep the installed files available. This uses saved property sources, building tiles, street data and the existing local imagery archive. It does not fetch imagery. Add `--study` to the first command to include the optional tree height study if its original files are installed.

```sh
task property:stage -- .run/register-candidate
ADDR_LOCAL_REGISTER_DIR="$PWD/.run/register-candidate" task fieldwork:local
```

Run the following in a second terminal from the same checkout.

```sh
ADDR_LOCAL_REGISTER_DIR="$PWD/.run/register-candidate" task verify:fieldwork-sources WEB_PORT=3094 -- --csv .run/coverage-candidate.csv
```

This switches the local property, street frontage and Explorer files together. The district register, elevation, planning, field observations and imagery stay in place. Stop the local services and restart without `ADDR_LOCAL_REGISTER_DIR` to use the original set. Keep a separate CSV for each release. When comparing a release, choose **Check sources** in Fieldwork to see which observations need another look.

The footprint importer searches the full matched lot, including parts beyond the address pins. A missing building tile leaves the building count and coverage percentage unknown. Multiple addresses can share the same site. On the December test data, 73A Cambridge Road and 6–10 Kipling Avenue shared two candidates that lay outside the earlier search area. The same two footprints appear at both addresses. A count describes the shared property and cannot establish ownership by either address.

Plan areas for registered outlines use the original polygon, subtract holes and share one scale at the centroid of the whole feature. Changing address pins can move the drawing without changing the measurement. At [73A Cambridge Road](http://127.0.0.1:3094/annotations?properties=1&addressUuid=2efe817b-1f02-4e32-aefb-7a54ad7e82e7&reading=metric.buildings&compare=1), the nine lot parts total 330,002.38 m² in both registers. A change to a source area gives that reading a new version. Earlier observations remain in history and need a new review before reuse.

## Work through a property

1. Use the exact address and unit. Choose **Property record** in Explorer, **Check this feature** beside a selected object, or **Readings** in Fieldwork. Two pins at the same coordinates can have separate histories.
2. Pick a dimension or search by field name, source, object or unit. The table keeps source and observation side by side. **Missing source** includes measurements awaiting field evidence. A blank value stays unknown. A measured zero survives export.
3. Choose **Plan check** to record an owner or due date, with optional instructions. This creates a private assignment without a reading. No message is sent. Edit or close the plan from the queue. **Record observation** starts a new reading, retains its owner and clears the planned due date.
4. Confirm the source, enter a corrected or missing value, or flag a problem. Add the actual observation date, method and private evidence. Link an existing image, scene, map or report revision when useful. Open the evidence and check that it supports this feature. Linking never edits the original.
5. Select **Point**, **Line** or **Outline** to place an observation. Finish lines and outlines. Drag to pan, use the arrow keys to move the plan, and use **Fit selected feature** or **Fit property** to change scale. Select a vertex to reposition it or type longitude and latitude. The plan stores WGS84 coordinates. The address cross locates the pin and does not substitute for a measurement.
6. **Save for review** records a revision. Opening a check from **Readings** keeps the queue on the left and the history on the right, and Back returns to the table. Review the saved value and evidence, then approve or reject. Rejection needs a reason. A changed observation or shape goes back through review. A change to the owner or follow-up date alone preserves the decision. Agent assessments are separate from human decisions and training eligibility.
7. **Share in addr after approval** is off initially. Only a matching, approved reading with sharing selected can appear in the [property API and MCP](../design/property-api.md#read-maintained-property-data), the Explorer record and **Fieldwork checks** on the map. A flag or plan stays private. A shared value, date, method, revision and any observed geometry become readable by clients of that property service. Keep personal details out of public values. Evidence, notes, links and assignments stay in Fieldwork.
8. To withdraw a shared value, edit it, clear sharing and save. At a later visit, use **Record again** on a reviewed check. The new draft keeps the owner, defaults to today's date and starts private. Enter a fresh reading, evidence and location. Cancelling leaves the previous decision intact. Saving the replacement pauses any previous sharing until a reviewer approves the new observation with sharing selected. **Revision history** retains previous observations, actors and dates. Approval preserves the provider data, survey record and original model. A separate application can change what addr shows.

## Find a property that needs work

Open [Data quality](http://127.0.0.1:3094/annotations?properties=1&quality=1&signal=conflict), choose a suburb and a measurement, then use the map or search the list. The district comparison reads the installed sources. Applying a correction leaves the original disagreement visible. That makes it possible to inspect the next source release independently.

From a catalogue reading such as [building count at 73A Cambridge Road](http://127.0.0.1:3094/annotations?properties=1&addressUuid=vicmap-addr-425155843&reading=metric.buildings), choose **Compare in suburb**. The quality map selects the same property even when its row groups two registers. Changing the measurement keeps that selection. **Open reading** returns to the chosen register when both have a value. If a saved link no longer matches the results, check the address before selecting another row. Finish any edits before leaving the reading.

| Signal | Interpretation |
| --- | --- |
| Linked | One local and one district record agree on the exact address, unit and official property. Both pins fall within the same registered shape. Each source keeps its own checks. |
| Check identity | The unit, title, active address, outline or position needs evidence. Open **Check address match**. A pin outside the named lot requires review even when only one register knows the address. Keep the records separate until the source is resolved. |
| No reading | Neither register supplied this measurement. Zero counts as measured. |
| Unusual | The value lies more than 1.5 interquartile ranges beyond either quartile. This check requires 20 or more readings and a positive spread. Inspect it before making any changes. |
| Conflicting | The two registers disagree on the selected measurement or on the selected primary roof height for a saved CRM outline. |
| Source changed / Verified | Choose **Check sources** to compare private checks in the active workspace. A verified address has at least one current approval. Other fields can still be stale or unmeasured. |

The local check covered 42,531 entries across 19 suburbs. In Mooroolbark, 3,775 matches reduced 14,786 entries to 11,011 address rows. Of the 4,434 local entries, 659 stayed separate for review. These include 28 addresses with different lot outlines and 11 with multiple titles. [Unit 18 on Brice Avenue](http://127.0.0.1:3094/annotations?properties=1&addressUuid=4fd133e1-4202-4e1e-a78e-f4c4d38b448a&compare=1) has conflicting positions. Linking by street text alone would hide that problem.

The **Conflicting** list shows how many linked pairs had two readings for each comparison. In this release, 1,905 pairs had two strip widths and all agreed. Only two pairs had a saved CRM outline and two selected roof heights. One pair differed. These figures describe source agreement. Use an independent site measurement to test accuracy.

## Check a roof, apply a correction and roll it back

1. Open [27 Cambridge Road](http://127.0.0.1:3094/annotations?properties=1&addressUuid=32db808e-1bd3-454c-a020-8512ee05b6e5&reading=roof.height) and choose **Compare sources**. The saved local roof gives a peak of about 4.807 m. The Vicmap address uses a different roof selection at about 5.542 m. The difference alone cannot establish the true height.
2. Choose **Visual review**. Inspect the aerial, registered outline and 3D surface. A new proposal starts blank. A saved or unsaved correction opens with the value you entered. Inspect it on each linked model. If a photo or register fails to load, use **Retry** or **Retry link** to keep the proposed value in place. **Use in draft** only changes the local draft. Record how and when you measured the value.
3. Save for review with sharing selected, then have a reviewer inspect the saved observation and approve it. The approved reading is visible alongside the source. To change the effective value, select **Preview & apply**. Verify the model and choose **Apply to addr**. Applying to both registers requires an explicit selection, a matching site and a second model check. An existing shared observation on the other register blocks this operation.
4. Open [the map](http://127.0.0.1:3094/map?address=29790&addressUuid=32db808e-1bd3-454c-a020-8512ee05b6e5&lat=-37.79043960571289&lon=145.3125228881836&checks=1&checkField=roof.height) or [the property record](http://127.0.0.1:3094/explore?address=29790&record=1). The map can show the effective roof even with its checks layer hidden. The original model remains available through [the model API](../design/property-api.md#compare-the-source-and-effective-model).
5. From the originating check choose **Review & roll back → Roll back**. This restores the source while keeping the approved observation and its history. Reopening the observation also withdraws the application. If addr cannot confirm the saved revision, refresh before retrying. A changed source suspends its effect. Inspect earlier work in the check history.

A peak adjustment moves the roof faces and eaves vertically, keeps the ground and footprint fixed and recalculates wall height and enclosed volume. It must preserve pitch and roof area, clear the ground and form a closed solid. It cannot infer a new pitch from a single height measurement. A drawn outline is evidence and requires separate geometry review.

Eligible current summary metrics and the estimated height of a mapped footprint can also change their property values. Other applications add an effective reading to the record only. Source imagery, statutory boundaries, utility maps, historical surveys and flood studies keep their original meaning. The preview explains the effect for each field.

For example, the local record at 27 Cambridge Road has 14 tree or canopy polygons and 20 historical Vicmap tree points. A measured canopy height can update that one polygon in the trees layer. A measurement against a historical point stays on the property record. Neither the old survey layer nor the historical strip tree count changes.

## Prepare independent field visits

A coordinator can choose a suburb and a measurement in [Data quality](http://127.0.0.1:3094/annotations?properties=1&quality=1&suburb=KILSYTH&metric=canopy), then select **Plan field visits**. The selection covers the suburb, regardless of the current map filter. Give the visits to someone who has not seen the estimates. Check site access and confirm that the sites are outside your training set before collecting evidence.

1. Open [Prepare a field list](http://127.0.0.1:3094/annotations?properties=1&benchmark=1&suburb=MOOROOLBARK&metric=width#field-list) and check coverage. The count describes mapped lots with a reading before screening. Select **Prepare list** to check the current records. The list stays on this device. **Stop** cancels preparation without creating work.
2. Use **Download field list** to take the list to another device. Keep the file private. It contains only the measurement key and address, lot and source version identifiers. **Open field list** checks every entry again. If a different list is on the device, save a copy first and choose **Remove list**. This leaves assignments, drafts and observations intact.
3. To put visits in the workspace queue, select **Assign visits**, pick the sites and add an owner or due date. The planner checks all selected sources before the first write. Each saved plan has its own revision. After an interruption, **Save remaining** retries the unsaved selection. Reload to check which plans arrived if a reply was lost. No notification is sent.
4. The fieldworker opens **Model accuracy** and chooses a site from the field list or **Open assignments**. The entry form hides the estimate and earlier instructions. It checks the exact field and the current plan before submission. Record the value, method, date and private evidence. Only attest to independent collection when that is true. Submission sends the observation for human review and retains the assigned owner.
5. Resume an unfinished reading from **Unsent measurements** in the same browser and workspace. Each edit needs a fresh declaration of independence. If local storage fails, download the reading or retry saving before leaving. If a copy becomes unreadable, download its original contents for recovery before removing it. Other copies remain available. A recovery download may include private evidence and cannot be opened as a field list.

The sample uses up to three distinct outlines from each of four groups. A lot qualifies first as a shared site, then as missing a registered aerial roof reading, then by mapped grade at or below 2% or at or above 8%. Register aliases count once. A moderately sloped lot with one address and an aerial roof does not belong to these groups. New lists exclude known checks and drafts by address locally. A smaller group contributes fewer sites. Reopening a downloaded list keeps the same sites. See the [API selection rules](../design/property-api.md#choose-independent-measurement-sites).

In the checked local register all 19 suburbs support building counts. Croydon, Kilsyth and Mooroolbark also have street frontage, nature strip width and area, crown count and canopy cover. For Mooroolbark, 5,518 mapped lots have a strip width, 4,018 qualify for the four groups and a fresh list takes at most 12. These sites help find errors under specific conditions. They cannot support a suburb-wide accuracy estimate.

## Compare model releases

1. Open [Model accuracy](http://127.0.0.1:3094/annotations?properties=1&benchmark=1) before inspecting model estimates. Use a site reserved outside model training. Pick the address and field, measure on site or by survey, add dated evidence and attest to independence. The entry form withholds the estimate. A human reviewer must approve the saved measurement. Held-out observations stay private.
2. Enter a release name, choose **Freeze** and download the baseline. Keep the JSON private. It contains address IDs, site identifiers, measured values and exact source and approval revisions. Its SHA-256 checksum detects a changed file. It does not certify the measurement.
3. After a model update, choose **Open baseline**, enter the new release name and choose **Compare**. Export the report. Missing outputs, a changed approval, mismatched units, an unresolved or changed site, duplicates for the same site and field, shared readings and applied values can exclude a measurement. If an enabled Fieldwork reader is unavailable, **Review status unavailable** excludes the affected property from both runs. Retry once the service recovers. A source-only addr installation has no applied corrections. Read the exclusions before interpreting an improvement.
4. Both releases use the same remaining sites per measurement. Mean absolute error and the 90th percentile describe the magnitude of errors. Bias is the mean estimate minus the measurement. A negative change in mean absolute error means a smaller error. A repeated source revision provides no evidence of improvement.

The local browser checks use synthetic values in a disposable database. They establish that the workflow and scoring work. A claim about model accuracy requires independent measurements across representative sites.

## Plan several checks for one visit

1. Open the exact property and select **Plan visit**. The list excludes fields with a saved check or a local draft. Use the individual check to set another follow-up for existing work.
2. Turn on **Missing source only**. Try **Roof condition** under **Roofs**, **Trunk diameter at breast height** under **Trees & canopy** and **Pit lid level** under **Runoff & drainage**. The selection stays together as you change dimensions.
3. Choose **Continue** to inspect the list and remove any unwanted fields. Enter one owner, due date or both. Add optional instructions, then choose **Save plans**. Selection alone does not save a plan.
4. The live editor checks the selected source versions before it creates anything. Each plan is then saved separately. If the connection drops, the panel shows how many were confirmed and keeps the remaining fields selected. Choose **Save remaining**. If a colleague already saved a field, reload and check the queue before continuing. The planner cannot overwrite an existing check.
5. The **Planned** list shows active assignments for this property, including earlier visits. Reload the page or open a plan from the queue to come back. **Next field** steps through the remaining work. Record and review each observation individually.

## Keep the queue current

- **Addresses** groups matching checks by exact address. Use **Due date** to find the next visit. Search an owner, field, tag or address. **Checks** shows the individual jobs again.
- **Check sources** compares current field versions for the addresses in the queue. A source change, an earlier revision already superseded and a lookup failure have different labels. A failed lookup cannot establish that a source changed. The scan reads data and does not change anyone's decisions.
- Expand **Coverage by dimension** after a scan. **Source** counts fields with an original value, including model estimates. **Filled by checks** counts blanks with a current approved observation, including private values in this workspace. **No value yet** counts the remaining blanks. Zero and **No** are valid answers. A plan, flag or unapproved observation cannot fill a blank. Expand a dimension and select an address to inspect its open fields or plan a visit. The totals include only addresses successfully read from this queue. Optional observations can stay blank.
- Reopen a changed source to compare earlier work or download the old revision. A previously shared reading stops matching when the address, field, source, version, geometry or value changes. Recheck the evidence before recording a new observation.
- Open **Drafts on this device** to resume or download an individual unsaved edit. Drafts belong to the browser, service and workspace. After a server conflict, **Reload to compare** shows the saved revision and local draft. Fieldwork keeps drafts from earlier sources separate. Unsaved selections in the visit planner only last while it is open.
- If another tab changes your draft, choose **Download edits** to keep the version on screen before reloading the latest local copy. A save reply leaves any later local copy intact. If the browser runs out of space, make room and choose **Retry local save**. For an unreadable draft, download the original contents from the queue or field before removing the damaged copy. Both planners reserve that field while the copy exists.
- If the review list is unavailable, **Unknown** means Fieldwork could not verify the current status. Source values remain readable. **Reconnect** retries the selected address and field.
- **Export private project** contains private operational data. Keep it separate from the portable property record.

## What can be checked

| Area | Examples |
| --- | --- |
| Land and boundaries, buildings, roofs, objects and solar | Lot outline, easement, storeys, threshold, roof pitch and material, panels |
| Trees and canopy, landscaping, street and verge | Individual crown, historical LiDAR match, species, paving, strip width, kerb and path |
| Elevation and survey control | Grade, relief, ground levels, reference mark, fall from street |
| Planning, flood, runoff and drainage, utilities | Zone, study overlap, high-water mark, incoming path, pit, provider and mapped service |
| Heat and shade, wind, rainfall, imagery and history | Shade scenario, shelter, station observations, gauge depth, dated site change |

The local 14 December check found 474 fields in 17 dimensions at 27 Cambridge Road with the optional local releases enabled. Of these, 111 had no source reading. The source roof height was 4.807 m when rounded. Counts depend on the installed releases. The selected crown and its historical LiDAR match describe different evidence. Utility assets in portable records are limited to eligible open layers. A service territory cannot prove a connection or clearance.

At [16 Cambridge Road](http://127.0.0.1:3094/explore?address=30288), expand **Earlier address analysis**. Each of the two garages and two attached covers opens its own saved estimate. The identity comes from the source object. A repeated label or a matching area cannot identify one structure. The local source check compared all 537 structure estimates across 359 matched properties. It verified that the records preserve the source values. The structures themselves still need visual or site evidence.

Use **Runoff & drainage → Surface water entered the lot** for a dated water observation. A **Yes** with a point shows the distance to the nearest modelled **entry**, using the 40 m view on the 2 m terrain grid. A negative report, a line or an outline produces no point match. An opted-in observation opens the same modelled path on the map. Proximity alone cannot verify flooding or a complete catchment.

## Verify locally

```sh
node scripts/test-property-records.mjs
node scripts/test-property-quality.mjs
task verify:fieldwork-teams
go test ./internal/annotation/... ./internal/property/...
task check:properties
task verify:fieldwork-records WEB_PORT=3094
task verify:fieldwork-sources WEB_PORT=3094
```

The source check uses GEOS to verify linked lots and pins independently. For each suburb it compares every catalogue measurement with the registers, including separate terrain and planning releases. It recomputes missing values, disagreements and outliers before checking the saved structure estimates.

To keep a coverage report after refreshing the source files, use `task verify:fieldwork-sources WEB_PORT=3094 -- --csv property-quality.csv`. Choose a new filename for each run. Each row covers one suburb and one measurement. Register counts and roof comparisons repeat across measurements. Count them once per suburb. Empty roof comparison columns mean that comparison was unavailable. The CSV excludes addresses and private checks.

The browser check creates disposable SQLite storage, builds the standalone app and exercises coverage, independent field lists, assignment changes, damaged local copies, visit planning, interrupted saves, repeat observations, drafts, conflicts, linked evidence, approval, withdrawal, source changes, the 3D map, address grouping and import. Its writes stay in temporary services. The address example needs the local district data. See the [ground checks](../design/ground-elevation.md#check-the-local-build) for the independent routing comparison.
