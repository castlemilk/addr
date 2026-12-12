# From aerial outline to 3D roof

Search for 27 Cambridge Road, Mooroolbark, then choose **Check roof on aerial photo**. The direct route is [the photo check](/map?address=29790&studio=photo). Hide lines to see the underlying pixels. **Compare with saved correction** draws the second outline in gold. Changing **Roof outline** switches the measurements and the 3D model together. **3D model** keeps the selected drawing. The Clay view removes the colour and baked-in shadows in the photograph.

## Explore the neighbourhood

Open [27 Cambridge Road on the map](/map?address=29790&addressUuid=32db808e-1bd3-454c-a020-8512ee05b6e5&lat=-37.79043960571289&lon=145.3125228881836). **Roofs**, **Trees** and **Objects** control the 3D view independently. **Objects** remembers the individual choices across 2D visits and reloads in the same browser tab. The sidebar controls the flat property outlines separately, so a footprint can stay visible while you hide the building.

Open **Layers** to isolate a class, change crown opacity, hide roof edges or switch **Selected roof**. The measurements and Studio follow that choice. When inspecting the canopy, turn off **Fade trees in front of selected roof** to keep the same opacity across the map. In Satellite, you can project source photos onto roofs and crowns independently. The source capture can differ in date and alignment from the current basemap.

Tap a model to see its estimate and inspect the source outline. The information stays attached to the point you tapped as you rotate. A crown that matches the selected lot’s 2D evidence shows the share overlapping the lot and whether its centre is inside. Only a linked roof offers address selection.

**View crowns in 3D Studio** opens the tree outlines and available 3D crowns for this lot. **3D site layers** uses the same detections and height setting as the map. A full crown must match a selected outline by capture and object ID. Other complete objects must lie mostly on the parcel. The Studio frame must contain the whole object. Switching roof sources or changing the roof preview rechecks how panels fit the supporting faces.

The Studio switches affect only its preview. Hide **Tree crown outlines** to keep just the volumes. In Aerial or Overlay mode, **Project photo onto crowns** uses the same imagery as the site. Colour blends back to shaded foliage on steep sides where the camera cannot see. Photo check hides the models, and vegetation relief or estimated surface depth pauses the site layers so the same foliage is not raised twice. A snapshot includes visible models. GLB exports contain only the building.

**Elevation** on the [map](/map?address=29790&addressUuid=32db808e-1bd3-454c-a020-8512ee05b6e5&elevation=1) adds the lot profile, contours and heights at A and B. In 3D, zoom in to see the ground under the models. In Studio, **Mapped terrain** starts on where the site has coverage. Try **Clay → Slope view** to see the wall bases from the side. Switch terrain off to compare the same roof on a level surface. **Relief** shows the ground without estimated foliage unless vegetation relief is enabled. The [terrain guide](ground-elevation.md) explains historical coverage, uncertainties, placement and exports.

**Simulate shadows** uses the visible models and the active ground surface. Change the sun direction clockwise from north and the elevation above the horizon. Satellite starts with this option off because the imagery contains real shadows. The preview uses inferred heights, a simplified canopy and a chosen sun direction. It cannot establish hours of sunlight, capture time or solar yield.

### Compare historical tree heights

With **Trees** on, open **Layers** and choose **Use 2017–18 LiDAR tree heights**. This option appears where there are eligible matches. It changes the heights of those trees and the shadows they cast. Tap a matched crown to compare both numbers. Turning the option off restores the original estimates. It starts off because trees can grow, disappear or be replaced between captures.

The local comparison uses [Vicmap Vegetation – Tree Urban Point](https://discover.data.vic.gov.au/dataset/vicmap-vegetation-tree-urban-point), © State of Victoria, Department of Transport and Planning, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Vicmap [identified tree positions from imagery and assigned heights using a LiDAR canopy model](https://discover.data.vic.gov.au/dataset/vicmap-vegetation-tree-urban-rest-api). The Mooroolbark records used here pair October–November 2019 imagery with November 2017–October 2018 heights. Positions, dates and matches are separate sources of uncertainty.

addr filters this district extract and compares it to the current aerial outlines. A full crown must contain one point, assigned to no other visible or partial crown. The point must be within half the equivalent crown radius of its area centroid and clear of the boundary by at least 0.8 m and 22% of that radius. The two radii must be comparable. These are conservative matching heuristics. A match cannot establish that the same tree is still there. Only ground-level trees with default heights are eligible. Outlines, review decisions, training records and measured heights stay untouched.

`task map:tree-heights` imports the public district grid into `data/vicmap/tree-urban-mooroolbark.sqlite` with the provider URLs and checksums. This optional import runs separately from the web server. Browsing the map never requests data from Vicmap. Without the file, the original heights and tree controls still work.

The [tree height experiments](tree-height-models.md) use a separate development dataset. They compare the current map rule with a crown size adjustment and models fitted to the historical survey. The map does not load those experimental weights.

### What the map knows

- At zoom 17 or closer, the map requests up to 14 registered captures around a 145 m radius. The selected scans and supported building links take priority. The server checks the image and model hashes and review revision, then compares the actual polygons, including holes, where scans overlap. When coverage runs out the map falls back to available vector features. Counts describe the nearby fitted set, which is capped in dense areas.
- The selected roof uses Studio’s exact triangles. Other roofs may have an inferred form or only a footprint. In a single aerial image, the wall position, eaves and peak can be uncertain. Photo projection uses the original pixel transform. Reprojection tests check the software’s alignment and cannot measure the positional accuracy of the source.
- A crown may include several trees or cross a boundary. The sidebar distinguishes overlapping outlines from centres on the lot. The default tree model estimates height from crown area. The trunk is illustrative. An incomplete crown or vehicle shows only its visible footprint.
- Paving, vehicles, solar, other rooftop equipment, low vegetation and water are independent classes. An ambiguous small solar detection can be viewed under **Roof fixtures**. An unsupported mounting is withheld. When no single plane fits a bank across a ridge, the map follows the underlying roof faces without reporting a tilt. Display filters never change a review.

Run `node scripts/test-map-estimates.mjs --register` to check the two roof alternatives and the crown outlines for the linked property. It also checks projected roof areas and every full crown in the neighbourhood for missing boundary vertices, open edges, height and area differences. With the register, imagery and map services running, `task verify:map-layers` checks reprojection, picking, layer isolation, touch controls, reloads and coverage changes in Chrome.

## Download a model

**Download GLB** saves the selected drawing or local height preview in metres. It runs in the browser and exports only the building, with separate roof, wall and base meshes. Positive X points east, positive Y points up and negative Z points north. The root node's glTF extras contain the geographic origin, source, preview status, assumed heights and measurements. Align the origins before overlaying two alternatives. An outline-only export labels the level cap and leaves the roof pitch, peak and surface area unset.

The base sits at local ground level. Walls follow the eaves, which can extend beyond the actual walls. The GLB excludes terrain, vertical exaggeration, lighting, photos and surrounding properties. The exporter splits T junctions, checks that every directed edge has exactly one opposite edge after conversion to 32-bit coordinates and checks plan area, sloped surface area and signed volume. It refuses the download if it cannot close the model within half a millimetre of join tolerance.

## How the address matches a roof

1. The address route joins the current district allocation to its aerial object, scene, model signature and image hash. Outside a resolved match, a unique strong address allocation can supply evidence when no district conflict prevents it. An address cannot pick another building just because it is closer to the pin.
2. `address-scene-roof.ts` reads a scene snapshot without running editor recovery. It checks the source, object, review revision, visibility, type, image bounds and polygon. The same affine transforms the saved image coordinates to the map polygon, the model's local east/north coordinates and the photograph. Holes remain open.
3. A reviewed aerial drawing has priority. A saved correction usually takes precedence over an automatic trace. If less than half of the smaller drawing overlaps the other, Studio opens the comparison and flags the disagreement. The automatic trace becomes the default only when a single supported mapped building covers at least 75% of the trace and at most 25% of the correction. Selecting the pink aerial outline or opening Photo check always uses the trace. Switching sources or trying a height in Studio never writes either drawing.
4. `roof-surface.ts` checks roof faces against the actual polygon. It rejects overlaps and missing coverage, trims plane heights around holes and builds walls up to the roof edges. The map, sidebar and Studio use the same triangles. Footprint is horizontal area, roof surface is sloped area excluding vertical steps, and mean pitch is weighted by horizontal area.
5. An unedited automatic fit can have two different bends between the same two points. If the points agree in XYZ and the two faces lie on distinct planes, the planes have a unique straight intersection. `roof-seam.ts` can use this join for a sliver of at most 0.1 m² and 0.1% of the roof area. The original and new pairs must cover the same area in the same place. Every face must then pass the full coverage checks again. This display adjustment excludes reviewed scenes, carried drawings, edits, branches, external edges and holes. Studio labels it and retains the uncertainty warning. [23 Carawa Street](/map?address=31896&studio=photo) is an example.
6. A missing graph on an aerial outline produces a level cap for context. A graph that fails the coverage check falls back to an estimated shape clipped to the outline. A level cap does not establish a flat roof. The photograph cannot establish absolute height on its own. Studio identifies default eave heights and estimates.

## Optional roof line review

The pitch junction viewer works in pixels. The wing valley detector works in metres. `wing_valley_spans.py` converts returning eaves to the viewer's frame, rejects paths across courtyard gaps and keeps the newer detector's valley suggestions in the review queue. Its scores are incompatible with the older automatic thresholds. The adapter checks those automatic additions and replacements are disabled before it offers suggestions. This route leaves the stored drawings, training data and model weights unchanged.

## Reproduce the checks

Run from the repository root with the local scene files and property register available.

```sh
task studio:surfaces -- --address 29790
task studio:surfaces
task studio:audit
task test:reviews
```

The first two commands are optional. They run the existing image-guided roof fitter on eligible unedited detections without planes, using the original image, outline, gaps and eave prior. Only results that pass the geometry and applicable drainage checks enter `data/roof-review-loop/address-surfaces-v1/`. The cache is separate from scene, feedback, review and training stores. A changed image, model, review revision, outline, holes or eave height invalidates the cached result. Existing feedback and annotated roof graphs take priority.

The read-only audit checks photo bytes and dimensions, compares map and model corners within 1 cm, checks each outline and courtyard edge against rendered triangles within 1 mm, and checks projected area within 0.01 m². It also checks the closed export geometry of each trace and saved alternative. These tolerances measure transfer between representations. A source outline can still miss an eave, and inferred pitch, ridge position and height need independent evidence for survey use.

With the web app and map services running, `task verify:journey` exercises address search, roof and canopy inspection, photo comparison, 3D controls, GLB downloads, snapshots and phone navigation. `task verify:platform` covers the public examples. Set `CHROME_PATH` to a compatible browser if needed.
