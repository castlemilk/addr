# Community illustrations

The December 2026 release contains 15,338 distinct prints. Australia, the eight states and territories and all 15,329 geographic localities have their own illustrations. Mooroolbark retains the first neighbourhood illustration. BrandBrain supplied the other 35 early prints and all 15,302 batch prints.

[Browse the gallery](https://addr-images.ben-ebsworth.workers.dev/) by locality name, state or ABS code. The [image guide](../../deploy/images/README.md) has sample downloads, checksums and instructions for working offline.

| [Bondi Beach, NSW](https://addr-images.ben-ebsworth.workers.dev/addr/community/landscapes/10463.webp) | [Docklands, Vic](https://addr-images.ben-ebsworth.workers.dev/addr/community/landscapes/20766.webp) | [Alice Springs, NT](https://addr-images.ben-ebsworth.workers.dev/addr/community/landscapes/70005.webp) |
| --- | --- | --- |
| ![Coastal illustration for Bondi Beach](../../public/addr/community/landscapes/10463.webp) | ![Waterfront illustration for Docklands](../../public/addr/community/landscapes/20766.webp) | ![Inland illustration for Alice Springs](../../public/addr/community/landscapes/70005.webp) |

## How the banner follows a place

Open a banner in [Community](http://127.0.0.1:3008/community) to see the full illustration. Each street and property inherits its locality’s scene and framing. Changing between Discussions, Updates and Topics keeps the same view. The illustrations are interpretations of the region. Keep them out of property reports, maps and evidence.

The [lookup](../../src/lib/community/landscapes.ts) uses the ABS locality code. [Perth in WA](http://127.0.0.1:3008/community?place=51230) and [Perth in Tasmania](http://127.0.0.1:3008/community?place=60503) have separate prints. The [crop list](../../src/lib/community/landscape-crops.json) records the earlier artwork and exceptions to full-width framing. Each pair in the [panorama index](../../src/lib/community/landscape-native.json) covers an inclusive, contiguous range of installed ABS codes.

If a future data release adds a locality before its artwork arrives, the app uses local geography and housing data to choose a shared scene. The code also fixes its framing for repeat visits. A missing banner falls back to the original Mooroolbark print and a missing search preview falls back to a pin. No page view calls a generation service.

## National batch collection

The first file covered [Zanthus](http://127.0.0.1:3008/community?place=51698) and [Zuytdorp](http://127.0.0.1:3008/community?place=51699). Both returned high quality 1536 × 512 WebPs. BrandBrain recorded 258 input and 1,070 output tokens for the pair, costing US$0.016696 against a US$0.019278 quote. The web versions together use 363,414 bytes, down from 2,437,150 bytes. The originals remain available for reframing.

After the pilot passed, 153 more files each supplied 100 scenes. All 15,302 requests succeeded on the first submission. The 154 receipts matched the BrandBrain workspace ledger. The figures below exclude earlier artwork and unrelated workspace activity.

| Measure | December 2026 collection |
| --- | ---: |
| Approved quotes including prompt allowance | US$148.258164 |
| Token usage | 2,018,585 input and 8,186,570 output |
| BrandBrain total with per-image rounding | US$127.848848 |
| Average per image | US$0.008355 |
| Unused allowance | US$20.409316 |

The average was 79.7% below the earlier individual quote. Both the Batch rate and the shorter frame contributed to the saving. The ledger measures usage against the organisation’s key. It cannot confirm the remaining OpenAI grant balance or final invoice.

The batch originals totalled 19.10 GB. The WebPs under `public` total 3.63 GB for those same locations, an 81% reduction. A second pass through the encoder reproduced every file byte for byte. At 864 × 288, mean greyscale structural similarity between each delivered image and the matching region of its source was 0.98589. This checks compression fidelity. It cannot measure geographic accuracy.

Serve the tracked files under `public` with the app. The [image resolver](../../src/lib/community/landscapes.ts) points the 15,302 batch prints at Cloudflare by default. The [Next configuration](../../next.config.ts) limits remote thumbnail requests to that host and directory. The full catalogue stays outside the browser bundle. For a completely local copy, restore the originals and set `NEXT_PUBLIC_ADDR_LOCAL_ART=1` before starting development or building.

## Earlier BrandBrain artwork

The two December 2026 groups used the BrandBrain MCP image tool with `openai/gpt-image-2.5-sunburst` on high. Docklands was the first visual check. Each provider image came back at 1536 × 1024. BrandBrain estimated US$0.04116 per image, US$1.11132 for the first 27 and US$0.32928 for the eight below. The eight ran as individual protected requests with one prompt per place and no retries. Check current prices, the paying organisation and available credit before approving further work.

| ABS code | Community | Visual reference |
| --- | --- | --- |
| 10463 | Bondi Beach NSW | [Ocean baths](https://www.sydney.com/destinations/sydney/sydney-east/bondi/attractions/bondi-icebergs) |
| 22086 | Point Cook VIC | [Cheetham Wetlands](https://www.parks.vic.gov.au/places-to-see/parks/point-cook-coastal-park) |
| 30379 | Brisbane City QLD | [Story Bridge](https://www.brisbane.qld.gov.au/transport-and-parking/transport-projects/story-bridge-renewal) |
| 40002 | Adelaide SA | [Elder Park rotunda](https://www.experienceadelaide.com.au/business-listings/elder-park/) |
| 51230 | Perth WA | [Elizabeth Quay](https://www.visitperth.com/venues/elizabeth-quay/) |
| 60276 | Hobart TAS | [Waterfront and fishing boats](https://www.discovertasmania.com.au/experiences/stories/top-seafood-experiences/) |
| 70005 | Alice Springs NT | [Heavitree Gap](https://northernterritory.com/sg/en/articles/top-free-things-to-do-in-alice-springs-and-surrounds) |
| 80038 | City ACT | [Northbourne Avenue light rail](https://www.accesscanberra.act.gov.au/driving-transport-and-parking/ride-share-taxis-and-hire-car/late-night-rideshare-zones) |

The brief called for a full-bleed Australian travel print with sunlit ochre, dark eucalyptus greens, blue-green distance and fine paper grain. Keep the subject in a horizontal band, weighted to the right, and leave labels and buttons to the app. No member content, address-level data or resident photos are needed. References for specific scenes include [Dove Lake](https://parks.tas.gov.au/explore-our-parks/cradle-mountain/dove-lake), [Hill Inlet](https://www.queensland.com/us/en/things-to-do/attractions/p-56b25fa02880253d74c47a7e-hill-inlet), the [National Carillon](https://visitcanberra.com.au/attractions/56b23aeb266140594567dbd6/national-carillon), [Quambee Reserve](https://www.maroondah.vic.gov.au/Explore/Parks-and-playgrounds/Parks-and-Facilities/Quambee-Reserve), [Heathmont Rail Trail](https://www.maroondah.vic.gov.au/Explore/Walking-routes-and-trails/Heathmont-Rail-Trail) and [Ultimo’s former tram sheds](https://powerhouse.com.au/stories/historic-powerhouse-ultimo-stage-one).

## Reframe existing artwork offline

1. Keep the original WebPs outside `public`, named by place key such as `VIC.webp` or `20766.webp`. Keep private project links and receipts separate from the application.
2. In `banners`, a number gives the top pixel for a full-width 1536 × 512 crop of an earlier 1536 × 1024 source. For a tighter 3:1 crop, specify `[left, top, width, height]` in original pixels. Use `nativeCrops` for exceptions to the full 3:1 panorama. The fifteen additional shared views under `details` use `[source key, left, top, width, height]`.
3. Run `node scripts/community-landscapes.mjs /path/to/originals /path/to/new-folder`. Append names such as `10463 22086` to export only those scenes. The script checks dimensions, keeps native resolution and writes WebPs to a new folder without network requests. Compare the outputs with `public/addr/community/landscapes/` and copy only the approved changes there.
4. Run `node scripts/test-community.mjs --register`, then build and [verify the community UI](community.md#verify-safely). Inspect wide and narrow layouts, including long names, the location picker and a failed image.

### Places that need a closer look

Check for borrowed landmarks when an Australian name also refers to a famous place overseas. Keep the original files so the framing can change without another generation charge.

- Bondi Beach cuts away generated lettering. City uses 1080 × 360 to keep a misplaced dome out of the view.
- Zanthus leaves out a mine tower we could not verify near the [railway siding](https://www.artc.com.au/uploads/OGW-30-12_Book.pdf#page=51).
- Forrest keeps the plain and leaves out a similar tower near the [airstrip and railway siding](https://www.epa.wa.gov.au/sites/default/files/PER_documentation/Cyclone%20Mineral%20Sands%20Project%20PER.pdf#page=10).
- Cundeelee keeps the ochre plain and the hills. The generated mining town was unverified. See [the WA Government’s account of the reserve](https://www.wa.gov.au/government/media-statements/Court%20Coalition%20Government/Aboriginal-community-starts-heritage-survey-of-sites-in-Cundeelee-Reserve-19990611).
- Indee keeps the scrub and ochre riverbank. The [regional map](https://library.dbca.wa.gov.au/static/FullTextFiles/021865.pdf#page=81) places Indee inland, so the port facilities are outside the crop.
- Lyalls Mill keeps the forest and water. The [State Library of WA collection](https://slwa.wa.gov.au/pdf/pictorial/BA579.pdf#page=8) documents timber work there. We could not verify the large stone building in the original image.
- Kookynie uses the winding tower to recall its gold rush. The caption links to the [Shire of Menzies heritage guide](https://www.menzies.wa.gov.au/kookynie.aspx).
- Pink Lake (WA) is a historical interpretation. The full print explains its former colour and links to the [Shire of Esperance study](https://www.esperance.wa.gov.au/council/projects/pink-lake-feasibility-study.aspx).
- Bunkers Hill keeps the view of the Ballarat region and leaves out an unverified survey monument.
- Hazelwood omits the prominent power station and its reflection. The [Hazelwood Rehabilitation Project](https://www.hazelwoodrehabilitation.com.au/engie/hazelwood/demolition) records the demolition of the station and chimneys.
- All four places called Stonehenge inherited the English monument. The NSW crop keeps the granite country described by [Glen Innes Severn Council](https://www.gisc.nsw.gov.au/Parks-and-Recreation/Stonehenge-Recreation-Ground). In Queensland, one crop keeps the plains and ranges described by [Barcoo Shire Council](https://www.barcoo.qld.gov.au/Visit-Barcoo/Stonehenge/About-Stonehenge) and the other keeps the hills and paddocks in the Toowoomba region. Tasmania keeps the distant water, trees and hills.
- Murputja – Nyapari leaves out a cluster of large red domes. The view shows the lightly wooded plain and hills described in the [Nyapari Community Structure Plan](https://plan.sa.gov.au/__data/assets/pdf_file/0004/786262/Nyapari_Community_Structure_Plan.pdf#page=20).

Coastal council names sometimes led to seascapes for inland places. To find likely cases, we compared blue areas in thumbnails with the snapshot’s distance to the coast and inspected each candidate. We also checked whether adjacent localities shared the outer boundary in the [ABS locality polygons](suburb-intelligence.md). Blue can be sky, distant hills, a river or a lake. Distance alone also picks up offshore islands.

The [crop list](../../src/lib/community/landscape-crops.json) contains 63 adjustments to the national batch. For example, [Ogilvie](http://127.0.0.1:3008/community?place=51177) focuses on the farm and windmill, and [Springlands](http://127.0.0.1:3008/community?place=32631) keeps the hills. Tighter crops have fewer pixels. For future plans, the prompt asks for an inland view beyond 10 km, with exceptions for water zones and island names. This is a visual cue only. The approved input files remain unchanged.

## Prepare an OpenAI Batch offline

The BrandBrain `generate_image` tool repeats one prompt for its `count` parameter. For distinct scenes the batch connector submits an [asynchronous OpenAI Images batch](https://developers.openai.com/api/docs/guides/batch) with a [24-hour completion window](https://developers.openai.com/api/reference/resources/batches/methods/create). The planner and collector below work entirely on local files. Neither reads credentials, sends requests or installs artwork.

1. Run `node scripts/community-landscape-batch.mjs plan .run/example-art --all` to plan the unillustrated places in a new release. To prepare a smaller sample, replace `--all` with space-separated ABS locality codes. Use a new folder for each plan. A full plan skips existing artwork and stops with `No unillustrated localities selected` when coverage is complete. The planner refuses illustrated, duplicated or unknown codes in an explicit selection. It groups up to 100 requests per JSONL file so the larger base64 replies stay manageable. The manifest records the suburb release, file hashes and estimated image output cost.
2. Review the prompts against local sources. They use public place names, council areas and broad physical or settlement cues. They can miss local landmarks, and a short 3:1 frame leaves little room to remove stray lettering. Verify a small native sample visually before scaling.
3. Keep each submitted file, its hash, provider batch ID and status together. Never submit overlapping plans. A `custom_id` matches a result to a request within one batch. It cannot prevent a second charge across separate submissions. Reconcile outstanding work before any further paid action.
4. After separately approved processing, run `node scripts/community-landscape-batch.mjs collect .run/example-review .run/example-art/batch-001.jsonl output.jsonl errors.jsonl`. Omit the error file if absent. Response order is immaterial. The collector rejects duplicate or unexpected IDs, changed requests, incorrect dimensions, corrupt images and repeated image bytes. Check the exit status and `review.json` for missing or failed places. Inspect successful images before adding any code to `banners`. No step automatically retries a failed request.

On 15 December 2026 the installed release had 15,302 localities using shared art. The [image calculator](https://developers.openai.com/api/docs/guides/image-generation#calculating-costs) estimated 535 output tokens for a high-quality 1536 × 512 image, versus 1,372 at 1536 × 1024. At the [Batch rates](https://developers.openai.com/api/docs/pricing?multimodal-image-pricing=batch) of US$15 per million image output tokens and US$2.50 per million text input tokens, the projected totals were about US$128 and US$320 respectively. Both include roughly 1.93 million prompt tokens estimated with `o200k_base`. Actual tokenisation, rates, retries and revisions can change the totals. The larger size allows more reframing.

## Run a reviewed plan through BrandBrain

Use a signed-in local BrandBrain MCP build with file export. Set `ADDR_BRANDBRAIN_MCP` to the absolute path to its `mcp/flow-orchestrator/dist/index.js`. The connector reads its own browser login. Keep the plan, exports and receipts in the ignored `.run/` folder. Never place an API key, OAuth token or project link in a public file.

1. Run `node scripts/community-landscape-brandbrain.mjs audit <plan-dir>`. This verifies every file, request, and locality and prints the manifest digest and per-file estimates in millionths of a US dollar. The local estimates use 535 output tokens per image and reserve one text token per prompt byte plus 64 for framing, rounded up per request. BrandBrain must return the same amounts, workspace, key, model, size, quality and count. OpenAI bills actual usage.
2. Record the approved scope privately in `<plan-dir>/brandbrain/approval.json`. Use `manifest_sha256` and `total_usd_micros` from the audit, `workspace_id`, `workspace_name`, `key_id` and `key_label` from BrandBrain, and the three-digit file number as `pilot`. The ID identifies the selected workspace key. It conveys no information about the remaining OpenAI credit. Check the caller has approved each specified file and the connector's spend ceiling is configured.
3. Run `node scripts/community-landscape-brandbrain.mjs estimate <plan-dir> 001` for a no-spend quote, substituting the pilot number. Each output line gives the file number and a JSON object with `quote_id` and `max_cost_usd`. For a fixed quote list, save `manifest_sha256` and a `quotes` object keyed by those three-digit numbers in `brandbrain/live-quotes.json`. The runner checks both values again on submission. Only the `submit` command initiates billable work. It rechecks the release and quote, records an exclusive intent before sending, and saves the project and batch IDs. Keep variation 1. Never change or remove an intent to retry.
4. Use `status <plan-dir> 001` to refresh an existing job. A lost submission response with a project ID is reconciled by looking up the original quote. If there is no project ID or the outcome remains unknown, reconcile in BrandBrain and OpenAI before taking any further paid action. `report <plan-dir>` summarises the local receipts without contacting either provider.
5. Use `export <plan-dir> 001` to stage the terminal results and `review.json` under `brandbrain/batch-001.review/`. Inspect the locality, composition, lettering and framing. After visual acceptance, `install <plan-dir> 001` writes browser WebPs to the local app, updates the native index and marks a completed pilot as reviewed. The [same encoder](../../scripts/community-landscape-webp.mjs) handles offline rebuilds. It keeps the originals private, encodes the lossless sources once at quality 86 (94 for tighter crops) and preserves finished lossy WebPs. Existing images with different bytes stop the import. The command never deploys the site.
6. Each subsequent command accepts explicit file numbers separated by spaces. Check progress, costs and failed IDs between groups. Failed requests keep their previous scene. To withhold individual successful images before installation, save a JSON array of their five-digit locality codes as strings in `brandbrain/batch-001.hold.json`, substituting the relevant file number. An unknown code, an already installed code or a hold on the pilot stops the import. Clear an accepted entry and run `install` again to add just that print. Verify the register and community pages again after installation.

## Original artwork

The built-in ImageGen tool created the original neighbourhood and six fictional portraits. The portraits share one three-column, two-row image. The order in `src/lib/community/model.ts` follows the image from left to right, starting with Maya. Member avatars are drawn separately in `src/components/community/Avatar.tsx`.

## `public/addr/community/neighbourhood.webp`

```
Create a single ultra-wide horizontal illustrated landscape panorama for a neighbourhood community forum's masthead. Landscape aspect ratio 3.5:1 or wider. Full bleed artwork ONLY, no UI, NO text, no letters, NO numbers or signage or badges. An original contemporary Australian travel poster illustration of a very leafy outer Melbourne neighbourhood spread across rolling distant hills with blue-green mountains. Direction: expressive screenprint cut-paper shapes, sunny late afternoon, subtle paper grain, crisply drawn details with elegant proportions, painterly and graphic rather than childish. Beautiful eucalyptus trunks and foliage in deep petrol green at the far right edge, mustard wattle, dark gum leaves. Charming cream weatherboard and brick bungalow cottages with warm burnt orange red tile roofs, verandahs and front-garden shrubs, telephone poles, nestled in greenery on the centre-right, a meandering road and a few colourful magentas. Two tiny cockatoos in flight against a warm butter-yellow sun. Misty layers of turquoise-blue hills. Sky very pale luminous pastel light mint blue toward ivory clouds. Main composition rule: everything visually interesting should cluster across the centre-right 65% of the wide image. LEFTMOST THIRD should be expansive OPEN LIGHT MINT SKY with clouds and ONLY low-lying hills hugging the very bottom edge at left, for a title we'll add separately. Hills and houses become larger as you travel to the right, foreground vegetation on right side creating depth. A richly detailed, authentic Australian suburb, premium editorial craftsmanship, avoid tourist attractions or famous landmarks. Important: panoramic, allows cropping top and bottom so houses and the horizon are in the central horizontal band of the canvas. No border.
```

## `public/addr/community/portraits.webp`

```
Produce a rectangular SPRITE SHEET of six original illustrated human portraits for an Australian community forum. Aspect ratio exactly 3:2 landscape. Six edge-to-edge solid-colour square tiles arranged as 3 equal columns by 2 equal rows in a precise orthogonal grid. NO gaps, margins, borders, dividers, lettering, hands, captions, frames, or circles. One large head and shoulders in each square, centred face, equal magnification. Heads fill about 73% of height, eyes a little above middle. All heads fully visible with a little breathing room. These will be cropped to round avatars. Exceptionally charming and stylish contemporary editorial portrait illustration, textured gouache / printmaking with confident loose dark ink linework, bold simple graphic blocks of flat colour, slightly exaggerated adult features, little rosy cheeks, modern and natural. Friendly and thoughtful warm expressions, different slight angles looking mostly toward viewer, natural smiles, distinctive silhouettes, legible small. These are fictional adults. Each has strong personality and nice clothes. Top left: young woman with dark wavy hair in a high messy bun, small earrings and a rust red sweater, cheerful, on warm apricot background. Top centre: mid-30s man, tan, round black glasses, dark short curly hair and short beard, denim jacket, laughing on soft sky-blue. Top right: woman with warm brown skin, dark bob with short fringe, gold hoops and mustard top, bright eyes against a pale lilac background. Bottom left: older man, white hair, stubble and glasses, plaid green shirt, on golden yellow. Bottom centre: woman in her forties with short auburn hair and freckles, cream and navy striped shirt, on mint green. Bottom right: young dark-skinned man with black curls and moustache wearing red baseball cap and forest green sweatshirt on coral pink background. Uniform concise style and scale for all. Strict equal grid. Full bleed. Original illustration, not photos, no text.
```
