# Public image library

[Open the gallery](https://addr-images.ben-ebsworth.workers.dev/) to browse the artwork,
filter by state and download the original web files. A search has its own link.
Try [Perth in two states](https://addr-images.ben-ebsworth.workers.dev/?q=Perth)
or [SAL 51698 in WA](https://addr-images.ben-ebsworth.workers.dev/?q=51698&state=WA).

The [published catalogue](https://addr-images.ben-ebsworth.workers.dev/manifest.json)
maps each root-relative path to its exact byte count and SHA-256. Locality rows
also have `sal`, `name` and `state`. Keep the five-digit ABS code as a string.
The [committed catalogue](manifest.json) pins the expected bytes for this checkout.
The [generation notes](../../docs/design/community-illustrations.md) cover sources,
review, framing and costs. Illustrations must stay separate from dated property evidence.

## Reference files

| Use | Open the original | Local copy |
| --- | --- | --- |
| National cover | [Australia](https://addr-images.ben-ebsworth.workers.dev/addr/community/landscapes/AU.webp) | [AU.webp](../../public/addr/community/landscapes/AU.webp) |
| State | [Victoria](https://addr-images.ben-ebsworth.workers.dev/addr/community/landscapes/VIC.webp) | [VIC.webp](../../public/addr/community/landscapes/VIC.webp) |
| Early locality | [Docklands, Vic](https://addr-images.ben-ebsworth.workers.dev/addr/community/landscapes/20766.webp) | [20766.webp](../../public/addr/community/landscapes/20766.webp) |
| National batch | [Zanthus, WA](https://addr-images.ben-ebsworth.workers.dev/addr/community/landscapes/51698.webp) | Restore on demand |
| Batch with a caption | [Pink Lake, WA](https://addr-images.ben-ebsworth.workers.dev/addr/community/landscapes/51248.webp) | Restore on demand |
| Local fallback | [Mooroolbark, Vic](https://addr-images.ben-ebsworth.workers.dev/addr/community/neighbourhood.webp) | [neighbourhood.webp](../../public/addr/community/neighbourhood.webp) |
| Six avatars | [Portrait sheet](https://addr-images.ben-ebsworth.workers.dev/addr/community/portraits.webp) | [portraits.webp](../../public/addr/community/portraits.webp) |
| Property example | [House](https://addr-images.ben-ebsworth.workers.dev/addr/property.webp) · [Aerial illustration](https://addr-images.ben-ebsworth.workers.dev/addr/aerial.webp) | [WebPs](../../public/addr/) |
| Scenario diagrams | [Flood](https://addr-images.ben-ebsworth.workers.dev/addr/scenarios/flood.svg) · [Wind](https://addr-images.ben-ebsworth.workers.dev/addr/scenarios/wind.svg) · [Heat](https://addr-images.ben-ebsworth.workers.dev/addr/scenarios/heat.svg) | [SVGs](../../public/addr/scenarios/) |

## Restore images

The 15,359 files total 3,639,641,192 bytes. Git includes the first 27 locality
prints, the country and eight region prints, 15 supporting scenes, portraits,
two property illustrations and three SVGs. The other 15,302 WebPs load directly
from Cloudflare. The thumbnail optimiser can fetch only the landscape path on the
[configured host](../../src/lib/community/artwork.json). Neither the browser nor
the restore tool needs a Cloudflare token or a suburb database.

From the repository root, use the project's Node version. Check the catalogue
and installed files offline, restore a specific WebP, or download the full set.

```sh
node deploy/images/catalogue.mjs check
node deploy/images/catalogue.mjs restore /addr/community/landscapes/51698.webp
node deploy/images/catalogue.mjs restore
```

The restore command accepts multiple exact catalogue paths and skips verified copies.
It stops on a changed local original, a redirect, an HTTP error or a mismatch.
Inspect the named file before moving it aside. Repeating the command reuses
completed downloads. For fully offline delivery, restore all files, then set
`NEXT_PUBLIC_ADDR_LOCAL_ART=1` in the environment before starting or building
the app. Include `public` with the server output in either mode.

## Maintain the library

1. Use the approved artwork collection and the matching suburb release. Update the
   [early prints](../../src/lib/community/landscape-crops.json) or the
   [national ranges](../../src/lib/community/landscape-native.json) after review.
   Mooroolbark (`21755`) uses the neighbourhood file. Do not introduce a second copy.
2. Run `node deploy/images/catalogue.mjs inventory` from the root to refresh
   the manifest. This reads the active register from `data/suburbs` or
   `ADDR_SUBURBS_DIR`. It rejects missing localities, unknown numbered prints
   and duplicate images. Inspect the diff and any new attribution before publishing.
3. Use a fresh staging directory for each publication. Move an existing
   `.run/addr-images/site` aside first. Run `node deploy/images/catalogue.mjs stage`.
   It checks every file against the pinned manifest and copies only the listed
   assets, gallery files, manifest and `_headers`. No provider receipts, worker
   credentials, research imagery or private register data belong there.
4. Use the approved Cuttlefish release environment with Wrangler from
   `deploy/annotation/package-lock.json`. Review `deploy/images/wrangler.jsonc`
   and the target account first. Run `deploy/annotation/node_modules/.bin/wrangler deploy -c deploy/images/wrangler.jsonc --dry-run`.
   With publication approval, run the same command without `--dry-run`. Only
   `addr-images` receives assets. It has no application code or storage bindings.
5. Compare the public manifest to the committed copy and verify a local and a
   batch image against their hashes. Check the gallery on a phone and desktop,
   a missing path (404), CORS, the WebP media type and the fallback behaviour.
   Retain the previous version and its original files until verification finishes.
   To revert a bad publication, restore the previous `addr-images` version and
   its matching manifest together.

The public URLs are stable, so give cached files time to expire after a
replacement. The [header rules](_headers) set one day for artwork and five
minutes for the catalogue. An older checkout may reject a replaced file.
Use the archived original that matches that revision. Never bypass verification.
