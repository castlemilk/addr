# Data & model file management

This repo keeps **code, docs and small manifests in git; bulk data, model
weights and build outputs stay on disk only**. The `data/` tree (~81 GB) is
local pipeline state, produced by the pipeline and never by hand. It is safe to
regenerate, but it is not cheap to regenerate, so do not delete it casually.

## Public artwork and private research

The [image catalogue](../deploy/images/README.md) covers the public illustrations,
portrait sheet and scenario diagrams. A checkout includes 57 examples and fallback
assets. Cloudflare serves all 15,359 images, including the 15,302 additional locality
prints. The catalogue command uses an explicit list. It never walks the evidence
directories or uploads address photos.

Keep raw survey and training inputs, model weights, review bundles and generated
per-property reports on the research volume. The [research guide](roof-model-loops/README.md)
maps the local directories to the reproducible work and records how to resume
from an evaluated model. Ignoring a file preserves the local copy, but does
not provide a backup.

## Where it lives (since 2026-11-20)

The bulk data and model weights were moved off the internal disk onto the
external drive **`gamma-systems-1`** (TerraMaster SSD enclosure over USB4,
500 GB APFS volume, mounted at `/Volumes/gamma-systems-1`). Copies live at
`/Volumes/gamma-systems-1/addr/`, and the original paths in this repo are
**symlinks** into that copy, so scripts and tasks keep using the same relative
paths.

| Repo path | Now |
| :--- | :--- |
| Bulk datasets including `data/scenes`, `data/reviews`, `data/training`, `data/roof-network`, `data/roof-surface-images`, `data/vicmap`, `data/observations` and `data/infrastructure` | symlinks to the same paths under the SSD’s `addr/` directory |
| Selected experiments including `.run/eave-choice`, `.run/eave-junctions`, `.run/terrace-routing` and `.run/weak-ridges-v20` | symlinks into `/Volumes/gamma-systems-1/addr/.run/` |
| `.run/` itself, service logs, active jobs, `data/community`, `data/fieldwork-local` and `data/property-register` | internal disk |
| `data/imagery/<source>/` | the `*` folders with no tracked files are symlinks; each `provenance.json` is tracked and stays on the internal disk |
| `scripts/ml/models/sam3-hf/` | symlink → drive |
| `scripts/ml/training/vendor/` | symlink → drive |
| `scripts/ml/training/.venv/`, `.venv-sam3/`, `__pycache__/` | **internal disk only**; the venvs have hard-coded interpreter paths and would break on the drive, and `__pycache__` rebuilds |
| Git-tracked files | unchanged, internal disk |

### Roof inputs

Run `python3 -B -m scripts.ml.roof_storage` to check resolved locations without writing files. Add `--require data/scenes --require data/training` for a run that uses both. On 16 December the active `.run/roof-model-loop` and `.run/roof-redraw` directories were still local. Check their hashes when resuming. A missing mount can look like an empty cache. Never initialise a replacement directory at a dangling link.

`data/vicmap` on gamma-systems-1 and the optional raw aerial tile archive are separate. `python3 -B -m scripts.ml.roof_storage --tile-root` looks for a readable `vicmap/tiles.db` and returns its multi-provider root. An explicit `ADDR_VICMAP_TILE_ARCHIVE` points to the provider directory and takes precedence. Without it the resolver checks `gamma-systems-1/addr-tiles`, `gamma-systems-1/addr/addr-tiles` and then `gamma-systems-2/addr-tiles` under `/Volumes`. The last location still held the raw tiles on 16 December. For a replay verify the captured image hashes, even if a new archive is available. Keep Google imagery for visual review only.

Keep using the repository paths. New files under a linked directory go to the
SSD. New top-level runs still start locally. To list the links and spot missing
targets, run this from the repository root.

```sh
find data .run scripts/ml/models scripts/ml/training -maxdepth 2 -type l -lname '/Volumes/gamma-systems-1/addr/*' -exec sh -c '
  for link do
    if test -d "$link" || test -f "$link"; then echo "mounted $link"; else echo "missing $link"; fi
  done
' sh {} +
```

What this means in practice:

- **The drive must be mounted.** If it is unplugged or renamed, the symlinks
  dangle and tasks accessing the linked paths can fail with
  "no such file". Check with `ls /Volumes/gamma-systems-1/addr` before a run.
- **The symlinks are local to this Mac.** A fresh clone has none of this data,
  same as before the move.
- Git ignores the linked runs and most datasets through `.gitignore`.
  Additional imagery and model links are listed in this clone’s
  `.git/info/exclude`. Use `git check-ignore <path>` to check a new link.
- **To move a path back to the internal disk:** `rm <link>` then
  `tar -C /Volumes/gamma-systems-1/addr -cf - <path> | tar -C <repo> -xpf -`.
  Only do this with the drive mounted, and verify before removing the copy.

### Drive configuration

Set on `gamma-systems-1` on 2026-11-20 to keep it from indexing or logging
during bulk writes:

- Spotlight indexing off (`mdutil -i off`), `.metadata_never_index` marker, and the old `.Spotlight-V100` index removed.
- fseventsd `.fseventsd/no_log` created. Its existing journal files remain, since removing them needs root.
- Finder does not write `.DS_Store` to USB volumes (`DSDontWriteUSBStores`).
- Trash on the drive was emptied (about 140 GB; not recoverable).

Measured on the drive (cache bypassed with `F_NOCACHE`): sequential write
~1.2 GB/s, sequential read ~1.6 GB/s, random 4K read ~5.6k IOPS (p50 ~120 µs),
random 4K write ~3.2k IOPS (p50 ~190 µs). The link negotiates 40 Gb/s, so the
enclosure, not the link, appears to be the limit. Many-small-file copies are
much slower than large-file throughput: use `tar` pipes rather than `rsync`
from macOS (openrsync) for large trees.

## The rule

- `data/` — **everything is gitignored except `data/imagery/<source>/provenance.json`**.
  When you register a new teacher-imagery source, commit only its
  `provenance.json`; the tiles under the source folder stay local.
- `scripts/ml/models/` — ONNX weights (`*.onnx`, `*.data`) and the gated
  `sam3-hf/` snapshot are gitignored; small configs (`models/sam3/tokenizer*.json`)
  are tracked.
- `scripts/ml/training/` — the vendored SAM3 fork (`vendor/`) and the venvs
  (`.venv/`, `.venv-sam3/`) are gitignored; the pin lives in
  `sam3_mac/VENDOR.json`.
- `/bin/`, `/crmctl`, `/annotationctl`, `/annotation-server` — compiled Go
  binaries; rebuild, don't commit.
- `public/maplibre/`, `public/address-roofs.json`, `apps/annotation-web/dist/`,
  `deploy/annotation/node_modules/`, `.run/`, `.task/` — generated, gitignored.
- `docs/Roofline-extraction-from-orthophotos/` — a local clone of
  <https://github.com/tudelft3d/Roofline-extraction-from-orthophotos> kept for
  reference only (see README "TU Delft roofline port"). Re-clone on demand.
- `.serena/`, `.playwright-mcp/`, `.pnpm-store/`, `.claude/settings.local.json`,
  `*.ses` — agent/editor local state, gitignored.

## What's under `data/` and where it comes from

Top-level files:

| Path | What | Produced by |
| :--- | :--- | :--- |
| `australia_geo.db` | SQLite address/geo store used by the Go service (`DB_PATH`) | address ingestion / `task addresses` |
| `australia_tiles.mbtiles` | Overlay MVT archive: building + tree layers (`TILES_PATH`) | `task tiles` (`scripts.ml.pipeline --out`) |
| `australia_tiles_{dedup,iso,sam3,sam3f}.mbtiles` | Variant archives from refinement/dedup/isolation/SAM3 passes | e.g. `scripts.ml.refine_conflicts --in … --out …` |
| `*.db-shm`, `*.db-wal`, `*.mbtiles-shm`, `*.mbtiles-wal` | SQLite WAL sidecars | created/removed automatically by open handles — never commit or hand-edit |

Subdirectories:

| Path | What | Produced by |
| :--- | :--- | :--- |
| `scenes/` | Per-scene workspaces (`latest.json`, `review.json`, `models/`, imagery) — the core review corpus | scene capture/extract tasks (`scripts.ml.scene_*`) |
| `scene-batches/` | Named batches of scenes for bulk runs | `scripts.ml.scene_batch` |
| `scene-parcels/` | Frozen parcel snapshots keyed by content hash (with `.lock` files) | parcel fetch in scene/address tasks |
| `scene-parcel-alignment/` | Per-scene parcel alignment results | `scripts.ml.parcel_align` |
| `scene-self-reviews/` | Self-review run outputs | `scripts.ml.scene_self_review` |
| `suburbs/` | Per-suburb run state: boundary, active.json, confidence.sqlite, capture imagery | suburb expansion tasks (`scripts/ml/after_house_expansion.sh` etc.) |
| `imagery/` | Teacher/ortho imagery caches per source. **Only `provenance.json` is tracked** | imagery fetch tasks; `task eyes:teacher-*` |
| `property-register/analysis.sqlite` | Derived site geometry, ground availability, street and planning evidence, release digests and area corrections | [`task property:analysis`](design/site-explorer.md#build-and-verify) after building the source registers |
| `property-register/analysis-local.sqlite` | Optional private flood study and derived intersections, kept local with its source bundle | [Reviewed study import](design/site-explorer.md#optional-local-study) |
| `elevation/` | Elevation sources; `linz-chc-1m/` is the LINZ 1 m DSM/DEM tile cache (CC BY 4.0, sha256-verified vs STAC) | `task eyes:teacher-elevation` (`raw/`, `derived/`, `depth/` hold other fetched rasters) |
| `reviews/` | Review outputs: performance reports, contact sheets, eyes/ ledgers, edit diffs | `task perf`, `task eyes:*`, review-cycle tasks |
| `references/` | Human/agent reference bundles: `eyes-checkpoints/CP*`, roof-checkpoint snapshots, probe images | checkpoint publish (`task eyes:checkpoint`) and eyes tasks |
| `cohorts/` | Named scene cohorts (`roof_training_250.json`, `suburban_benchmark.json`) | curated lists consumed by eval/training tasks |
| `experiments/` | Experiment run dirs (config + report + per-scene results) | `scripts.ml.scene_experiment` |
| `training/` | Exported training datasets (corrections.jsonl, images, splits) | `task training:export`, `scripts.ml.export_training` |
| `roof-review-loop/` | Roof review loop state (active.json, inspections, equipment) | `scripts.ml.roof_review_loop` |
| `address-evidence/` | Address-verification evidence (Vicmap joins, decision logs) | `scripts.ml.address_*` |
| `annotation-snapshots/` | Frozen annotation mirrors | `scripts/annotation_snapshot.py` |
| `fieldwork-sync/` | Push receipts/mirrors for the hosted Fieldwork service | `task fieldwork:*` |
| `sam3-review/` | SAM3 proposal previews + report | `task sam3:review` (`scripts.ml.sam3_review --out`) |
| `harness/` | Harness² case snapshots and runs | `task harness:*` |
| `previews/` | Tile-preview renders | `task tiles -- --preview-dir data/previews` |

Regeneration: every row above is pipeline output. The exact producer is the
`task` line in `Taskfile.yml` — search the desc fields for the directory name.
Nothing under `data/` needs a backup beyond the pipelines that made it; the
exception is human review effort inside `data/scenes/*/review.json` and
`data/references/` — export those (`task fieldwork:review:pull`, checkpoint
publish) before wiping.

## Model weights

| Location | What | How to get |
| :--- | :--- | :--- |
| `scripts/ml/models/*.onnx` | Segmentation/depth weights (dinov3s_buildings, geobase_unet, segformer_b0, depth_anything_v2_small, sam3 int8) | `task models -- --presets hot-buildings` or `scripts.ml.fetch_models` |
| `scripts/ml/models/sam3/` | SAM3 tokenizer/config — tracked; weights live alongside as ignored `*.onnx`/`*.data` | `fetch_models` sam3 preset |
| `scripts/ml/models/sam3-hf/` | Gated Hugging Face SAM3 snapshot (requires HF auth) | `scripts/ml/training/sam3_mac/fetch_weights.sh`; pin + license notes in `scripts/ml/training/sam3_mac/VENDOR.json` |
| `scripts/ml/training/vendor/` | Vendored SAM3 fork + local patches (`sam3_mac/patches/`) | `sam3_mac` setup scripts; pin in `VENDOR.json` |
| `data/training/`, `data/harness/` | Local fine-tune/eval outputs (never raw weights in git) | training tasks |

## Binaries

| Path | Rebuild |
| :--- | :--- |
| `bin/geoserver` | `task build` (`go build -trimpath -o bin/geoserver ./cmd/server`) |
| `bin/annotate`, `bin/annotation-migrate` | `go build -o bin/<name> ./cmd/<name>` |
| `crmctl`, `annotationctl`, `annotation-server` | `go build -o <name> ./cmd/<name>` (usually run via `go run` / task) |

## Checking what's ignored

`git status --ignored` shows what each rule catches. To confirm a new dump
directory is covered: `git check-ignore -v data/<dir>/somefile`.
