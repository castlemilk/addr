# Roof research archive

Use this guide to locate the evidence for a model decision and repeat the comparison
on an authorised machine. Git contains the implementation, evaluation code, source
notes and written summaries. Local reports, labelled images, trained weights and
individual reviewer records stay with the research archive. The
[public artwork library](../../deploy/images/README.md) contains no images from it.

## Last recorded decision

The 22 December 2026 canopy study retained the existing model. With the frozen
candidate from the previous study, the final selector still missed 42 of 56 human
edits, including all 24 multi-region cases. It preserved 134 of 134 accepted
controls. The first learned selector introduced two false additions on those
controls. The final version removed them without recovering another target.
The 24 are included in the 56. The comparison counted a miss when the maximum
boundary error exceeded 35 cm.

These results describe repeated development comparisons. They cannot establish
accuracy on unseen roofs. The next study should separate physical eaves, lower
covers and the roof portion assigned to each property using independent views on
new tiles. Keep uncertain joins for human review.

The archived sources are `2026-12-22-surface-roles.md` and
`2026-12-22-canopy-spans.md` in this directory. The latter records parent
`02a7736c744ec61eb20d016032173f670e2ef94d91f68ab19049f434e4bc085f`.
Check for a newer completed decision before continuing. An empty run template
or a more recent draft cannot establish a new baseline.

## What lives where

| Local path from the repository root | Contents and purpose |
| --- | --- |
| `docs/roof-model-loops/` | Dated decisions and matching folders with plans, split records, predictions, scores and visual reviews |
| `docs/mooroolbark-residential/` | Property studies, rollout reports, survey comparisons and corrections. The two previously versioned application inputs remain in Git. |
| `docs/mooroolbark-brice91/` and `docs/mooroolbark-commercial-blind/` | Commercial review evidence and independent assessments |
| `scripts/ml/data/` | Fitted models, arrays and review outputs used by the training and replay tools |
| `scripts/ml/experiments/roof_benchmark/*.json` | Benchmark cohorts, school and land-use references, holdout and neighbour manifests |
| `scripts/ml/tests/fixtures/` | Local survey crops, point arrays and their case records. Restore the matching version before the full Python regression suite. |
| `data/` and `.run/` | Captures, reviews, cached inputs and working outputs. Check the [storage map](../data-and-models.md) before moving or regenerating anything. |

Paths in older reports that point into these directories refer to the local
archive. A clone contains neither the labelled evidence nor a backup of it.
Do not replace missing survey inputs with an illustration, regenerate a holdout
from current reviews or publish signed Fieldwork links.

## Replay a recorded decision

Use a provisioned Cuttlefish rig with the matching research archive. Check
the [model loop](../../.opencode/skills/addr-roof-model-loop/SKILL.md) and
[run template](../../.opencode/skills/addr-roof-model-loop/assets/iteration.md).
Confirm the parent digest, original imagery hashes, training and validation
split and control set from the archived plan before running its replay.

```sh
python3 -B -m scripts.ml.roof_storage --require data/training --require data/scenes
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
scripts/ml/training/.venv/bin/python -B -m scripts.ml.training.replay_canopy_spans
scripts/ml/training/.venv/bin/python -B -m scripts.ml.training.finish_canopy_spans
```

The December run uses `canopy-spans/plan.md`, `split.json`, `results.json`
and `local.csv` in its local bundle. Preserve sealed predictions before scoring.
If the parent, input hashes or counts differ, resolve the mismatch first.
Record the new decision, changes to controls and remaining uncertainty in the
archive. Update this summary only after review. Keep human decisions separate
from agent assessments.

## Benchmarks and review records

The Melbourne comparison covered 44 properties across five building uses.
The proposed 600-site follow-up would reserve 60 training sites, 20 development
sites and 40 blind checks per use. The proposed split is a plan. Keep sites
used for debugging separate from any future blind evaluation.

The following files live under `docs/` in the local archive. They hold case
links, individual assessments and drafts that do not belong in public Git.

| Question | Archived source |
| --- | --- |
| How were the 44 properties selected and evaluated? | `melbourne-roof-benchmark-2026-11-20.md` and `roof-object-pilot-2026-11-20.md` |
| How did an address close-up change the attached garage outline? | `model-house-27-cambridge-2026-11-20.md` |
| How did the commercial review distinguish a shared roof from each shop? | `mooroolbark-commercial-roof-review-2026-11-21.md` and `mooroolbark-commercial-corrections-2026-11-21.md` |
| What did the replay establish about the proposals? | `mooroolbark-training-loop-2026-11-21.md` |
| What should be sampled or measured next? | `roof-model-fieldwork-roadmap.md` and `roof-training-backlog.md` |

The [Mooroolbark summary](../mooroolbark-confidence.md) describes the review
categories. An AI assessment does not authorise a new human label or promote a
proposal to training data.

## Roof network review

In Scenes, open **Compare ridge and valley drawings** on a complete capture.
The 24 November rollout recorded 15,586 inspectable drawings from 21,088
observations. Of the observations, 4,822 needed a wider image. A junction
describes where lines meet in plan view. Pitch and peak height require
registered elevation evidence.

On a provisioned rig, `task property:roof-network:check` runs frozen regressions,
`task property:roof-network:score` evaluates the existing benchmark and
`task verify:scene-roof-network` exercises the reviewer. The independent check
uses `task property:roof-network:blind-score` with authorised read access to
Fieldwork. Pending or rejected drawings stay separate from the scored set.
See `docs/mooroolbark-residential/roof-network-rollout/README.md` and the
[benchmark records](#benchmarks-and-review-records) in the archive.
