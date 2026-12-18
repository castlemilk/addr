# Addr roof-object rotation audit (proposal-only)

Evidence scope: CPU synthetic control, not 360°-JEPA training and not production rooftop segmentation.
[360°-JEPA (arXiv v2)](https://arxiv.org/abs/2612.22573) aligns physically corresponding rays from rotations about a fixed camera center;
Addr's current overhead model uses finite orthorectified image chips, not equirectangular panoramas.
This sidecar borrows only the measurable idea: compare the same visible region under a known reversible transform.

Run from repo root in an environment with its existing NumPy, SciPy and Pillow:
```sh
python -m unittest -v experiments.rooftam.tests.test_object_rotation_audit
python -m experiments.rooftam.object_rotation_audit
```
The demo compares an exact synthetic match (paired mask IoU 1.0), a one-pixel shift (0.8),
two matching-but-wrong synthetic predictions (1.0 across views, no reference match), and too little visible support (abstain; no score).
No data/models are downloaded by the demo or tests.

Integration point: in scripts/ml/roof_objects.py the existing SAM3 text detector encodes an ortho tile once,
prompts at 0.45 for solar panel and skylight, converts each mask to polygons, then applies area, roof
overlap and duplicate rules. The optional sam3_proposals adapter can wrap the very same detector on a
permissioned **small, local** cohort before polygons are fitted. It is not called from existing code.
Its image-only runtime computes one encoding per view; four views add work and cannot inherit the
paper's inference-cost claim. The RoofTAM whole-roof mask/EdgeTAM bench is a different target and must not
be cited as rooftop-object accuracy. Class semantics are the current candidates (e.g. solar array),
not hidden structures or individual panel counts.

Use run_same_raster with an explicit native valid-pixel mask. Never compare two acquisitions merely
because their tiles share a name. Inverse map to native pixel centres exactly; do not reuse those
indices for polygon edges. Trim to common support and withhold objects with less than 80% support;
use a same-class, one-to-one mask match, default IoU threshold 0.5, and keep misses, duplicates,
low support and no detections distinct. Paired summaries include a separate count for each target kind. Score and consistency are independent and uncalibrated.
Optional reference instances are independent human-reviewed masks; predictions are paired without them.
Supply the class-complete reviewed kinds explicitly, even for a verified no-object reference.
Do not score unreviewed classes or classes with an undercovered reference in that pair.
Do not turn synthetic fixture correspondence or confident agreement into labels.

On authorized real validation: compare the current canonical single-pass output, naive rotates
without coordinate alignment as a negative control, and exact-mapped agreement as a review-routing
signal, all with the same model/thresholds/crops and approved class-complete ground truth where available.
Freeze separate property and geographic groups; include no-object roofs and solar-versus-fixture confusions,
report object precision and recall by class and size, failed detections at visible support, mask IoU,
review-withhold rates, and cost per tile. Keep training, production geometry, Fieldwork records and
user-visible facts unchanged. Do not use a class/change proposal as confirmation of property facts.
