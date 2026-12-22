"""Replay the copied, rewritten and fine-tuned weights with identical validation inputs and decoding."""

import copy
import hashlib

import cv2
import numpy as np
import torch

from ..scene_training import atomic_json
from .evaluate_roof_crests import CLASSES, OUT, THRESHOLDS, frozen, model, operating_scores, read
from .prepare_roof_crests import WORK, jobs, roof_cases
from .train_roof_crests import (
    SEED,
    Dataset,
    Release,
    edit_head,
    parent,
    rewrite_filters,
    state_hash,
)


class Native:
    def __init__(self, net):
        self.net = net.cpu().eval()

    def run(self, names, inputs):
        with torch.inference_mode():
            return [t.numpy() for t in self.net(torch.from_numpy(inputs["roof"]))]


def compare():
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    engine, card = frozen()
    receipt = read(WORK / "fit.json")
    base, _ = parent()
    copied = edit_head(copy.deepcopy(base))
    if state_hash(copied) != receipt["initialCopiedState"]:
        raise ValueError("Copied starting tensors differ")
    train = Dataset("train")
    if train.receipt() != receipt["train"]:
        raise ValueError("Fitting material changed")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    rewrite = copy.deepcopy(copied).to(device)
    rewrite_filters(rewrite, train, device, np.random.default_rng(SEED))
    del train
    names = {
        0: "ridge centre",
        1: "ridge shaft",
        2: "ridge tip",
        8: "hip centre",
        9: "hip shaft",
        10: "hip tip",
        16: "summit",
    }
    archive = OUT / "weight-edits.json"
    if state_hash(rewrite) != receipt["afterKernelEdit"] and archive.exists():
        # The fitting accelerator can round a final bit differently. Replay the frozen coefficients.
        with torch.no_grad():
            for edit in read(archive)["filterCoefficients"]:
                j = edit["output"]
                rewrite.head.weight[j, :, 0, 0].copy_(
                    rewrite.head.weight.new_tensor(edit["edited"])
                )
                rewrite.head.bias[j] = edit["biasAfter"]
    if state_hash(rewrite) != receipt["afterKernelEdit"]:
        raise ValueError("Could not reproduce the seven supervised tensor edits")
    kernels = [
        dict(
            output=j,
            purpose=purpose,
            copied=copied.head.weight[j].detach().flatten().tolist(),
            edited=rewrite.head.weight[j].detach().flatten().tolist(),
            biasBefore=copied.head.bias[j].item(),
            biasAfter=rewrite.head.bias[j].item(),
        )
        for j, purpose in names.items()
    ]
    variants = dict(
        copied=Native(Release(base, copied)),
        sevenEdits=Native(Release(base, rewrite)),
        fineTuned=engine,
    )
    # Use every twelfth validation roof by a stable hash, independent of image or annotations.
    rows = {v: np.zeros((3, len(THRESHOLDS), 3), dtype=int) for v in variants}
    ids = []
    for job in jobs("validation"):
        for ident, im, roof, g, refs, _, _ in roof_cases(job):
            uid = job[1] + "/" + ident
            if int.from_bytes(hashlib.sha256(uid.encode()).digest()[:4], "big") % 12:
                continue
            for name, runtime in variants.items():
                cand = model.candidates(im, roof, g, runtime)
                rows[name] += operating_scores((refs, cand, g))
            ids.append(uid)
    summary = {}
    for name, counts in rows.items():
        summary[name] = {}
        for index, kind in enumerate(CLASSES):
            scores = counts[index]
            f1 = 2 * scores[:, 2] / np.maximum(1, scores[:, 0] + scores[:, 1])
            at = np.flatnonzero(np.isclose(THRESHOLDS, card["thresholds"][kind])).item()
            n, p, m = map(int, scores[at])
            summary[name][kind] = dict(
                marked=n,
                drawn=p,
                matched=m,
                unmatched=p - m,
                f1=round(float(f1[at]), 5),
                bestF1AcrossThresholds=round(float(f1.max()), 5),
            )
    atomic_json(
        OUT / "weight-edits.json",
        dict(
            checkpointSha256=card["checkpointSha256"],
            roofs=len(ids),
            area="Fixed subset of calibration geography",
            ids=ids,
            measurement="Each class before cross-class suppression at the registered operating threshold",
            thresholds=card["thresholds"],
            stages=summary,
            filterCoefficients=kernels,
        ),
    )
    print(len(ids), summary, flush=True)


if __name__ == "__main__":
    compare()
