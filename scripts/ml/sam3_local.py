"""Recheck a whole-image SAM3 mask on a square crop of the original pixels."""
from __future__ import annotations

import math

import numpy as np

from .sam3 import Sam3Proposal


def square_crop(bounds, image_size, padding):
    """Half-open native pixel edges. Shift at frame edges without stretching the crop."""
    if not math.isfinite(padding) or not 0 < padding <= 1:
        raise ValueError('Padding must be a positive fraction at most 1')
    width, height = image_size
    x0, y0, x1, y1 = bounds
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError('Seed bounds must lie inside the image')
    side = math.ceil(max(x1 - x0, y1 - y0) * (1 + 2 * padding))
    if side > min(width, height) or (side, side) == image_size:
        return None
    left = min(max(0, (x0 + x1 - side) // 2), width - side)
    top = min(max(0, (y0 + y1 - side) // 2), height - side)
    return left, top, left + side, top + side


def refine_proposal(image, seed, segmenter, prompt, *, padding, threshold, max_proposals):
    """Choose by overlap with the detector seed; retain the seed on inconclusive evidence."""
    mask = np.asarray(seed.mask, dtype=bool)
    width, height = image.size
    if mask.shape != (height, width):
        raise ValueError('Whole-image mask must match the native image grid')
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return seed, {'status': 'empty_seed'}
    bounds = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    crop = square_crop(bounds, image.size, padding)
    audit = {'seed_xyxy': bounds, 'crop_xyxy': crop}
    if crop is None:
        return seed, {**audit, 'status': 'insufficient_context'}
    left, top, right, bottom = crop
    chip = image.crop(crop)
    features = segmenter.encode_image(chip)
    proposals = segmenter.proposals(features, prompt, chip.size, threshold=threshold, max_proposals=max_proposals)
    seed_crop = mask[top:bottom, left:right]
    best, best_rank = None, (0., 0.)
    best_overlap = 0.
    for proposal in proposals:
        local = np.asarray(proposal.mask, dtype=bool)
        if local.shape != seed_crop.shape:
            raise ValueError('Local mask must decode on the native crop grid')
        overlap = np.count_nonzero(local & seed_crop) / np.count_nonzero(local | seed_crop)
        best_overlap = max(best_overlap, overlap)
        if overlap < .5:
            continue
        # A crop seam can slice through a roof or crown. The actual image edge
        # is shared evidence in both runs and may legitimately truncate it.
        if ((left > 0 and local[:, 0].any()) or (right < width and local[:, -1].any())
                or (top > 0 and local[0].any()) or (bottom < height and local[-1].any())):
            continue
        rank = (overlap, proposal.score)
        if rank > best_rank:
            best, best_rank = proposal, rank
    audit.update(local_proposals=len(proposals), best_mask_iou=float(best_overlap))
    if best is None:
        return seed, {**audit, 'status': 'crop_cut' if best_overlap >= .5 else 'no_local_match'}
    full = np.zeros_like(mask)
    full[top:bottom, left:right] = best.mask
    bx0, by0, bx1, by1 = best.box
    full_box = ((left + bx0 * chip.width) / width, (top + by0 * chip.height) / height,
                (left + bx1 * chip.width) / width, (top + by1 * chip.height) / height)
    return Sam3Proposal(full, best.score, full_box), {
        **audit, 'status': 'matched', 'mask_iou': float(best_rank[0]), 'local_score': float(best.score),
    }
