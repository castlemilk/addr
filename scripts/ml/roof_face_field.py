"""Infer and group the visible surface directions in the original aerial frame."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage
from scipy.special import expit

from .direct_valley_inference import VIEWS, sample, session
from .direct_valleys import REGISTRATION, inputs, roof_chip

WEIGHTS = REGISTRATION.with_name("roof-faces-v32.onnx")


@dataclass
class Field:
    maps: np.ndarray
    mask: np.ndarray
    origin: np.ndarray
    step: float
    metres: float

    def source(self, xy):
        return np.asarray(xy) * self.step + self.origin

    def local(self, xy):
        return (np.asarray(xy) - self.origin) / self.step

    def at(self, k, xy):
        return sample(self.maps[k], self.local(xy))


def infer(photo, roof, g):
    chip, origin, step = roof_chip(photo, roof, g)
    crops = []
    for transpose, fy, fx in VIEWS:
        v = chip.swapaxes(0, 1) if transpose else chip
        crops.append(v[:: -1 if fy else 1, :: -1 if fx else 1])
    fields = session(WEIGHTS).run(["fields"], {"roof": inputs(crops)})[0]
    for i, (tr, fy, fx) in enumerate(VIEWS):
        v = fields[i, :, :: -1 if fy else 1, :: -1 if fx else 1].copy()
        if fx:
            v[0] *= -1
        if fy:
            v[1] *= -1
        if tr:
            v = v.swapaxes(1, 2)
            v[[0, 1]] = v[[1, 0]]
        fields[i] = v
    result = fields.mean(0)
    result[3:] = expit(result[3:])
    ratio = chip.shape[0] / result.shape[-1]
    mask = cv2.resize(chip[..., 3], result.shape[-2:][::-1], interpolation=cv2.INTER_AREA) >= 127
    return Field(result, mask, origin + (ratio - 1) / 2 * step, step * ratio, step * ratio * g)


def dominant_slopes(field, policy):
    normals = np.moveaxis(field.maps[:2], 0, -1)
    interior = ndimage.binary_erosion(field.mask)
    values = normals[interior] if interior.sum() >= 8 else normals[field.mask]
    if len(values) < 2:
        return np.zeros((*field.mask.shape,), dtype=np.int32)
    # Estimate density in slope space, independently of image orientation. A
    # broad continuous transition across a fold must not become a narrow face.
    band = policy["slopeBandwidth"]
    axis = np.linspace(-1.6, 1.6, 65)
    hist = np.histogram2d(*values.T, bins=[axis, axis])[0]
    density = ndimage.gaussian_filter(hist, band / 0.05)
    best = np.argwhere(
        (density == ndimage.maximum_filter(density, size=5))
        & (density >= max(0.04, density.max() * 0.018))
    )
    if not len(best):
        best = np.array([np.unravel_index(np.argmax(density), density.shape)])
    centers = axis[best] + 0.025
    distance = ((normals[..., None, :] - centers) ** 2).sum(axis=-1)
    labels = distance.argmin(axis=-1)
    # ICM on four neighbours. High fold probability weakens the smoothness
    # across the crease. Colour texture alone never splits a common plane.
    penalty = policy["smoothness"] * (1.2 - np.max(field.maps[3:6], axis=0))
    for _ in range(4):
        cost = distance.copy()
        for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            adjacent = np.roll(labels, (dy, dx), axis=(0, 1))
            cost -= penalty[..., None] * (adjacent[..., None] == np.arange(len(centers)))
        labels = cost.argmin(axis=-1)
    # Remove small isolated islands by extending their actual neighbours.
    keep = np.zeros_like(field.mask)
    min_cells = max(5, policy["minAreaM2"] / field.metres**2)
    for i in np.unique(labels[field.mask]):
        comp, count = ndimage.label((labels == i) & field.mask)
        large = np.bincount(comp.ravel(), minlength=count + 1) >= min_cells
        large[0] = False
        keep |= large[comp]
    if not keep.any():
        return np.zeros_like(labels)
    nearest = ndimage.distance_transform_edt(~keep, return_distances=False, return_indices=True)
    return labels[tuple(nearest)]
