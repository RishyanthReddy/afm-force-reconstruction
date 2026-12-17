"""Disjoint training and scoring for within-scan comparisons."""

import numpy as np
from scipy.signal import resample

from .metrics import errors, passed
from .sampling import reconstruct


def compare(pilots, test, k):
    for adaptive in (False, True):
        cols, p = reconstruct(pilots, test, k, adaptive)
        e = errors(test, p)
        yield ("adaptive" if adaptive else "uniform"), cols, p, e


def map_predictions(x, side, k, adaptive):
    """Return the forward map predictions. Input rows are forward then reverse."""
    if x.shape[0] != 2 * side**2:
        raise ValueError("Expected both raster directions")
    ids = np.arange(2 * side) * side + np.random.default_rng(114).integers(
        0, side, 2 * side
    )
    alt = ids // side * side + (ids + 1) % side
    y = np.empty_like(x[: side**2])
    for a, b in [(ids, np.setdiff1d(np.arange(side**2), ids)), (alt, ids[:side])]:
        _, y[b] = reconstruct(x[a], x[b], k, adaptive)
    return y


def fourier(test, offset):
    obs = test[:, offset::2]
    pred = np.roll(resample(obs, test.shape[1], axis=1), offset, axis=1)
    pred[:, offset::2] = obs
    return passed(errors(test, pred)).mean()


def paired_counts(x, side, k):
    """Tally paired decisions without returning curves, errors or pixel locations."""
    counts = []
    for use_anchors in [False, True]:
        p = map_predictions(x, side, k, use_anchors)
        e = errors(x[: len(p)], p)
        counts.append(
            np.stack(
                [
                    passed(e),
                    *(
                        e[:, 3] <= t
                        for t in [0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.2, 0.25, 0.5]
                    ),
                ]
            )
        )
    for label, u, a in zip(
        [
            "all",
            "0.025",
            "0.05",
            "0.075",
            "0.10",
            "0.125",
            "0.15",
            "0.20",
            "0.25",
            "0.50",
        ],
        *counts,
    ):
        yield [
            k,
            label,
            int((u & a).sum()),
            int((u & ~a).sum()),
            int((~u & a).sum()),
            int((~u & ~a).sum()),
        ]
