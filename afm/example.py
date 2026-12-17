"""An invented two-phase surface. No measured curves or fitted parameters."""

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import expit


def surface(side=128, n=150, seed=7):
    """Return nominal probe travel in nm, then one simulated cycle per pixel in nN."""
    rng = np.random.default_rng(seed)
    field = gaussian_filter(rng.normal(size=(side, side)), side / 18, mode="wrap")
    phase = expit(6 * (field.ravel() / field.std() - 0.32))

    def noise(scale):
        return rng.normal(0, scale, len(phase))

    theta = np.arange(n) * 2 * np.pi / n
    z = 32 * (1 + np.cos(theta))

    def pulse(center, width):
        return np.exp(-0.5 * ((z - center[:, None]) / width) ** 2)

    shift = noise(0.85) + 1.2 * phase
    contact = (5 + noise(0.25))[:, None] * np.maximum(
        1 - z / (17 + shift[:, None]), 0
    ) ** 1.5
    pull = (1.1 + 2.6 * phase + noise(0.12))[:, None] * pulse(24 + shift, 3.1)
    approach = 0.55 * pulse(19 + shift, 2.25)
    force = contact - np.where(theta < np.pi, approach, pull)
    force += rng.normal(0, 0.035, force.shape)
    return z, force.astype("f")


def settings(h, n, z):
    """Fictitious probe settings for the cross-frequency example."""
    return {
        "h": h,
        "hz": h * 1000,
        "n": n,
        "z": z,
        "k": 0.8,
        "setpoint": 5.0,
        "f0": 220.0,
        "Q": 40.0,
    }
