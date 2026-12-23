"""Parity pairs and exact interval integration for the cycle lifts in Fig. 5."""

from dataclasses import dataclass
from fractions import Fraction
from math import comb

import numpy as np
from numpy.testing import assert_allclose
from scipy.stats import wasserstein_distance

SCALES = (8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)


def sample_pairs():
    rng = np.random.Generator(np.random.PCG64(20261103 + 200))
    for scale in SCALES:
        # Keep the generator's original integer width until after sampling.
        pairs = rng.integers(0, 2, size=(2, 128, scale // 2))
        yield f"pairs_{scale}", pairs.astype(np.int8)


def spectrum(n):
    return np.cos(2 * np.pi * np.arange(n) / n)


def lift_spectrum(lengths, bits):
    """Enumerate every eigenvalue, with multiplicity, in the two-sheet lift."""
    return np.concatenate(
        [
            spectrum(2 * m) if bit else np.tile(spectrum(m), 2)
            for m, bit in zip(lengths, bits, strict=True)
        ]
    )


def single_block():
    """Measure the CDF jump on each of the five intervals in panel a."""
    midpoints = np.cos(np.pi * (np.arange(5) + 0.5) / 5)

    def cdf(n):
        return (spectrum(n)[:, None] <= midpoints).mean(axis=0)

    jumps = cdf(10) - cdf(5)
    assert_allclose(jumps, (-1.0) ** np.arange(5) / 10, atol=1e-15, rtol=0)
    return jumps


@dataclass
class Cancellation:
    lengths: np.ndarray
    difference: np.ndarray
    edges: np.ndarray
    waves: np.ndarray


def integrate(lengths, pairs):
    """Partition at rational multiples of pi before converting to floats."""
    cuts = sorted({Fraction(j, int(m)) for m in lengths for j in range(m + 1)})
    edges = np.pi * np.array([float(c) for c in cuts])
    midpoints = (edges[:-1] + edges[1:]) / 2
    waves = np.sign(np.sin(midpoints[:, None] * lengths)).astype(np.int16)
    # At the largest scale 128 terms can add with the same sign.
    differences = pairs[0].astype(np.int16) - pairs[1]
    areas = -np.diff(np.cos(edges))
    w1 = (areas @ np.abs(waves @ differences.T)) / (2 * lengths.sum())

    # Independent check against the full spectra for three pairs per scale.
    for r in range(3):
        direct = wasserstein_distance(*(lift_spectrum(lengths, p[r]) for p in pairs))
        assert_allclose(w1[r], direct, rtol=0, atol=2e-14)
    return w1, Cancellation(lengths, differences[0], edges, waves.T)


def exact_mean(scale: int) -> float:
    """Expected W1 for a uniform pair over all odd lengths in [L, 2L]."""
    k = scale // 2
    total = 3 * scale**2 // 4
    return (k / total) * (comb(2 * k, k) / 4**k)


def cycle_results(observations, reference) -> tuple[dict[int, np.ndarray], Cancellation, float]:
    distances = {}
    example = None
    for scale in SCALES:
        lengths = np.arange(scale + 1, 2 * scale, 2)
        values, first = integrate(lengths, observations[f"pairs_{scale}"])
        assert_allclose(values, reference[f"cycle_w1_{scale}"], atol=2e-14, rtol=0)
        distances[scale] = values
        if scale == 16:
            example = first
    if example is None:
        raise ValueError("Figure 5 requires the example at L=16")
    means = [x.mean() for x in distances.values()]
    slope = np.polyfit(np.log(SCALES), np.log(means), 1)[0]
    assert_allclose(slope, -1.4846, atol=5e-5, rtol=0)
    return distances, example, slope
