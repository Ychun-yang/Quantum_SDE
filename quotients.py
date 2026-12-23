"""Binary-code quotients, shadow walks and spectral estimates (Figs. 1 and 4)."""

from dataclasses import dataclass
from random import Random

import numpy as np
from numpy.polynomial.chebyshev import cheb2poly
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import wasserstein_distance

from phase import check_quotient_walk, outcomes, phase_law

# The least significant bit is port 1. Row 0 gives the low bit of the syndrome.
SEEDS = {
    "TypeI": (19464, 27058, 33269, 52086, 10286, 34076, 36471, 6092),
    "TypeII": (255, 65280, 15, 3840, 51, 13056, 85, 21760),
}
E8 = (255, 15, 51, 85)
DIMENSIONS = (16, 24, 32, 40, 48)
PREFIXES = np.array([128, 512, 2048])
ORDERS = (8, 16, 32, 64)
BUDGET_ORDERS = (4, 8, 12, 16)
BUDGETS = np.array([9945, 39780, 159120])
PHASE_SIZES = (16, 32, 64, 128, 256, 512)
SHOTS = 512
THETA = np.pi * (np.arange(8192) + 0.5) / 8192
GRID = np.cos(THETA)
HIST_EDGES = np.linspace(-1 - 1 / 32, 1 + 1 / 32, 34)


def extend(seed, d):
    return seed + tuple(row << offset for offset in range(16, d, 8) for row in E8)


def columns(rows, d):
    return [sum(((row >> i) & 1) << j for j, row in enumerate(rows)) for i in range(d)]


def enumerator(rows):
    words = [0]
    for row in rows:
        words += [word ^ row for word in words]
    if len(set(words)) != len(words):
        raise ValueError("Dependent generator rows")
    return np.bincount([word.bit_count() for word in words], minlength=2 * len(rows) + 1)


@dataclass
class Quotient:
    directions: np.ndarray
    atoms: np.ndarray
    mass: np.ndarray

    def error(self, support, weights) -> float:
        return wasserstein_distance(support, self.atoms, weights, self.mass)


def quotient(name: str, d: int) -> Quotient:
    """Enumerate the spectra only for d=16,32. Larger codes use local walks."""
    if d not in (16, 32):
        raise ValueError("Exact spectra are computed only at d=16 and d=32")
    rows = extend(SEEDS[name], d)
    ports = columns(rows, d)
    if len(set(ports)) != d or 0 in ports:
        raise ValueError("Non-simple quotient")
    if any((a & b).bit_count() % 2 for a in rows for b in rows):
        raise ValueError("Generators are not self-orthogonal")
    directions = np.array(ports, dtype=np.uint32)
    np.testing.assert_equal(np.bitwise_xor.reduce(directions[:4]), 83 if name == "TypeI" else 0)
    weights = enumerator(rows)
    if d == 32:
        e8 = enumerator(E8)
        assert_array_equal(e8, [1, 0, 0, 0, 14, 0, 0, 0, 1])
        assert_array_equal(weights, np.convolve(np.convolve(enumerator(SEEDS[name]), e8), e8))
    indices = np.flatnonzero(weights)[::-1]
    atoms = 1 - 2 * indices / d
    mass = weights[indices] / 2 ** (d // 2)
    if d == 16:
        neighbors = np.arange(256)[:, None] ^ directions
        adjacency = np.zeros((256, 256))
        adjacency[np.arange(256)[:, None], neighbors] = 1
        assert_allclose(
            np.linalg.eigvalsh(adjacency / d),
            np.repeat(atoms, weights[indices]),
            rtol=0,
            atol=2e-12,
        )
        check_quotient_walk(neighbors, atoms, mass)
    return Quotient(directions, atoms, mass)


def mixed_code(seed, d, rng):
    """Finite transvection ensemble in S5, rejecting repeated or zero ports."""
    while True:
        rows = extend(seed, d)
        for _ in range(20 * d):
            v = rng.getrandbits(d)
            while v.bit_count() % 4 != 2:
                v = rng.getrandbits(d)
            rows = [x ^ v if (x & v).bit_count() % 2 else x for x in rows]
        ports = columns(rows, d)
        if len(set(ports)) == d and 0 not in ports:
            return rows, ports


def first_collision(ports: list[int], rng: Random, nonbacktracking: bool) -> int:
    """Count every port proposal, including rejected immediate reversals."""
    d = len(ports)
    full = (1 << d) - 1
    lift = syndrome = queries = 0
    seen = {0: 0}
    last = -1
    for _ in range(500_000):
        port = rng.randrange(d)
        queries += 1
        while nonbacktracking and port == last:
            port = rng.randrange(d)
            queries += 1
        last = port
        lift ^= 1 << port
        syndrome ^= ports[port]
        # Identify a lift with its complement. Only the simulator sees this.
        shadow = min(lift, lift ^ full)
        if syndrome in seen and seen[syndrome] != shadow:
            return queries
        seen[syndrome] = shadow
    raise RuntimeError("No shadow collision within 500,000 accepted steps")


def sample_collisions():
    """Preserve the interleaving of code draws and walks in the original stream."""
    rng = Random(20261103 + 400)
    counts = np.empty((len(DIMENSIONS), 2, 12, 2, 4), dtype=np.int32)
    for j, d in enumerate(DIMENSIONS):
        codes = np.empty((2, 12, d // 2), dtype=np.uint64)
        for i, seed in enumerate(SEEDS.values()):
            for code in range(12):
                rows, ports = mixed_code(seed, d, rng)
                codes[i, code] = rows
                for method in (0, 1):
                    for run in range(4):
                        counts[j, i, code, method, run] = first_collision(ports, rng, method == 1)
        yield f"codes_{d}", codes
    yield "collisions", counts


def stream(*key: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(key)))


def walk_counts(
    directions: np.ndarray, order: int, prefixes: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Nested prefixes share the same pool of uniform starts and trajectories."""
    if prefixes[-1] > np.iinfo(np.uint16).max:
        raise ValueError("Prefix length exceeds the observation format")
    starts = rng.integers(0, 65536, size=int(prefixes[-1]), dtype=np.uint32)
    state = starts.copy()
    result = np.empty((len(prefixes), order + 1), dtype=np.uint16)
    result[:, 0] = prefixes
    for step in range(1, order + 1):
        state ^= directions[rng.integers(0, 32, size=len(state))]
        result[:, step] = np.cumsum(state == starts)[prefixes - 1]
    return result


def sample_resolution(graphs):
    """Recreate the two distinct walk cohorts and the multinomial counts."""
    fixed = np.empty((2, 64, len(PREFIXES), 9), dtype=np.uint16)
    for i, graph in enumerate(graphs):
        for r in range(64):
            rng = stream(20261118, i, 0, 8, r)
            fixed[i, r] = walk_counts(graph.directions, 8, PREFIXES, rng)
    yield "returns", fixed

    for k in BUDGET_ORDERS:
        prefixes = BUDGETS // (k + 1)
        assert_array_equal(prefixes * (k + 1), BUDGETS)
        counts = np.empty((2, 32, len(prefixes), k + 1), dtype=np.uint16)
        for i, graph in enumerate(graphs):
            for r in range(32):
                rng = stream(20261117, i, k, r)
                counts[i, r] = walk_counts(graph.directions, k, prefixes, rng)
        yield f"budget_{k}", counts

    for m in PHASE_SIZES:
        counts = np.empty((2, 64, m), dtype=np.uint16)
        for i, g in enumerate(graphs):
            law = phase_law(g.atoms, g.mass, m)
            for r in range(64):
                counts[i, r] = stream(20261118, i, 1, m, r).multinomial(SHOTS, law)
        yield f"shots_{m}", counts


def jackson(tau: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Damp Chebyshev moments, then clip and normalize on angular midpoints."""
    k = tau.shape[-1] - 1
    alpha = np.pi / (k + 1)
    j = np.arange(1, k + 1)
    taper = ((k + 1 - j) * np.cos(j * alpha) + np.sin(j * alpha) / np.tan(alpha)) / (k + 1)
    basis = np.cos(j[:, None] * THETA)
    density = 1 + 2 * (tau[..., 1:] * taper) @ basis
    removed = np.maximum(-density, 0).mean(axis=-1)
    mass = np.maximum(density, 0)
    normalizer = mass.sum(axis=-1, keepdims=True)
    if np.any(normalizer <= 0) or not np.all(np.isfinite(normalizer)):
        raise ValueError("Cannot normalize Jackson density")
    mass /= normalizer
    assert_allclose(mass.sum(axis=-1), 1, rtol=0, atol=1e-12)
    return mass, removed


def reconstruct(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Only empirical return counts enter the estimator. Step zero stores t."""
    if np.any(counts[..., 0] == 0) or np.any(counts > counts[..., :1]):
        raise ValueError("Invalid return count or empty prefix")
    moments = counts / counts[..., :1]
    size = moments.shape[-1]
    coefficients = np.zeros((size, size))
    for j, unit in enumerate(np.eye(size)):
        polynomial = cheb2poly(unit)
        coefficients[j, : len(polynomial)] = polynomial
    return jackson(moments @ coefficients.T)


def histogram(x, prob):
    return np.histogram(x, HIST_EDGES, weights=prob)[0]


@dataclass
class Estimates:
    """Walk errors by run and prefix, phase errors by resolution and run,
    and fixed-budget diagnostics by order, run and budget.
    """

    walk: np.ndarray
    exact: np.ndarray
    ideal: np.ndarray
    empirical: np.ndarray
    budget: np.ndarray
    removed: np.ndarray
    histograms: np.ndarray  # Rows: Jackson, phase measurement, exact spectrum.


def estimate(graph: Quotient, i: int, observations) -> Estimates:
    """Compute errors before display binning. Each run is scored separately."""
    counts = observations["returns"][i]
    assert_array_equal(counts[..., 0], np.tile(PREFIXES, (64, 1)))
    densities, clipped = reconstruct(counts)
    if clipped.max() >= 0.00401 or clipped.mean() >= 0.00016:
        raise ValueError("Order-eight clipping exceeds the bound in S5")
    walk = np.array([[graph.error(GRID, p) for p in run] for run in densities])
    prefix_index = PREFIXES.tolist().index(512)
    walk_hist = histogram(GRID, densities[:, prefix_index].mean(axis=0))
    exact_hist = histogram(graph.atoms, graph.mass)

    exact = []
    for k in ORDERS:
        tau = graph.mass @ np.cos(np.arccos(graph.atoms)[:, None] * np.arange(k + 1))
        p, _ = jackson(tau)
        exact.append(graph.error(GRID, p))

    ideal, empirical = [], []
    phase_hist = None
    for m in PHASE_SIZES:
        x = outcomes(m)
        prob = phase_law(graph.atoms, graph.mass, m)
        shots = observations[f"shots_{m}"][i]
        assert_array_equal(shots.sum(axis=1), np.full(64, SHOTS))
        ideal.append(graph.error(x, prob))
        errors = np.array([graph.error(x, row / SHOTS) for row in shots])
        empirical.append(errors)
        if m == 256:
            np.testing.assert_equal(np.count_nonzero(errors < 1 / 32), 64)
            phase_hist = histogram(x, shots.mean(axis=0) / SHOTS)

    if phase_hist is None:
        raise ValueError("Figure 4 requires a phase resolution of 256")

    budget, removed = [], []
    for k in BUDGET_ORDERS:
        counts = observations[f"budget_{k}"][i]
        assert_array_equal(counts[..., 0].astype(np.int64) * (k + 1), np.tile(BUDGETS, (32, 1)))
        p, negative = reconstruct(counts)
        budget.append([[graph.error(GRID, row) for row in run] for run in p])
        removed.append(negative)
    return Estimates(
        walk,
        np.array(exact),
        np.array(ideal),
        np.array(empirical),
        np.array(budget),
        np.array(removed),
        np.array([walk_hist, phase_hist, exact_hist]),
    )
