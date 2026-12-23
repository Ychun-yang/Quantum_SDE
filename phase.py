"""Phase estimation on unweighted graphs (Fig. 3 and SI, Section S5)."""

from dataclasses import dataclass

import networkx as nx
import numpy as np
from numpy.testing import assert_allclose
from scipy.stats import wasserstein_distance

RESOLUTIONS = (8, 16, 32, 64, 128, 256)
EDGES = np.linspace(-1, 1, 32)


def outcomes(m: int) -> np.ndarray:
    """Map the M phase indices to the eigenvalue axis."""
    return np.cos(2 * np.pi * np.arange(m) / m)


def phase_law(atoms: np.ndarray, mass: np.ndarray, m: int) -> np.ndarray:
    """Evaluate the two eigenphases of each atom using the Dirichlet kernel."""
    angles = np.arccos(np.clip(atoms, -1, 1))
    phases = np.r_[angles, -angles] / (2 * np.pi)
    delta = phases[:, None] - np.arange(m)[None, :] / m
    delta[delta == -1] = 0  # Same phase modulo one, at the negative endpoint.
    kernel = (np.sinc(m * delta) / np.sinc(delta)) ** 2
    prob = (np.r_[mass, mass] / 2) @ kernel
    assert_allclose(prob.sum(), 1, atol=2e-11, rtol=0)
    return prob / prob.sum()


def propagate(adjacency: np.ndarray) -> dict[int, np.ndarray]:
    """Simulate Q=(2TT* - I)U with registers (reference, vertex, neighbor).

    The reference register is untouched. All powers share the same starting
    state, so a prefix of length M supplies the joint state for that M.
    """
    n = len(adjacency)
    degree = adjacency.sum(axis=1)
    if np.any(degree <= 0):
        raise ValueError("The benchmark graphs must have positive degrees.")
    amplitude = np.sqrt(adjacency / degree[:, None])

    def walk(state):
        swapped = state.swapaxes(-2, -1)
        inner = np.einsum("vw,...vw->...v", amplitude, swapped)
        return 2 * inner[..., None] * amplitude - swapped

    # Amplitudes are real up to the Fourier transform.
    states = np.zeros((max(RESOLUTIONS), n, n, n))
    states[0, np.arange(n), np.arange(n), :] = amplitude / np.sqrt(n)
    for j in range(1, len(states)):
        states[j] = walk(states[j - 1])

    # Independently check the first three binary controlled powers.
    binary = np.repeat(states[:1], 8, axis=0)
    for power in (1, 2, 4):
        mask = (np.arange(8) & power) != 0
        for _ in range(power):
            binary[mask] = walk(binary[mask])
    assert_allclose(binary, states[:8], rtol=0, atol=1e-13)

    # Only oriented edges carry amplitude. Drop zero slots before the FFT.
    states = states[:, :, adjacency.astype(bool)]
    laws = {}
    for m in RESOLUTIONS:
        transformed = np.fft.fft(states[:m], axis=0) / m
        laws[m] = np.sum(np.abs(transformed) ** 2, axis=(1, 2))
        assert_allclose(laws[m].sum(), 1, rtol=0, atol=1e-12)
    return laws


def check_quotient_walk(neighbors, atoms, mass):
    """Check the kernel on d=16 by walking on arcs, without diagonalization.

    Vertex transitivity allows a single starting vertex. Each port is its
    own reverse. The swap thus preserves the port label on every arc.
    """
    n, d = neighbors.shape
    states = np.zeros((512, n, d))
    states[0, 0] = 1 / np.sqrt(d)
    for j in range(1, len(states)):
        swapped = states[j - 1][neighbors, np.arange(d)]
        states[j] = 2 * swapped.mean(axis=1, keepdims=True) - swapped
    for m in (*RESOLUTIONS, 512):
        law = np.sum(abs(np.fft.fft(states[:m], axis=0) / m) ** 2, axis=(1, 2))
        assert_allclose(law, phase_law(atoms, mass, m), atol=2e-12, rtol=0)


def transport_by_bin(eigenvalues, x, prob):
    """Integrate |F-G| on each interval cut by atoms and display edges."""
    cuts = np.unique(np.clip(np.r_[EDGES, x, eigenvalues], -1, 1))
    mid = (cuts[1:] + cuts[:-1]) / 2
    delta = (mid[:, None] > eigenvalues).mean(axis=1) - (mid[:, None] > x) @ prob
    return np.histogram(mid, EDGES, weights=np.abs(delta) * np.diff(cuts))[0]


@dataclass
class Benchmark:
    mass: np.ndarray
    transport: np.ndarray
    errors: np.ndarray


def benchmarks(reference) -> dict[str, Benchmark]:
    """Validate every propagated law before forming the two heat maps."""
    graphs = {
        "Karate": nx.karate_club_graph(),
        "Barbell": nx.barbell_graph(10, 14),
        "Cycle": nx.cycle_graph(34),
    }
    results = {}
    for i, (name, graph) in enumerate(graphs.items()):
        # The interaction frequencies in the Karate graph are discarded.
        a = nx.to_numpy_array(graph, weight=None)
        laws = propagate(a)
        degree = a.sum(axis=1)
        eigenvalues = np.linalg.eigvalsh(a / np.sqrt(np.outer(degree, degree)))
        uniform = np.ones(len(a)) / len(a)
        heat, transport, errors = [], [], []
        for m, prob in laws.items():
            x = outcomes(m)
            assert_allclose(prob, reference[f"benchmark_{m}"][i], rtol=0, atol=2e-12)
            assert_allclose(prob, phase_law(eigenvalues, uniform, m), rtol=0, atol=2e-11)
            errors.append(wasserstein_distance(eigenvalues, x, uniform, prob))
            transport.append(transport_by_bin(eigenvalues, x, prob))
            if m in (16, 64, 256):
                heat.append(np.histogram(x, EDGES, weights=prob)[0])
        heat.append(np.histogram(np.clip(eigenvalues, -1, 1), EDGES, weights=uniform)[0])
        assert_allclose(np.sum(transport, axis=1), errors, rtol=0, atol=1e-12)
        if not np.all(np.diff(errors) < 0):
            raise ValueError(f"Non-decreasing benchmark error on {name}")
        results[name] = Benchmark(np.array(heat), np.array(transport), np.array(errors))
    barbell = results["Barbell"]
    peak = np.searchsorted(EDGES, -1 / 9) - 1
    np.testing.assert_equal(barbell.transport[-1].argmax(), peak)
    assert_allclose(
        [barbell.transport[-1, peak], barbell.errors[-1]], [0.0075, 0.0172], atol=5e-5, rtol=0
    )
    return results
