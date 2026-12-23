"""Reproduce Figures 1–5 and Tables S1–S4 using the numerical protocols in SI Section S5."""

import argparse
import csv
from itertools import chain
from pathlib import Path

import matplotlib as mpl
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import cycles
import phase
import quotients as q

REFERENCE = Path(__file__).resolve().parent / "data" / "reference.npz"


def table_rows(results: list[q.Estimates]):
    """Return each SI table in its printed row order and numerical precision."""

    def error(value):
        return f"{value:.4f}"

    yield (
        "S1",
        ["walks", "neighbor_queries", "local_queries", "W1_I", "W1_II"],
        [
            [t, 8 * t, 9 * t, *(error(r.walk[:, j].mean()) for r in results)]
            for j, t in enumerate(q.PREFIXES)
        ],
    )
    yield (
        "S2",
        ["order", "W1_I", "W1_II"],
        [[k, *(error(r.exact[j]) for r in results)] for j, k in enumerate(q.ORDERS)],
    )
    rows = []
    for j, m in enumerate(q.PHASE_SIZES):
        row = [m, q.SHOTS * (m - 1)]
        for result in results:
            row.extend([error(result.ideal[j]), error(result.empirical[j].mean())])
        rows.append(row)
    yield (
        "S3",
        ["M", "controlled_walks", "ideal_W1_I", "empirical_W1_I", "ideal_W1_II", "empirical_W1_II"],
        rows,
    )

    rows = []
    for j, budget in enumerate(q.BUDGETS):
        for i, order in enumerate(q.BUDGET_ORDERS):
            errors = [error(r.budget[i, :, j].mean()) for r in results]
            negative = [f"{r.removed[i, :, j].mean():.3g}" for r in results]
            rows.append([budget, order, budget // (order + 1), *errors, *negative])
    yield (
        "S4",
        ["local_queries", "order", "walks", "W1_I", "W1_II", "negative_mass_I", "negative_mass_II"],
        rows,
    )


def graph_pair(d: int) -> tuple[q.Quotient, q.Quotient]:
    first, second = (q.quotient(name, d) for name in q.SEEDS)
    assert_allclose(first.error(second.atoms, second.mass), 2 / d, rtol=0, atol=1e-14)
    return first, second


def observations(reference, graphs, replay):
    """Only the replay mode supplies archived counts to the estimators."""
    if replay:
        return reference
    generated = {}
    for key, array in chain(
        q.sample_collisions(), q.sample_resolution(graphs), cycles.sample_pairs()
    ):
        assert_array_equal(array, reference[key], err_msg=f"Regeneration mismatch in {key}")
        generated[key] = array
    expected = {
        key
        for key in reference.files
        if key.startswith(("codes_", "collisions", "returns", "budget_", "shots_", "pairs_"))
    }
    if set(generated) != expected:
        raise ValueError("The set of generated observation arrays differs from the archive")
    print(f"Matched {len(generated)} integer arrays against archived observations.")
    return generated


def reproduce(output: Path, replay: bool = False) -> None:
    # Import plotting functions only after selecting a non-interactive backend.
    mpl.use("Agg")
    import diagrams
    import figures

    with np.load(REFERENCE, allow_pickle=False) as reference:
        small = graph_pair(16)
        large = graph_pair(32)
        benchmarks = phase.benchmarks(reference)
        print("Checked the walk and phase laws for both quotients and all three benchmarks.")
        data = observations(reference, large, replay)
        counts = data["collisions"]
        estimates = [q.estimate(g, i, data) for i, g in enumerate(large)]
        distances, example, slope = cycles.cycle_results(data, reference)
        print(f"Cycle lifts: {sum(map(len, distances.values()))} pairs, fitted slope {slope:.6f}.")
        tables = list(table_rows(estimates))
        for name, _, rows in tables:
            assert_array_equal(
                np.asarray(rows, dtype=float),
                reference[name],
                err_msg=f"SI table {name} differs at reported precision",
            )
        print(f"Verified {sum(len(rows) for _, _, rows in tables)} rows in Tables S1–S4.")

    output.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(figures.STYLE):
        diagrams.separation(output, small)
        diagrams.algorithm(output)
        figures.sampling(output, benchmarks)
        figures.quotients(output, counts, estimates)
        figures.cycles(output, distances, example)
    for name, headers, rows in tables:
        with (output / f"{name}.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(headers)
            writer.writerows(rows)
    print(f"Wrote five PDF figures and four CSV tables to {output}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("results"), help="Output directory (default: results)"
    )
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Reuse archived integer observations instead of resampling.",
    )
    args = parser.parse_args()
    reproduce(args.output, args.replay)


if __name__ == "__main__":
    main()
