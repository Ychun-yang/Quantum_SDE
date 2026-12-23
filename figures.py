"""Publication-size figures for the three numerical experiments."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from cycles import SCALES, exact_mean, single_block
from phase import EDGES, RESOLUTIONS
from quotients import DIMENSIONS, HIST_EDGES, ORDERS, PHASE_SIZES

INK, AXIS, GRID = "#192A39", "#475865", "#D9E1E6"
RED, BLUE, TEAL = "#D45B46", "#2D6EA5", "#008676"
PLUM = "#6D5C9D"
WIDTH, LEFT, RIGHT = 87, 13, 84
TYPES = [("TypeI", RED), ("TypeII", BLUE)]
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "stixsans",
    "font.size": 7.5,
    "text.color": INK,
    "axes.labelsize": 7.5,
    "axes.labelcolor": INK,
    "axes.labelpad": 2.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.55,
    "axes.axisbelow": True,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "xtick.major.width": 0.55,
    "ytick.major.width": 0.55,
    "xtick.major.size": 2.2,
    "ytick.major.size": 2.2,
    "xtick.major.pad": 2,
    "ytick.major.pad": 2,
    "grid.color": GRID,
    "grid.linewidth": 0.45,
    "lines.linewidth": 1.15,
    "legend.frameon": False,
    "legend.fontsize": 7,
    "legend.handlelength": 1.6,
    "legend.handletextpad": 0.5,
    "legend.columnspacing": 1.4,
    "legend.borderpad": 0,
    "legend.borderaxespad": 0,
    "pdf.fonttype": 42,
    "savefig.facecolor": "white",
}


class Column:
    """Coordinates in millimetres from the upper left, for single- or double-column artwork."""

    def __init__(self, height, width=WIDTH):
        self.w = width
        self.h = height
        self.fig = plt.figure(figsize=(self.w / 25.4, height / 25.4), dpi=200)

    def axes(self, y, height, x=LEFT, width=RIGHT - LEFT):
        return self.fig.add_axes(
            [x / self.w, 1 - (y + height) / self.h, width / self.w, height / self.h]
        )

    def label(self, x, y, text, ha="center", **kwargs):
        self.fig.text(x / self.w, 1 - y / self.h, text, ha=ha, va="center", **kwargs)

    def panel(self, y, letter, title):
        self.label(1, y, f"({letter})", "left", weight="bold", fontsize=9)
        self.label(8, y, title, "left", weight="bold", fontsize=8.5)

    def key(self, x, y, handles, loc="center right"):
        self.fig.legend(
            handles=handles,
            loc=loc,
            ncols=len(handles),
            bbox_to_anchor=(x / self.w, 1 - y / self.h),
        )

    def save(self, output, name):
        self.fig.savefig(output / f"{name}.pdf", metadata={"CreationDate": None}, dpi=600)
        plt.close(self.fig)


# A common light-to-dark sequence for probability mass. The low end has
# greater contrast to keep small, nonzero spectral bins visible at column size.
MASS = LinearSegmentedColormap.from_list(
    "mass",
    [
        (0, "#F0F5F8"),
        (0.06, "#B5DCE3"),
        (0.13, "#6ABDCB"),
        (0.25, "#258BA9"),
        (0.50, "#246099"),
        (1, "#152447"),
    ],
)


TRANSPORT = LinearSegmentedColormap.from_list(
    "transport",
    [
        (0, "#FBF4EA"),
        (0.02, "#F8D5B1"),
        (0.065, "#F0AC74"),
        (0.15, "#DF684F"),
        (0.4, "#AF3454"),
        (1, "#4D1745"),
    ],
)


def color_key(col, y, caption, cmap, vmax, ticks):
    col.label(54, y, caption, "right", fontsize=8 if "$" in caption else 7)
    bar = col.axes(y - 1, 2, 56, 27)
    scale = mpl.colorbar.ColorbarBase(
        bar, cmap=cmap, norm=mpl.colors.Normalize(0, vmax), orientation="horizontal", ticks=ticks
    )
    scale.outline.set_visible(False)
    scale.solids.set_rasterized(False)
    scale.solids.set_edgecolor("face")
    bar.tick_params(length=1.4, pad=1, labelsize=6.5)


def strips(ax, edges, mass, vmax, breaks):
    assert np.allclose(mass.sum(axis=1), 1) and mass.min() >= 0 and mass.max() <= vmax
    ax.pcolormesh(
        edges,
        np.arange(len(mass) + 1),
        mass,
        cmap=MASS,
        vmin=0,
        vmax=vmax,
        edgecolors="face",
        lw=0.08,
    )
    ax.set(xlim=(edges[0], edges[-1]), ylim=(len(mass), 0), xticks=[-1, 0, 1])
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=4)
    for j in range(1, len(mass)):
        ax.axhline(j, color="white", lw=2.2 if j in breaks else 0.85)


def sampling(output, benchmarks):
    col = Column(93)
    col.panel(3, "a", "Spectral mass by bin")
    color_key(col, 3, "Bin mass", MASS, 0.5, np.linspace(0, 0.5, 6))
    col.panel(48, "b", "Wasserstein error")
    color_key(col, 48, r"$W_1$ per bin", TRANSPORT, 0.036, [0, 0.01, 0.02, 0.03])
    edges = EDGES
    for i, (name, result) in enumerate(benchmarks.items()):
        x = LEFT + 25 * i
        col.label(x + 10.5, 11, name, weight="bold")
        heat = col.axes(14.5, 20, x, 21)
        strips(heat, edges, result.mass, 0.5, [3])
        heat.set_yticks(np.arange(4) + 0.5, [r"$M=16$", r"$M=64$", r"$M=256$", "Exact"])
        heat.tick_params(axis="y", labelleft=(i == 0))

        col.label(x + 6.75, 55.3, name, fontsize=7, weight="bold")
        col.label(x + 17.9, 55.3, "Total", fontsize=7, color=AXIS)
        heat = col.axes(58, 25, x, 13.5)
        resolutions = RESOLUTIONS
        totals = result.errors
        rows = result.transport
        assert rows.max() <= 0.036
        n = len(rows)
        heat.pcolormesh(
            edges,
            np.arange(n + 1),
            rows,
            cmap=TRANSPORT,
            vmin=0,
            vmax=0.036,
            edgecolors="face",
            lw=0.06,
        )
        heat.set(xlim=(-1, 1), ylim=(n, 0), xticks=[-1, 0, 1])
        heat.spines[:].set_visible(False)
        heat.set_yticks(np.arange(n) + 0.5, [rf"$M={m}$" for m in resolutions])
        heat.tick_params(axis="y", length=0, pad=4, labelleft=(i == 0))
        for j, value in enumerate(totals):
            col.label(x + 17.9, 58 + 25 * (j + 0.5) / n, f"{value:.4f}", fontsize=6.6)
        for j in range(1, n):
            heat.axhline(j, color="white", lw=0.85)
    for y in [41.5, 90]:
        col.label((LEFT + RIGHT) / 2, y, r"Eigenvalue $\lambda$")
    col.save(output, "fig3_coherent_sampling")


def collisions(col, counts):
    col.panel(3, "a", "First shadow collision")
    strategies = [(0, "Random", TEAL, -1), (1, "Nonbacktracking", PLUM, 1)]
    col.key(
        RIGHT,
        3,
        [
            Line2D([], [], ls="", marker="s", color=color, ms=5, label=label)
            for _, label, color, _ in strategies
        ],
    )
    dims = DIMENSIONS
    ax = col.axes(8, 25)
    ax.set(xlim=(-0.5, 4.5), ylim=(0, 4.6), yticks=[0, 1, 2, 3, 4])
    ax.set_xticks(np.arange(len(dims)), list(map(str, dims)))
    col.label(11.8, 36, r"Length $d$", "right", fontsize=7)
    col.label(11.8, 40, r"$2^{d/4}$", "right", fontsize=8.5)
    for i, d in enumerate(dims):
        col.label(
            LEFT + (i + 0.5) * (RIGHT - LEFT) / len(dims),
            40,
            str(2 ** (d // 4)),
            fontsize=7,
            color=AXIS,
        )
    ax.set_ylabel(r"Queries / $2^{d/4}$", fontsize=8.7)
    ax.grid(axis="y")
    ax.axhline(1, ls=(0, (2, 2)), lw=0.7, color=AXIS, zorder=0)
    for i, d in enumerate(dims):
        for method, _, color, side in strategies:
            queries = counts[i, :, :, method, :].ravel()
            q = np.quantile(queries, [0.1, 0.5, 0.9])
            # A common bandwidth in units of the guide and equal horizontal
            # density scale keep all ten half-violins comparable.
            sample = queries / 2 ** (d / 4)
            y = np.linspace(sample.min(), sample.max(), 200)
            width = np.exp(-0.5 * ((y[:, None] - sample) / 0.20) ** 2).mean(axis=1)
            x = i + side * 0.02
            ax.fill_betweenx(y, x, x + side * width * 1.22, color=color, alpha=0.85, lw=0)
            lo, med, hi = q / 2 ** (d / 4)
            x = i + side * 0.078
            ax.plot([x, x], [lo, hi], color=INK, lw=0.75)
            ax.plot(x, med, "o", ms=3.2, mfc="white", mec=INK, mew=0.55)


def spectra(col, estimates):
    """Compare run-averaged distributions to exact spectral masses."""
    col.panel(47, "b", "Spectral estimates")
    color_key(col, 47, "Bin mass", MASS, 0.7, [0, 0.2, 0.4, 0.6])
    for j, title in enumerate([r"Jackson ($K=8$)", r"Phase estimation ($M=256$)"]):
        x = LEFT + 37.5 * j
        col.label(x + 16.75, 55, title)
        ax = col.axes(58.5, 23, x, 33.5)
        rows = [row for result in estimates for row in result.histograms[[j, 2]]]
        strips(ax, HIST_EDGES, np.array(rows), 0.7, [2])
        ax.set_yticks(np.arange(4) + 0.5, ["Mean", "Exact"] * 2)
        ax.tick_params(axis="y", labelleft=(j == 0), pad=3)
    for i, (_, color) in enumerate(TYPES):
        col.label(1.8, 64.25 + 11.5 * i, ["I", "II"][i], color=color, weight="bold", fontsize=8)
        line = col.axes(58.7 + 11.5 * i, 11, 3.3, 0.35)
        line.set_facecolor(color)
        line.spines[:].set_visible(False)
        line.set(xticks=[], yticks=[])
    col.label((LEFT + RIGHT) / 2, 88.5, r"Eigenvalue $\lambda$")


def resolution(col, estimates):
    """Display means of individual errors and their 10th–90th percentiles."""
    col.panel(95, "c", "Estimation error")
    col.key(
        RIGHT,
        95,
        [
            Line2D([], [], ls="", marker="s", color=c, ms=4.8, label=label)
            for (_, c), label in zip(TYPES, ["Type I", "Type II"], strict=True)
        ]
        + [Line2D([], [], ls="", marker="D", color=INK, mfc="white", ms=3.2, label="Ideal law")],
    )
    threshold = 1 / 32
    for j, (x, width, title) in enumerate(
        [(LEFT, 27, "Exact moments"), (43, 41, "Phase estimation")]
    ):
        col.label(x + width / 2, 101.5, title)
        ax = col.axes(105.5, 25, x, width)
        ax.set_yscale("log")
        ticks = ORDERS if j == 0 else PHASE_SIZES
        for i, (_, color) in enumerate(TYPES):
            xx = np.arange(len(ticks)) + (i - 0.5) * 0.375
            result = estimates[i]
            if j == 0:
                values = result.exact
            else:
                values = result.empirical.mean(axis=1)
                lo, hi = np.quantile(result.empirical, [0.1, 0.9], axis=1)
                ax.errorbar(
                    xx - 0.076,
                    values,
                    yerr=[values - lo, hi - values],
                    fmt="none",
                    ecolor=INK,
                    elinewidth=0.55,
                    capsize=0.85,
                    capthick=0.55,
                    zorder=3,
                )
                ax.plot(
                    xx + 0.073,
                    result.ideal,
                    ls="",
                    marker="D",
                    mfc="white",
                    mec=INK,
                    mew=0.6,
                    ms=2.7,
                    zorder=4,
                )
            ax.bar(xx, values - 0.004, bottom=0.004, width=0.34, color=color, lw=0, alpha=0.83)
        ax.axhline(threshold, color=INK, lw=0.8, ls=(0, (2.5, 1.5)), zorder=2)
        ax.set(xlim=(-0.5, len(ticks) - 0.5), ylim=(0.004, 0.23))
        ax.set_xticks(np.arange(len(ticks)), list(map(str, ticks)))
        ax.set_yticks([0.005, 0.01, threshold, 0.1, 0.2], ["0.005", "0.01", "1/32", "0.1", "0.2"])
        ax.minorticks_off()
        ax.grid(axis="y")
        ax.set_xlabel([r"Order $K$", r"Resolution $M$"][j])
        if j == 0:
            ax.set_ylabel(r"Unbinned $W_1$", fontsize=8.7)
        else:
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", left=False, labelleft=False)


def quotients(output, counts, estimates):
    col = Column(141)
    collisions(col, counts)
    spectra(col, estimates)
    resolution(col, estimates)
    col.save(output, "fig4_spectral_estimation_witness")


def lift(ax, odd):
    # The two configurations differ only at the two facing edges.
    angle = np.arange(1, 10, 2) * np.pi / 5
    left = np.column_stack([np.cos(angle) - 1.36, np.sin(angle)])
    right = left * [-1, 1]
    color = RED if odd else BLUE
    for path in (left, right):
        face = np.vstack([path, [0, 0]]) if odd else path
        ax.fill(*face.T, color=color, alpha=0.1, lw=0)
        ax.plot(*path.T, lw=1, color=color)
        ax.scatter(*path.T, s=19, facecolor=color, edgecolor="white", linewidth=0.48, zorder=5)
    if odd:
        ax.plot(*np.array([left[0], right[-1]]).T, color=color, lw=2)
        crossing = np.array([left[-1], right[0]]).T
        ax.plot(*crossing, color="white", lw=3.6)
        ax.plot(*crossing, color=color, lw=2)
    else:
        for path in (left, right):
            ax.plot(*path[[0, -1]].T, color=color, lw=2)
    ax.set(xlim=(-2.7, 2.7), ylim=(-1.2, 1.2), aspect="equal")
    ax.axis("off")


def parity(col):
    col.panel(3, "a", "Parity of a cycle lift")
    for i, label in enumerate([r"Even   $C_5 \sqcup C_5$", r"Odd   $C_{10}$"]):
        x = LEFT + 38 * i
        lift(col.axes(6, 13, x, 33), odd=i == 1)
        col.label(x + 16.5, 21.5, label, color=[BLUE, RED][i], fontsize=8.7)
    ax = col.axes(26, 11)
    x = np.arange(6) / 5
    delta = single_block()
    for a, b, v in zip(x[:-1], x[1:], delta, strict=True):
        color = RED if v > 0 else BLUE
        ax.fill_between([a, b], 0, v, lw=0, color=color, alpha=0.43)
        ax.plot([a, b], [v, v], color=color, lw=1.15, solid_capstyle="butt")
    ax.axhline(0, color=AXIS, lw=0.55)
    ax.vlines(x[1:-1], -0.1, 0.1, lw=0.65, color=AXIS)
    ax.set(xlim=(0, 1), ylim=(-0.12, 0.12), ylabel=r"$\Delta F$", xticks=[])
    ax.set_yticks([-0.1, 0.1], ["−0.1", "+0.1"])
    ax.spines["bottom"].set_visible(False)


def cancellation(col, example, first_distance):
    col.panel(43, "b", "Spectral cancellation")
    col.key(
        RIGHT,
        43,
        [
            Line2D([], [], ls="", marker="s", ms=5, color=c, label=label)
            for c, label in [(RED, "Positive"), (BLUE, "Negative")]
        ],
    )
    # The stored example has eight cycle lengths, four of which differ in parity.
    diff = example.difference
    active = diff != 0
    lengths = example.lengths[active]
    edges = example.edges
    waves = example.waves[active] * diff[active, None]
    total = waves.sum(axis=0)
    assert len(lengths) == 4
    ax = col.axes(48, 19)
    for i, (m, sign) in enumerate(zip(lengths, diff[active], strict=True)):
        # Draw at the actual rational jump locations.
        row = sign * (-1.0) ** np.arange(m)
        ax.bar(
            (np.arange(m) + 0.5) / m,
            0.92,
            1 / m,
            bottom=i,
            lw=0,
            color=np.where(row > 0, RED, BLUE),
        )
    palette = mpl.colors.ListedColormap(["#164A79", "#76B4D6", "#EBF0F3", "#EE9C80", "#A5382B"])
    ax.pcolormesh(
        edges / np.pi,
        [4.2, 5.4],
        total[None, :],
        cmap=palette,
        vmin=-4,
        vmax=4,
        edgecolors="face",
        lw=0.06,
    )
    ax.set(xlim=(0, 1), ylim=(5.4, 0), xticks=[])
    ax.set_yticks([0.46, 1.46, 2.46, 3.46, 4.8], [rf"$m={m}$" for m in lengths] + ["Sum"])
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines[:].set_visible(False)

    # Keep the sine factor continuous within each interval and draw vertical jumps.
    theta = np.linspace(edges[:-1], edges[1:], 12, axis=1)
    weight = np.sin(theta) / (2 * example.lengths.sum())
    integrand = np.abs(total[:, None]) * weight
    envelope = np.abs(waves).sum(axis=0)[:, None] * weight
    u = theta.ravel() / np.pi
    ax = col.axes(69, 17)
    ax.fill_between(u, envelope.ravel(), color="#DDE6EB", lw=0)
    ax.plot(u, envelope.ravel(), color="#8599A7", lw=0.7)
    ax.fill_between(u, integrand.ravel(), color=TEAL, alpha=0.78, lw=0)
    ax.plot(u, integrand.ravel(), color=TEAL, lw=0.6)
    ax.set(xlim=(0, 1), ylim=(0, 0.011), ylabel="Integrand", xlabel=r"$\theta/\pi$")
    ax.set_xticks(np.linspace(0, 1, 6), ["0", "0.2", "0.4", "0.6", "0.8", "1"])
    ax.set_yticks([0, 0.005, 0.01], ["0", "0.005", "0.010"])
    area = -np.diff(np.cos(edges)) @ np.abs(total) / (2 * example.lengths.sum())
    np.testing.assert_allclose(area, first_distance)


def distances(col, samples):
    col.panel(100, "c", "Scaled distance")
    color_key(col, 100, "Pairs per bin", MASS, 50, np.arange(0, 51, 10))
    ax = col.axes(107.5, 24)
    sizes = SCALES
    edges = np.linspace(0, 0.87, 30)
    hist = []
    exact, means = [], []
    for length in sizes:
        vals = samples[length] * length**1.5
        means.append(vals.mean())
        exact.append(exact_mean(length) * length**1.5)
        hist.append(np.histogram(vals, edges)[0])
    assert np.all(np.sum(hist, axis=1) == 128) and np.max(hist) <= 50
    ax.pcolormesh(
        np.arange(len(sizes) + 1) - 0.5,
        edges,
        np.array(hist).T,
        cmap=MASS,
        vmin=0,
        vmax=50,
        edgecolor="face",
        lw=0.06,
    )
    for j in range(1, len(sizes)):
        ax.axvline(j - 0.5, color="white", lw=1.0)
    (theory,) = ax.plot(
        np.arange(len(sizes)), exact, ls="", marker="_", color=RED, ms=12, mew=1.45, label="Exact"
    )
    (obs,) = ax.plot(
        np.arange(len(sizes)),
        means,
        ls="",
        marker="o",
        color=INK,
        ms=3.6,
        mec="white",
        mew=0.5,
        label="Observed",
    )
    col.key(RIGHT - 3, 128, [obs, theory])
    ax.set(xlim=(-0.5, len(sizes) - 0.5), ylim=(edges[0], edges[-1]), xlabel=r"Length scale $L$")
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8], ["0", "0.2", "0.4", "0.6", "0.8"])
    ax.set_xticks(np.arange(len(sizes)), list(map(str, sizes)))
    ax.set_ylabel(r"$L^{3/2}\, W_1$", fontsize=8.7)


def cycles(output, samples, example):
    col = Column(142)
    parity(col)
    cancellation(col, example, samples[16][0])
    distances(col, samples)
    col.save(output, "fig5_quantum_mechanism")
