"""Graph and algorithm illustrations for Figs. 1 and 2."""

from itertools import pairwise

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

from figures import AXIS, BLUE, INK, MASS, RED, TEAL, TYPES, Column
from quotients import SEEDS

SLATE = "#798F9D"


def tint(color, strength):
    return 1 - strength * (1 - np.array(to_rgb(color)))


def drawing(col, x, y, w, h):
    """Canvas in mm, with the origin at the upper left."""
    ax = col.axes(y, h, x, w)
    ax.set(xlim=(0, w), ylim=(h, 0))
    ax.axis("off")
    return ax


def arrow(ax, start, end, color=AXIS, lw=0.85, size=6):
    return ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=size,
            color=color,
            lw=lw,
            shrinkA=0,
            shrinkB=0,
            zorder=3,
        )
    )


def instance(key, graph_data):
    # The rightmost bit of each stored integer is port 1. Label a coset by
    # the eight parity checks, taking the first row as the low bit.
    matrix = (np.array(SEEDS[key])[:, None] >> np.arange(16)) & 1
    assert matrix.shape == (8, 16) and not np.any((matrix @ matrix.T) % 2)
    port = (1 << np.arange(8)) @ matrix
    assert len(np.unique(port)) == 16 and 0 not in port
    vs = np.arange(256)
    bits = (vs[:, None] >> np.arange(8)) & 1
    code = (bits @ matrix) % 2
    assert len(np.unique(code, axis=0)) == 256
    graph = vs[:, None] ^ port
    # A basis starting with the four observed directions partitions the graph
    # into translates of the queried subcube.
    selected = np.array([0, 1, 8, 9])
    span = bits[:16, :4] * port[selected]
    cube = np.bitwise_xor.reduce(span, axis=1)
    assert len(np.unique(cube)) == 16
    expected = vs[:16, None] ^ (1 << np.arange(4))
    assert np.array_equal(graph[cube][:, selected], cube[expected])
    assert np.isin(graph[cube], cube).sum() == 64
    images = cube
    for step in port:
        if step not in images:
            images = np.r_[images, images ^ step]
    assert len(np.unique(images)) == 256
    ordered = np.argsort(images)[graph[images]]
    assert np.array_equal(ordered[:16, selected], expected)
    path = np.r_[0, np.bitwise_xor.accumulate(port[:4])]
    assert len(np.unique(path)) == (5 if key == "TypeI" else 4)
    assert path[-1] == (83 if key == "TypeI" else 0)
    eig = 1 - code.sum(axis=1) / 8
    grid = np.arange(-4, 5) / 4
    counts = (eig[:, None] == grid).sum(axis=0)
    np.testing.assert_array_equal(counts[counts > 0], graph_data.mass * 256)
    np.testing.assert_array_equal(grid[counts > 0], graph_data.atoms)
    return matrix, ordered, path, counts


def binary_matrix(col, center, matrix, color):
    ax = drawing(col, center - 16, 10.5, 32, 16)
    ax.pcolormesh(
        np.arange(17) * 2,
        np.arange(9) * 2,
        matrix,
        vmin=0,
        vmax=1,
        cmap=ListedColormap([tint(color, 0.1), color]),
        edgecolor="white",
        lw=0.38,
    )
    for i in (0, 1, 8, 9):
        ax.plot(2 * i + 1, 16.95, marker="v", color=color, ms=2.7, clip_on=False, mew=0)


def cube_coords():
    bits = (np.arange(16)[:, None] >> np.arange(4)) & 1
    return (bits - 0.5) @ np.array([[1.0, 0], [0, -1.0], [0.36, -0.36], [1.82, 0.39]])


def graph_panel(col, center, neighbors, color):
    ax = drawing(col, center - 15, 28.5, 30, 29)
    # Cosets of the displayed subcube sit in a ring around the root coset.
    angle = np.arange(15) * (2 * np.pi / 15) - np.pi / 2
    xy = cube_coords()
    points = [xy * 4.45]
    for a in angle:
        c, s = np.cos(a), np.sin(a)
        points.append(xy @ np.array([[-s, c], [c, s]]) * 1.42 + [c * 12.3, s * 12.3])
    pos = np.vstack(points) + [15, 14.5]
    u, port = np.where(np.arange(256)[:, None] < neighbors)
    v = neighbors[u, port]
    assert len(v) == 2048 and (v < 16).sum() == 32
    # Port 10 is the fourth cube direction, drawn dashed at both scales.
    for mask, shade, lw, alpha in [
        (u // 16 != v // 16, "#607E92", 0.15, 0.085),
        ((u // 16 == v // 16) & (u >= 16), "#607E92", 0.27, 0.71),
        ((v < 16) & (port != 9), color, 0.69, 1.0),
    ]:
        arcs = np.stack([pos[u[mask]], pos[v[mask]]], axis=1)
        ax.add_collection(LineCollection(arcs, colors=shade, lw=lw, alpha=alpha))
    fourth = (v < 16) & (port == 9)
    ax.add_collection(
        LineCollection(
            np.stack([pos[u[fourth]], pos[v[fourth]]], axis=1),
            colors=color,
            lw=0.54,
            ls=(0, (1.8, 1.45)),
            alpha=0.84,
        )
    )
    ax.scatter(*pos[16:].T, c=SLATE, s=1.65, lw=0)
    ax.scatter(*pos[:16].T, c=color, s=7, edgecolor="white", lw=0.4, zorder=4)
    ax.scatter(*pos[0], s=10, facecolor=INK, edgecolor="white", lw=0.38, zorder=5)


def subcube(ax, color):
    xy = cube_coords() * 6.95 + [11.9, 7.5]
    for j in [3, 2, 1, 0]:
        pairs = [(u, u ^ (1 << j)) for u in range(16) if (u >> j) & 1]
        ax.add_collection(
            LineCollection(
                xy[np.array(pairs)],
                lw=0.67 if j == 3 else 0.9,
                colors=tint(color, 0.77) if j == 3 else color,
                ls=(0, (2.3, 1.8)) if j == 3 else "solid",
            )
        )
    for x in [0, 8]:
        ax.fill(*xy[[x, x + 1, x + 3, x + 2]].T, color=color, alpha=0.08, lw=0, zorder=0)
        ax.fill(*xy[[x + 1, x + 5, x + 7, x + 3]].T, color=color, alpha=0.19, lw=0, zorder=0)
        ax.fill(*xy[[x + 2, x + 3, x + 7, x + 6]].T, color=color, alpha=0.13, lw=0, zorder=0)
    ax.scatter(*xy.T, s=8, fc="white", ec=color, lw=0.65, zorder=3)
    ax.scatter(*xy[0], s=17, fc=INK, ec="white", lw=0.55, zorder=4)


def path_test(ax, path, color):
    # The second test uses a different port sequence from the subcube.
    closed = path[0] == path[-1]
    xy = np.array(
        [[28, 11.35], [28, 3.65], [35.7, 3.65], [35.7, 11.35], [28 if closed else 31.25, 11.35]]
    )
    for p, q in pairwise(xy):
        direction = (q - p) / np.linalg.norm(q - p)
        arrow(ax, p, q - direction * 0.68, color=color, lw=0.79, size=5.3)
    labels = [(26.05, 7.5), (31.85, 1.6), (37.65, 7.5), (31.85 if closed else 33.48, 13.4)]
    for i, (x, y) in enumerate(labels, start=1):
        ax.text(x, y, str(i), fontsize=6.5, ha="center", va="center", color=AXIS)
    ax.scatter(*xy[1:-1].T, s=10, fc="white", ec=color, lw=0.68, zorder=4)
    ax.scatter(*xy[0], s=18, fc=INK, ec="white", lw=0.5, zorder=5)
    if not closed:
        ax.scatter(*xy[-1], s=17, fc=color, ec="white", lw=0.5, zorder=5)


def global_spectra(col, counts):
    x = np.arange(-4, 5) / 4
    witness = np.abs(x * 2 - np.rint(x * 2)) / 2
    masses = counts / 256
    np.testing.assert_array_equal(masses @ witness, [1 / 8, 0])
    assert np.abs(np.cumsum(masses[0] - masses[1])).sum() / 4 == 1 / 8
    col.panel(85, "c", "Spectral multiplicities")
    col.label(84, 85, r"$W_1(\rho_{\rm I},\rho_{\rm II})=1/8$", "right", fontsize=8.5)
    ax = col.axes(89, 13, 14, 70)
    ax.set(xlim=(-0.5, 8.5), ylim=(2, 0))
    ax.axis("off")
    for j, (_, color) in enumerate(TYPES):
        col.label(
            12.5,
            92.25 + j * 6.5,
            ["Type I", "Type II"][j],
            "right",
            weight="bold",
            fontsize=7,
            color=color,
        )
        for i, n in enumerate(counts[j]):
            # Equal counts have equal tint strengths in the two rows.
            level = n / counts.max()
            face = tint(color, min(1, 0.15 + 2.65 * level)) * (1 - 0.50 * level) if n else "#F3F5F7"
            ax.add_patch(Rectangle((i - 0.486, j + 0.025), 0.972, 0.95, lw=0, fc=face))
            ax.text(
                i,
                j + 0.5,
                str(n),
                ha="center",
                va="center",
                fontsize=7.4,
                weight="bold" if n >= 64 else "normal",
                color="white" if n >= 64 else INK if n else AXIS,
            )
    ax = col.axes(103.5, 9, 14, 70)
    ax.set(xlim=(-1.125, 1.125), ylim=(0, 0.31))
    ax.fill_between(x, 0, witness, color=tint(TEAL, 0.13))
    active = np.flatnonzero((counts[0] > 0) & (witness > 0))
    np.testing.assert_array_equal(x[active], [-0.25, 0.25])
    for i in active:
        ax.fill_between(x[i - 1 : i + 2], 0, witness[i - 1 : i + 2], color=tint(RED, 0.19))
    ax.plot(x, witness, color=TEAL, lw=1.05)
    ax.scatter(x, witness, s=10, fc="white", ec=TEAL, lw=0.7, zorder=4, clip_on=False)
    ax.vlines(x[active], witness[active], 0.36, color=RED, lw=0.65, ls=(0, (1, 1.5)), clip_on=False)
    ax.scatter(x[active], witness[active], s=18, fc=RED, ec="white", lw=0.45, zorder=5)
    ax.set_xticks(x, ["−1", "−¾", "−½", "−¼", "0", "¼", "½", "¾", "1"], fontsize=7.4)
    ax.set_yticks([0, 0.25], ["0", "¼"])
    ax.set_ylabel(r"$f_{16}$", rotation=0, labelpad=5, va="center", fontsize=9)
    ax.set_xlabel(r"Eigenvalue $\lambda$", labelpad=2.5)


def separation(output, graphs):
    """Show the common four-port transcript and the distinct full spectra."""
    col = Column(123)
    col.panel(3, "a", "Code quotients")
    col.label(84, 3, r"$n=256,\quad d=16$", "right", fontsize=8.5)
    col.panel(60, "b", "Local port queries")
    col.key(84, 60, [Line2D([], [], marker="o", color=INK, ms=4, ls="", label="Starting vertex")])
    separator = drawing(col, 43.3, 63, 0.4, 18)
    separator.plot([0.2, 0.2], [0, 18], lw=0.55, color="#D9E1E6")
    counts = []
    for i, (key, color) in enumerate(TYPES):
        center = 22.6 + i * 41.8
        matrix, neighbors, path, freq = instance(key, graphs[i])
        counts.append(freq)
        label = ["I", "II"][i]
        col.label(
            center,
            7.6,
            "Type " + label + rf"   $Q_{{16}}/C_{{\rm {label}}}$",
            weight="bold",
            color=color,
            fontsize=8,
        )
        binary_matrix(col, center, matrix, color)
        graph_panel(col, center, neighbors, color)
        ax = drawing(col, center - 20.2, 62, 39.6, 15)
        subcube(ax, color)
        path_test(ax, path, color)
        col.label(center - 8.3, 79.6, "Ports 1, 2, 9, 10", fontsize=7, color=AXIS)
        col.label(
            center + 11.65,
            79.6,
            "Closed walk" if path[0] == path[-1] else "Open walk",
            fontsize=7,
            color=color,
            weight="bold",
        )
    global_spectra(col, np.array(counts))
    col.save(output, "fig1_spectral_separation")


def algorithm(output):
    """Follow one nine-vertex graph through the five stages of Figure 2."""
    # Normalize once, before zeroing the hub's row and column at cutoff 3.
    adj = np.zeros((9, 9))
    for i in range(8):
        adj[i + 1, (i + 1) % 8 + 1] = 1
        if i % 2 == 0:
            adj[0, i + 1] = 1
    adj += adj.T
    degrees = adj.sum(axis=0)
    keep = degrees <= 3
    normalized = adj / np.sqrt(np.outer(degrees, degrees))
    truncated = normalized * np.outer(keep, keep)
    # With the SI's left-closed dyadic bins, all three zero modes belong
    # to [0, 1/4). Their common leaf center is +1/8, not zero.
    eigs = np.linalg.eigvalsh(truncated).round(10)
    np.testing.assert_array_equal(eigs, -eigs[::-1])
    assert np.count_nonzero(eigs == 0) == 3
    counts, _ = np.histogram(eigs, bins=np.linspace(-1, 1, 9))
    np.testing.assert_array_equal(counts, [1, 2, 0, 0, 3, 0, 2, 1])

    col = Column(40, width=180)
    ax = drawing(col, 0, 0, col.w, col.h)
    navy, slate, mid = "#193958", "#536C7D", "#AABFCC"
    dark_teal = "#006D61"

    def put(x, y, text, size, color=INK, bold=False):
        ax.text(
            x,
            y,
            text,
            ha="center",
            va="center",
            color=color,
            fontsize=size,
            weight="bold" if bold else "normal",
            zorder=8,
        )

    def line(x, y, u, v, color, width, style="-"):
        ax.plot([x, u], [y, v], color=color, lw=width, ls=style, solid_capstyle="round", zorder=2)

    def dot(x, y, radius, color, edge="white", lw=0.48):
        ax.add_patch(Circle((x, y), radius, fc=color, ec=edge, lw=lw, zorder=6))

    def network(center, cut=False):
        theta = np.arange(8) * np.pi / 4
        xy = np.r_[
            [[center, 16.2]], np.c_[center + 8.25 * np.cos(theta), 16.2 + 8.25 * np.sin(theta)]
        ]
        for a, b in np.argwhere(np.triu(truncated if cut else normalized)):
            line(*xy[a], *xy[b], RED if a == 0 else BLUE, 1.18)
        for point in xy[1:]:
            dot(*point, 0.94, BLUE)
        if cut:
            dot(center, 16.2, 1.04, "white", mid, 0.76)
        else:
            dot(center, 16.2, 1.16, RED)

    def ticks(start, width):
        for fraction, label in zip([0, 0.5, 1], ["−1", "0", "1"], strict=True):
            put(start + width * fraction, 25.7, label, 6.4, AXIS)

    for center, heading in [
        (13, "Local queries"),
        (44.2, "Degree truncation"),
        (79.8, "Phase estimation"),
        (121, "Amplitude estimation"),
    ]:
        put(center, 3.7, heading, 8.5, INK, True)
    put(162.6, 3.7, "Reconstruction", 8.5, dark_teal, True)
    network(13)
    network(44.2, cut=True)
    for start, end, color in [
        (23.8, 33.4, navy),
        (55, 63.1, navy),
        (95.5, 102.8, navy),
        (138.8, 146, TEAL),
    ]:
        arrow(ax, (start, 16.2), (end, 16.2), color, 0.95, 7.1).set_zorder(4)
    put(28.6, 12.8, r"$d_v>\Delta$", 7.55, RED)
    put(59.05, 12.5, r"Walk $Q$", 7.3, navy)
    put(59.05, 20.0, r"$(I\otimes T)|\Phi\rangle$", 7.5, navy)
    put(13, 29.6, r"$\mathrm{deg}(v),\ \mathrm{nbr}(v,i)$", 8.5, AXIS)
    put(44.2, 29.6, r"$B=P_L N P_L$", 8.5, AXIS)

    # Project the nonnegative phase representatives onto the eigenvalue axis.
    theta = np.linspace(0, np.pi, 150)
    center, base, radius = 79.8, 23.6, 14.6
    arc_x, arc_y = center + radius * np.cos(theta), base - radius * np.sin(theta)
    ax.fill_between(arc_x, base, arc_y, color=tint(BLUE, 0.07), lw=0)
    ax.plot(arc_x, arc_y, color=BLUE, lw=0.9)
    line(center - radius, base, center + radius, base, slate, 0.67)
    for eig, n in zip(*np.unique(eigs, return_counts=True), strict=True):
        pos, top = center + radius * eig, base - radius * np.sqrt(1 - eig * eig)
        line(pos, top, pos, base, BLUE, 0.56, (0, (2, 1.8)))
        dot(pos, top, 0.88, BLUE)
        ax.add_patch(
            Rectangle((pos - 1.11, base - 1.94 * n), 2.22, 1.94 * n, fc=BLUE, ec="none", zorder=5)
        )
    ticks(center - radius, 2 * radius)
    put(center, 29.6, r"$\lambda=\cos\theta$", 8.5, AXIS)
    put(99.2, 12.8, r"$S,S^\dagger$", 7.45, navy)

    # Both the dyadic hierarchy and the leaf-center masses use the same spectrum.
    for level, k in enumerate([2, 4, 8]):
        for i, n in enumerate(counts.reshape(k, -1).sum(axis=1)):
            ax.add_patch(
                Rectangle(
                    (105.4 + 31.2 / k * i, 8.5 + 4.96 * level),
                    31.2 / k,
                    4.96,
                    fc=MASS(n / 8),
                    ec="white",
                    lw=0.62,
                )
            )
    ticks(105.4, 31.2)
    put(121, 29.6, r"$\tilde p^{(\ell)}_k\approx\nu(I_{\ell,k})$", 8.5, AXIS)
    put(142.4, 12.8, "LP", 7.25, dark_teal, True)
    line(148.5, 23.5, 176.7, 23.5, slate, 0.58)
    for i, n in enumerate(counts):
        pos = 148.5 + (i + 0.5) * 28.2 / 8
        if n:
            top = 23.5 - n / counts.max() * 13.3
            line(pos, 23.5, pos, top, TEAL, 1.35)
            dot(pos, top, 0.79, TEAL, "white", 0.42)
        else:
            line(pos, 23.5, pos, 24.1, "#658196", 0.52)
    ticks(148.5, 28.2)
    put(162.6, 29.6, r"$W_1(\widehat\rho,\rho_N)\leq\varepsilon$", 8.5, dark_teal)

    # Group the reversible sampler separately from its repeated use and
    # the final classical fit. Each cost is centered under its own stage.
    costs = [
        (
            1,
            96.8,
            BLUE,
            navy,
            r"$\widetilde O(\varepsilon^{-2})$ graph queries per call to $S$ or $S^\dagger$",
        ),
        (101.6, 140.4, BLUE, navy, r"$\widetilde O(\varepsilon^{-1})$ sampler calls"),
        (145.2, 179, TEAL, dark_teal, r"$\widetilde O(\varepsilon^{-2})$ classical time"),
    ]
    for left, right, rule, color, label in costs:
        ax.plot(
            [left, left, right, right],
            [33.2, 34.2, 34.2, 33.2],
            color=tint(rule, 0.68),
            lw=0.58,
            solid_capstyle="round",
        )
        put((left + right) / 2, 37.35, label, 7.85, color)
    col.save(output, "fig2_quantum_advantage")
