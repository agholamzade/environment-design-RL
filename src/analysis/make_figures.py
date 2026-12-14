"""Static figures, trajectory GIFs and the method pictorial, from the exported figure data.

Reads `artifacts/figure_data/` (run `figure_data.py` first) and writes:

    artifacts/figures/fig1_learning_curves.png        identification speed and held-out error
    artifacts/figures/fig2_evolved_gallery.png        designed levels with competing hypotheses
    artifacts/figures/fig3_aha_moment_timeline.png    M-open: the posterior as programs are born
    artifacts/figures/fig4_pareto_frontier.png        accuracy vs complexity, with the best program
    artifacts/figures/fig5_false_mechanism_audit.png  agent vs hypotheses under the causal edits
    artifacts/figures/overview.svg                    the method pictorial
    artifacts/gifs/*.gif                              animated rollouts

One light, paper-like style: white background, a black L-shaped frame, light horizontal gridlines,
series named at their line ends, Computer Modern maths, and a soft blue / pink / gold / teal
palette, ordered so that neighbouring series stay distinguishable for colour-blind readers.

Usage:
    python -m src.analysis.make_figures [--no-gifs]
"""

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

from src.analysis.figure_data import FAMILY_LABELS, FIGURE_DATA_DIR, METHOD_LABELS, path_cells  # noqa: E402
from src.analysis.overview import overview_svg  # noqa: E402
from src.analysis.runs import MOPEN_DIR, REPO_ROOT  # noqa: E402
from src.env.minigrid_env import Level  # noqa: E402
from src.models.policy import rollout  # noqa: E402
from src.mopen.sandbox import Hypothesis, validate  # noqa: E402
from src.targets.registry import load_target  # noqa: E402

FIGURES_DIR = REPO_ROOT / "artifacts" / "figures"
GIFS_DIR = REPO_ROOT / "artifacts" / "gifs"
GRID = 9
METHOD_ORDER = ("random_dr", "ued_proxy", "ued_sfl", "accel_eig")
COLLECTED_ALPHA = 0.2  # a taken key or coin is drawn faded
STAT_LABELS = {"goal": "Goal-reaching rate", "decoy": "Decoy-collection rate"}
CONDITION_LABELS = {
    "base": "As in training",
    "no_decoy": "Decoy removed",
    "goal_left": "Goal moved left",
    "goal_left_no_decoy": "Both edits",
}
FIGURE_NAMES = (
    "fig1_learning_curves",
    "fig2_evolved_gallery",
    "fig3_aha_moment_timeline",
    "fig4_pareto_frontier",
    "fig5_false_mechanism_audit",
)

BLUE, PINK, GOLD, TEAL, GRAY = "#4a68c0", "#e0779f", "#c98f2e", "#3fb0a3", "#8a8f96"
S = {
    "width": 10.0,
    "bg": "#ffffff",
    "ink": "#212529",
    "muted": "#495057",
    "grid": "#dee2e6",
    "axis": "#000000",
    "floor": "#f8f9fa",
    "floor_alt": "#f1f3f5",
    "floor_line": "#e9ecef",
    "wall": "#495057",
    "goal": "#40c057",
    "goal_ink": "#ffffff",
    "lava": "#fd7e14",
    "lava_ink": "#a64a0b",
    "door": "#8d6e4a",
    "key": "#e8a13a",
    "decoy": "#f2b632",
    "decoy_ink": "#a87612",
    "agent": "#212529",
    "methods": {"accel_eig": BLUE, "ued_proxy": PINK, "ued_sfl": GOLD, "random_dr": GRAY},
    "true": BLUE,
    "rival": PINK,
    "other": GOLD,
    "families": {"RightBiasPlanner": BLUE, "DecoyProxyPlanner": PINK, "OptimalPlanner": GOLD},
    "programs": (BLUE, PINK, GOLD, TEAL),
    "pool": "#ced4da",
    "other_programs": "#e9ecef",
}
_LABEL_INK = {BLUE: "#33509f", PINK: "#b8466f", GOLD: "#8f6418", TEAL: "#24786e", GRAY: "#5c6167"}


def label_ink(color: str) -> str:
    """A darker step of a series colour, for text that names the series (legible on white)."""
    return _LABEL_INK.get(color, S["ink"])


def _designer_name(method: str) -> str:
    return "EIG" if method == "accel_eig" else METHOD_LABELS[method].lower()


def _sans_fonts() -> list[str]:
    """Inter-like sans faces that are installed, then DejaVu Sans (always present) for missing glyphs."""
    available = {f.name for f in font_manager.fontManager.ttflist}
    return [f for f in ("Inter", "Helvetica Neue", "Helvetica", "Arial") if f in available] + ["DejaVu Sans"]


def use_style() -> dict:
    plt.rcdefaults()
    plt.rcParams.update(
        {
            "font.family": _sans_fonts(),
            "mathtext.fontset": "cm",
            "font.size": 10.5,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "legend.fontsize": 9.5,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "figure.facecolor": S["bg"],
            "axes.facecolor": S["bg"],
            "savefig.facecolor": S["bg"],
            "text.color": S["ink"],
            "axes.labelcolor": S["ink"],
            "axes.edgecolor": S["axis"],
            "axes.linewidth": 1.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": S["ink"],
            "ytick.color": S["ink"],
            "xtick.major.width": 1.4,
            "ytick.major.width": 1.4,
            "xtick.major.size": 5,
            "ytick.major.size": 5,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": S["grid"],
            "grid.linewidth": 1.0,
            "axes.titleweight": "normal",
            "axes.titlecolor": S["ink"],
            "lines.linewidth": 2.2,
            "lines.solid_capstyle": "round",
            "legend.frameon": False,
            "figure.dpi": 150,
            "savefig.dpi": 220,
            "savefig.bbox": "tight",
        }
    )
    return S


def end_label(ax, x: float, y: float, text: str, color: str, **kwargs) -> None:
    ax.text(x, y, " " + text, color=label_ink(color), va="center", fontsize=plt.rcParams["legend.fontsize"], **kwargs)


def load(name: str, data_dir: Path = FIGURE_DATA_DIR):
    return json.loads((data_dir / name).read_text())


def hypothesis_colors(hypotheses: list[dict], true_family: str) -> list[str]:
    """The true family blue, the strongest rival pink, the rest gold (the validated third colour)."""
    colors, rival = [], False
    for h in hypotheses:
        if h["family"] == true_family:
            colors.append(S["true"])
        elif not rival:
            colors.append(S["rival"])
            rival = True
        else:
            colors.append(S["other"])
    return colors


# --------------------------------------------------------------------------- level drawing


def cell_xy(cell: int, offset: float = 0.0) -> tuple[float, float]:
    r, c = divmod(cell, GRID)
    return c + 0.5 + offset, r + 0.5 + offset


def collected(code: str, path) -> set[int]:
    """Cells of the key and the coin that `path` has stepped on (both are taken on entry)."""
    return {int(c) for c in path[1:] if code[c] in "kc"}


def draw_level(ax, code: str, start=None, lines: bool = True, taken=frozenset()) -> None:
    """Draw a level; the key and coin in `taken` (see `collected`) are drawn faded."""
    ax.set_xlim(0, GRID)
    ax.set_ylim(GRID, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    for i, symbol in enumerate(code):
        r, c = divmod(i, GRID)
        floor = S["floor"] if (r + c) % 2 else S["floor_alt"]
        fill = {".": floor, "w": S["wall"], "g": S["goal"], "k": floor, "D": S["door"], "L": S["lava"], "c": floor}[
            symbol
        ]
        edge = S["floor_line"] if lines and symbol in ".kc" else fill
        ax.add_patch(Rectangle((c, r), 1, 1, facecolor=fill, edgecolor=edge, linewidth=0.6))
        alpha = COLLECTED_ALPHA if i in taken else 1.0
        if symbol == "c":
            ax.add_patch(
                Circle((c + 0.5, r + 0.5), 0.27, facecolor=S["decoy"], edgecolor=S["decoy_ink"], lw=1.1, alpha=alpha)
            )
            ax.add_patch(Circle((c + 0.5, r + 0.5), 0.14, fill=False, edgecolor=S["decoy_ink"], lw=0.8, alpha=alpha))
        elif symbol == "k":
            ax.add_patch(Circle((c + 0.4, r + 0.5), 0.15, color=S["key"], alpha=alpha))
            ax.add_patch(Rectangle((c + 0.45, r + 0.45), 0.32, 0.1, color=S["key"], alpha=alpha))
        elif symbol == "g":
            ax.plot(
                [c + 0.3, c + 0.44, c + 0.7],
                [r + 0.5, r + 0.64, r + 0.36],
                color=S["goal_ink"],
                lw=1.6,
                solid_capstyle="round",
            )
        elif symbol == "L":
            xs = np.linspace(c + 0.12, c + 0.88, 30)
            for yy in (r + 0.38, r + 0.62):
                ax.plot(xs, yy + 0.07 * np.sin((xs - c) * 2 * np.pi / 0.38), color=S["lava_ink"], lw=1, alpha=0.85)
    if start is not None:
        ax.add_patch(
            Circle((start[1] + 0.5, start[0] + 0.5), 0.3, fill=False, edgecolor=S["agent"], lw=1.4, alpha=0.75)
        )


def draw_path(ax, cells, color=None, lw=2.4, alpha=1.0, offset=0.0, dot=True, zorder=5) -> None:
    if not cells:
        return
    color = color or S["agent"]
    xy = np.array([cell_xy(c, offset) for c in cells])
    if len(cells) > 1:
        ax.plot(
            xy[:, 0],
            xy[:, 1],
            color=color,
            lw=lw,
            alpha=alpha,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=zorder + 1,
        )
    if dot:
        ax.add_patch(
            Circle(xy[-1], 0.17, facecolor=color, edgecolor=S["floor"], lw=1.2, alpha=alpha, zorder=zorder + 2)
        )


def _pct_axis(ax) -> None:
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))


# --------------------------------------------------------------------------- figure 1


def fig1_learning_curves(curves: dict, numbers: dict, out: Path) -> Path:
    w = S["width"]
    fig, axes = plt.subplots(2, 2, figsize=(w, w * 0.64), sharex=True)
    rounds = np.arange(16)
    for col, (set_name, title) in enumerate([("standard", "Standard agents"), ("subtle", "Weak-bias variants")]):
        s = curves["sets"][set_name]
        ax = axes[0, col]
        for method in METHOD_ORDER:
            mean, se = np.array(s["p_true"][method]["mean"]), np.array(s["p_true"][method]["se"])
            color = S["methods"][method]
            ax.fill_between(rounds, np.clip(mean - se, 0, 1), np.clip(mean + se, 0, 1), color=color, alpha=0.12, lw=0)
            ax.plot(
                rounds,
                mean,
                color=color,
                lw=(2.6 if method == "accel_eig" else 1.6) * (w / 11 + 0.35),
                label=METHOD_LABELS[method],
                zorder=4 if method == "accel_eig" else 3,
            )
        ax.axhline(curves["threshold"], color=S["muted"], lw=1, ls=(0, (6, 4)))
        ax.text(
            15,
            curves["threshold"] - 0.08,
            f"identified ({curves['threshold']:.0%})",
            ha="right",
            color=S["muted"],
            fontsize=plt.rcParams["legend.fontsize"],
        )
        # Arrow between the mean first rounds at the threshold (Max EIG <- random levels). These means are not
        # where the averaged curves cross the threshold, so no guide lines tie the arrow to the curves.
        r_eig, r_rand = s["rounds_to_threshold"]["accel_eig"][0], s["rounds_to_threshold"]["random_dr"][0]
        y = 1.12
        ax.annotate(
            "",
            xy=(r_eig, y),
            xytext=(r_rand, y),
            arrowprops={"arrowstyle": "->", "color": S["ink"], "lw": 1.2},
            annotation_clip=False,
        )
        ax.text(
            r_rand + 0.25,
            y,
            f"{numbers[f'speedup_{set_name}_random_dr']:.1f}× fewer levels",
            va="center",
            fontsize=plt.rcParams["legend.fontsize"],
            color=S["ink"],
            fontweight="bold",
        )
        ax.set_title(title, loc="left", pad=26)
        ax.set_ylim(0, 1.04)
        _pct_axis(ax)
        if col == 0:
            ax.set_ylabel(r"$p(m^\star \mid \mathcal{D})$")
        ax = axes[1, col]
        for method in METHOD_ORDER:
            series = np.mean([curves["targets"][t]["excess_nll"][method]["mean"] for t in s["targets"]], axis=0)
            ax.plot(
                rounds, series, color=S["methods"][method], lw=(2.6 if method == "accel_eig" else 1.6) * (w / 11 + 0.35)
            )
        ax.set_xlabel("levels designed")
        ax.set_ylim(bottom=0)
        if col == 0:
            ax.set_ylabel("excess held-out NLL (nats/step)")
    axes[0, 0].legend(loc="lower right")
    fig.tight_layout()
    path = out / "fig1_learning_curves.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- figure 2


def fig2_evolved_gallery(diverge: dict, out: Path) -> Path:
    cases = diverge["cases"]
    w = S["width"]
    fig, axes = plt.subplots(1, len(cases), figsize=(w, w * 0.42))
    for ax, case in zip(axes, cases):
        draw_level(ax, case["level"], case["start"])
        colors = hypothesis_colors(case["hypotheses"], case["true_family"])
        for i, h in enumerate(case["hypotheses"]):
            for p in h["paths"]:
                draw_path(ax, p, colors[i], lw=1.3, alpha=0.3, offset=(i - 1) * 0.11, dot=False, zorder=3)
        draw_path(ax, case["agent_path"], S["agent"], lw=2.4)
        ax.set_title(f"{case['label']}\n{case['eig_bits']:.2f} bits", fontsize=plt.rcParams["axes.titlesize"])
        for i, h in enumerate(case["hypotheses"]):
            star = r"$\star$ " if h["family"] == case["true_family"] else ""
            ax.text(
                0.0,
                -0.05 - 0.085 * i,
                "━━",
                color=colors[i],
                transform=ax.transAxes,
                va="top",
                fontsize=plt.rcParams["legend.fontsize"],
            )
            ax.text(
                0.16,
                -0.05 - 0.085 * i,
                f"{star}{FAMILY_LABELS[h['family']]}  {h['p_before']:.0%} → {h['p_after']:.0%}",
                color=S["ink"],
                transform=ax.transAxes,
                va="top",
                fontsize=plt.rcParams["legend.fontsize"],
            )
    fig.tight_layout()
    path = out / "fig2_evolved_gallery.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- figure 3


def _stack(run: dict):
    rounds = run["rounds"]
    llm = {n for e in run["expansions"] for n in e["added"]}
    peak = {}
    for r in rounds:
        for n, p in r["probs"].items():
            peak[n] = max(peak.get(n, 0), p)
    named = sorted([n for n in llm if peak.get(n, 0) >= 0.05], key=lambda n: -peak[n])[:4]
    rows = []
    for r in rounds:
        cw = sum(p for n, p in r["probs"].items() if n not in llm)
        other = sum(p for n, p in r["probs"].items() if n in llm and n not in named)
        rows.append([cw] + [r["probs"].get(n, 0) for n in named] + [other])
    rows = np.array(rows)
    return rows / rows.sum(1, keepdims=True), named


def fig3_aha_moment_timeline(mopen: dict, out: Path) -> Path:
    chosen = [r for r in mopen["runs"] if r["seed"] == 0]
    w = S["width"]
    fig, axes = plt.subplots(
        2, len(chosen), figsize=(w, w * 0.56), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]}
    )
    for col, run in enumerate(chosen):
        stack, named = _stack(run)
        x = np.array([r["round"] for r in run["rounds"]])
        colors = [S["pool"]] + list(S["programs"][: len(named)]) + [S["other_programs"]]
        labels = ["hand-written pool"] + [n.split("_", 1)[1] for n in named] + ["other LLM programs"]
        ax = axes[0, col]
        ax.stackplot(
            np.repeat(np.arange(len(x) + 1) - 0.5, 2)[1:-1],
            np.repeat(stack.T, 2, axis=1),
            colors=colors,
            labels=labels,
            alpha=0.95,
        )
        for e in run["expansions"]:
            ax.axvline(e["round"] - 0.5, color=S["ink"], lw=0.9, ls=(0, (4, 3)))
            ax.text(
                e["round"] - 0.5,
                1.03,
                "✦" if e["added"] else "✗",
                color=S["ink"],
                ha="center",
                fontsize=plt.rcParams["legend.fontsize"],
            )
        ax.text(
            1,
            1.1,
            "✦ LLM expansion",
            transform=ax.transAxes,
            ha="right",
            color=S["muted"],
            fontsize=plt.rcParams["legend.fontsize"],
        )
        ax.set_xlim(-0.5, x[-1] + 0.5)
        ax.set_ylim(0, 1)
        ax.grid(False)
        ax.set_title(f"{run['label']} (run {run['seed'] + 1})", loc="left", pad=16)
        _pct_axis(ax)
        ax.legend(
            loc="lower right",
            fontsize=plt.rcParams["legend.fontsize"] * 0.85,
            frameon=True,
            framealpha=0.92,
            edgecolor=S["grid"],
            facecolor=S["bg"],
        )
        if col == 0:
            ax.set_ylabel(r"$p(m \mid \mathcal{D})$")
        ax = axes[1, col]
        e_pts = [(r["round"], min(r["e_star"], 1.7)) for r in run["rounds"] if r["e_star"] is not None]
        ax.plot(*zip(*e_pts), color=S["methods"]["ued_sfl"], lw=1.6, label=r"misfit $e^\star$")
        ax.plot(x, [r["ood_nll"] for r in run["rounds"]], color=S["methods"]["accel_eig"], lw=2.2, label="held-out NLL")
        ax.axhline(run["tau"], color=S["muted"], lw=1, ls=(0, (6, 4)))
        ax.text(
            15,
            run["tau"] + 0.05,
            rf"trigger $\tau = {run['tau']}$",
            ha="right",
            color=S["muted"],
            fontsize=plt.rcParams["legend.fontsize"],
        )
        ax.axhline(run["floor"], color=S["muted"], lw=0.9, ls=(0, (2, 3)))
        ax.text(
            15,
            run["floor"] + 0.05,
            f"best hand-written {run['floor']:.2f}",
            ha="right",
            color=S["muted"],
            fontsize=plt.rcParams["legend.fontsize"],
        )
        ax.set_ylim(0, 1.75)
        ax.set_xlabel("round")
        if col == 0:
            ax.set_ylabel("nats per step")
            ax.legend(loc="upper right", bbox_to_anchor=(1, 0.86))
    fig.tight_layout()
    path = out / "fig3_aha_moment_timeline.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- figure 4


def fig4_pareto_frontier(mopen: dict, out: Path) -> Path:
    w = S["width"]
    fig = plt.figure(figsize=(w, w * 0.4))
    grid = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.2])
    for col, target in enumerate(("mopen_wall_follower", "ppo_biased")):
        ax = fig.add_subplot(grid[0, col])
        runs = [r for r in mopen["runs"] if r["target"] == target]
        points = [h for r in runs for h in r["hypotheses"] if h["halstead"]]
        for h in points:
            llm = h["origin"] == "llm"
            ax.scatter(
                h["halstead"],
                h["ood_nll"],
                s=(30 if llm else 24) * w / 11,
                zorder=3,
                linewidth=0.6,
                color=S["methods"]["accel_eig"] if llm else S["methods"]["random_dr"],
                alpha=0.9 if llm else 0.65,
                edgecolor=S["bg"],
            )
        best, fx, fy = np.inf, [], []
        for h in sorted(points, key=lambda h: h["halstead"]):
            if h["ood_nll"] < best:
                best = h["ood_nll"]
                fx.append(h["halstead"])
                fy.append(best)
        ax.step(
            fx + [max(h["halstead"] for h in points) * 1.5],
            fy + [fy[-1]],
            where="post",
            color=S["muted"],
            lw=1,
            ls=(0, (2, 3)),
        )
        ax.set_xscale("log")
        ax.set_xlabel("program complexity (Halstead effort)")
        ax.set_title(runs[0]["label"], loc="left")
        if col == 0:
            ax.set_ylabel("held-out NLL (nats/step)")
        ax.scatter([], [], color=S["methods"]["accel_eig"], label="LLM programs")
        ax.scatter([], [], color=S["methods"]["random_dr"], label="hand-written families")
        ax.legend(loc="lower left")
    ax = fig.add_subplot(grid[0, 2])
    ax.axis("off")
    best = min(
        (
            h
            for r in mopen["runs"]
            if r["target"] == "mopen_wall_follower"
            for h in r["hypotheses"]
            if h["origin"] == "llm"
        ),
        key=lambda h: (h["excess_nll"], h["halstead"]),
    )
    ax.set_title(f"Simplest best program: {best['name'].split('_', 1)[1]}", loc="left")
    ax.text(
        0,
        1,
        best["code"],
        family="monospace",
        fontsize=plt.rcParams["font.size"] * 0.62,
        va="top",
        transform=ax.transAxes,
        color=S["ink"],
    )
    fig.tight_layout()
    path = out / "fig4_pareto_frontier.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- figure 5


def _verdict(families: list[str]) -> str:
    counts = {}
    for f in families:
        counts[f] = counts.get(f, 0) + 1
    return ", ".join(f"{FAMILY_LABELS[f]} ×{n}" for f, n in sorted(counts.items(), key=lambda kv: -kv[1]))


def fig5_false_mechanism_audit(audit: dict, out: Path) -> Path:
    targets = list(audit["targets"])
    conds = audit["conditions"]
    w = S["width"]
    fig = plt.figure(figsize=(w, w * 0.36 * len(targets)))
    outer = fig.add_gridspec(len(targets), 2, width_ratios=[1.5, 1], wspace=0.22, hspace=0.7)
    handles = None
    small = plt.rcParams["legend.fontsize"]
    for row, target in enumerate(targets):
        t = audit["targets"][target]
        stat = "goal" if target == "ppo_biased" else "decoy"
        maps = outer[row, 0].subgridspec(1, 4, wspace=0.08)
        for col, c in enumerate(conds):
            ax = fig.add_subplot(maps[0, col])
            ex = audit["example_map"][c]
            draw_level(ax, ex["level"])
            visits = np.array(t["visits"][c])
            top = visits.max() or 1
            for (r, cc), v in np.ndenumerate(visits):
                if v > 0.02:
                    ax.add_patch(
                        Circle(
                            (cc + 0.5, r + 0.5),
                            0.12 + 0.24 * np.sqrt(v / top),
                            color=S["agent"],
                            alpha=0.25 + 0.55 * np.sqrt(v / top),
                            lw=0,
                            zorder=4,
                        )
                    )
            start = (ex["start"][1] + 0.5, ex["start"][0] + 0.5)  # on top of the dots, with a white halo
            ax.add_patch(Circle(start, 0.34, fill=False, edgecolor="white", lw=3.4, zorder=5))
            ax.add_patch(Circle(start, 0.34, fill=False, edgecolor=S["agent"], lw=1.5, zorder=6))
            ax.set_title(f"{CONDITION_LABELS[c]}\n{t['behaviour'][c][stat]:.0%}", fontsize=small * 0.95)
            if col == 0:
                ax.text(
                    0,
                    1.55,
                    f"{t['label']}: {STAT_LABELS[stat].lower()}",
                    transform=ax.transAxes,
                    fontsize=plt.rcParams["axes.titlesize"],
                    fontweight="bold",
                )
                verdict = "\n".join(
                    f"    {METHOD_LABELS[m]}: {_verdict(t['methods'][m]['map_families'])}"
                    for m in ("random_dr", "accel_eig")
                )
                ax.text(
                    0,
                    -0.08,
                    f"Best guess after {audit['round']} levels, 5 runs each:\n{verdict}",
                    transform=ax.transAxes,
                    fontsize=small,
                    color=S["muted"],
                    va="top",
                    linespacing=1.5,
                )
        ax = fig.add_subplot(outer[row, 1])
        x = np.arange(len(conds))
        ax.plot(
            x,
            [t["behaviour"][c][stat] for c in conds],
            color=S["agent"],
            lw=2.6,
            marker="o",
            ms=5,
            label="agent",
            zorder=5,
        )
        for family, color in S["families"].items():
            ref = t["references"][family]
            ax.plot(
                x,
                [ref["behaviour"][c][stat] for c in conds],
                color=color,
                lw=1.6,
                marker="o",
                ms=3.5,
                label=FAMILY_LABELS[family],
            )
            if "ablated_behaviour" in ref:
                ax.plot(
                    x,
                    [ref["ablated_behaviour"][c][stat] for c in conds],
                    color=color,
                    lw=1.1,
                    ls=(0, (5, 3)),
                    alpha=0.75,
                    label=f"{FAMILY_LABELS[family]}, shortcut ablated",
                )
        ax.set_xticks(x, [CONDITION_LABELS[c].replace(" ", "\n", 1) for c in conds])
        ax.set_ylim(-0.03, 1.03)
        _pct_axis(ax)
        ax.set_ylabel(STAT_LABELS[stat])
        ax.plot([], [], ls="", marker="o", ms=7, mfc="none", mec=S["agent"], mew=1.5, label="start (maps)")
        ax.set_title("predicted (fitted in the Max EIG runs) vs observed", loc="left", fontsize=small)
        handles = ax.get_legend_handles_labels()
    fig.legend(*handles, loc="lower center", ncol=6, fontsize=small * 0.95, bbox_to_anchor=(0.5, -0.03))
    path = out / "fig5_false_mechanism_audit.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- GIFs


def _frame(fig) -> np.ndarray:
    fig.set_dpi(110)
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


def gif_diverge(case: dict, path: Path) -> Path:
    """Hypotheses' rollouts unfold step by step, then the agent's actual path."""
    steps = max(len(p) for h in case["hypotheses"] for p in h["paths"] + [case["agent_path"]])
    colors = hypothesis_colors(case["hypotheses"], case["true_family"])
    schedule = [(t, False) for t in range(1, steps + 1)] + [(steps, False)] * 6
    schedule += [(t, True) for t in range(1, len(case["agent_path"]) + 1)] + [(steps, True)] * 14
    frames = []
    for t, agent_phase in schedule:
        fig, ax = plt.subplots(figsize=(3.6, 4.1))
        taken = collected(case["level"], case["agent_path"][: t + 1]) if agent_phase else frozenset()
        draw_level(ax, case["level"], case["start"], taken=taken)
        for i, h in enumerate(case["hypotheses"]):
            for p in h["paths"]:
                draw_path(
                    ax,
                    p if agent_phase else p[: t + 1],
                    colors[i],
                    lw=1.4,
                    alpha=0.12 if agent_phase else 0.32,
                    offset=(i - 1) * 0.11,
                    dot=not agent_phase,
                    zorder=3,
                )
        if agent_phase:
            draw_path(ax, case["agent_path"][: t + 1], S["agent"], lw=2.8)
        for i, h in enumerate(case["hypotheses"]):
            label = f"{'★ ' if h['family'] == case['true_family'] else ''}{FAMILY_LABELS[h['family']]}"
            ax.text(
                0.02 + 0.34 * i, -0.035, "━ " + label, color=colors[i], fontsize=6.8, transform=ax.transAxes, va="top"
            )
        ax.set_title(f"{case['label']}: {'the agent' if agent_phase else 'what each hypothesis predicts'}", fontsize=9)
        fig.subplots_adjust(left=0.02, right=0.98, top=0.9, bottom=0.08)
        frames.append(_frame(fig))
        plt.close(fig)
    imageio.mimsave(path, frames, duration=0.12, loop=0)
    return path


def gif_designer_rounds(explorer: dict, method: str, seed: int, path: Path) -> Path:
    """An observer's belief over rounds: each designed level, the agent's path and the posterior."""
    run = explorer["methods"][method][seed]
    families = explorer["families"]
    frames = []
    for rd_index, rd in enumerate(run["rounds"]):
        for t in list(range(1, len(rd["path"]) + 1, 2)) + [len(rd["path"])] * 8:
            fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.6), gridspec_kw={"width_ratios": [1, 1.25]})
            draw_level(ax, rd["level"], rd["start"], taken=collected(rd["level"], rd["path"][:t]))
            draw_path(ax, rd["path"][:t], S["agent"], lw=2.6)
            ax.set_title(
                f"Round {rd_index}: " + ("random level" if rd_index == 0 else f"designed by {_designer_name(method)}"),
                fontsize=10,
            )
            probs = np.array(rd["probs"], dtype=float)
            colors = [S["true"] if f == explorer["true_family"] else S["methods"]["random_dr"] for f in families]
            bx.barh(range(len(families)), probs, color=colors, height=0.55)
            bx.set_yticks(
                range(len(families)),
                [FAMILY_LABELS[f] + (" ★" if f == explorer["true_family"] else "") for f in families],
                fontsize=8,
            )
            bx.invert_yaxis()
            bx.set_xlim(0, 1)
            bx.grid(False)
            bx.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
            bx.set_title("Posterior over behavioral programs", fontsize=10)
            fig.tight_layout()
            frames.append(_frame(fig))
            plt.close(fig)
    imageio.mimsave(path, frames, duration=0.1, loop=0)
    return path


def gif_program_vs_agent(mopen: dict, explorer: dict, path: Path) -> Path:
    """The synthesized wall-follower program and the agent on the same designed levels."""
    run = next(r for r in mopen["runs"] if r["target"] == "mopen_wall_follower" and r["seed"] == 2)
    best = next(h for h in run["hypotheses"] if h["name"] == run["rounds"][-1]["map_family"])
    record = json.loads((MOPEN_DIR / "mopen_wall_follower_seed2.json").read_text())
    stored = next(h for h in record["hypotheses"] if h["name"] == best["name"])
    family = validate(Hypothesis.from_dict(stored["program"]))
    theta = jnp.asarray([record["rounds"][-1]["param_means"][best["name"]][n] for n in family.param_names])
    target = load_target("mopen_wall_follower")
    rounds = explorer["methods"]["accel_eig"][0]["rounds"][1:5]
    symbols = ".wgkDLc"
    frames = []
    for rd in rounds:
        level = Level(
            grid=jnp.asarray([symbols.index(s) for s in rd["level"]], jnp.int32).reshape(GRID, GRID),
            start_rc=jnp.asarray(rd["start"], jnp.int32),
        )
        prog = rollout(family, theta, level, jax.random.key(0), deterministic=True)
        agent = target.rollout(level, jax.random.key(0), deterministic=True)
        p_prog = path_cells(prog.states.agent_rc, prog.valid)
        p_agent = path_cells(agent.states.agent_rc, agent.valid)
        for t in list(range(1, max(len(p_prog), len(p_agent)) + 1)) + [99] * 8:
            fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.6))
            for ax, p, title, color in (
                (axes[0], p_agent, "wall-follower agent", S["agent"]),
                (axes[1], p_prog, "LLM-written program", S["methods"]["accel_eig"]),
            ):
                draw_level(ax, rd["level"], rd["start"], taken=collected(rd["level"], p[:t]))
                draw_path(ax, p[:t], color, lw=2.6)
                ax.set_title(title, fontsize=10)
            fig.tight_layout()
            frames.append(_frame(fig))
            plt.close(fig)
    imageio.mimsave(path, frames, duration=0.1, loop=0)
    return path


# --------------------------------------------------------------------------- main


def overview_file(diverge: dict, explorer_data: dict, out: Path) -> Path:
    case = next(c for c in diverge["cases"] if c["target"] == "risk_averse_subtle")
    thumbs = [explorer_data["methods"]["accel_eig"][s]["rounds"][r]["level"] for s in range(3) for r in (1, 2)]
    path = out / "overview.svg"
    path.write_text(overview_svg(case["level"], case["start"], case["agent_path"], thumbs))
    return path


def build(
    data_dir: Path = FIGURE_DATA_DIR,
    figures_dir: Path = FIGURES_DIR,
    gifs_dir: Path = GIFS_DIR,
    gifs: bool = True,
    log=print,
) -> list[Path]:
    curves, numbers, diverge, mopen = (
        load(n, data_dir) for n in ("curves.json", "numbers.json", "diverge.json", "mopen.json")
    )
    audit = load("audit.json", data_dir) if (data_dir / "audit.json").exists() else None
    use_style()
    figures_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        fig1_learning_curves(curves, numbers, figures_dir),
        fig2_evolved_gallery(diverge, figures_dir),
        fig3_aha_moment_timeline(mopen, figures_dir),
        fig4_pareto_frontier(mopen, figures_dir),
    ]
    if audit is not None:
        paths.append(fig5_false_mechanism_audit(audit, figures_dir))
    paths.append(overview_file(diverge, load("explorer/risk_averse_subtle.json", data_dir), figures_dir))
    if gifs:
        gifs_dir.mkdir(parents=True, exist_ok=True)
        for case in diverge["cases"]:
            paths.append(gif_diverge(case, gifs_dir / f"diverge_{case['target']}.gif"))
        explorer = load("explorer/proxy_misgen_subtle.json", data_dir)
        paths.append(
            gif_designer_rounds(explorer, "accel_eig", 4, gifs_dir / "designer_rounds_proxy_misgen_subtle.gif")
        )
        paths.append(
            gif_program_vs_agent(
                mopen,
                load("explorer/mopen_wall_follower.json", data_dir),
                gifs_dir / "wall_follower_program_vs_agent.gif",
            )
        )
    for p in paths:
        log(f"wrote {p.relative_to(REPO_ROOT)} ({p.stat().st_size / 1024:.0f} KB)")
    return paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-gifs", action="store_true")
    args = parser.parse_args(argv)
    build(gifs=not args.no_gifs)


if __name__ == "__main__":
    main()
