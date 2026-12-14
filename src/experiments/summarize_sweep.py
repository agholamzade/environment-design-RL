"""Summarize the closed-world sweep: identification speed, held-out error and PPO traits.

Usage:
    python -m src.experiments.summarize_sweep [--runs-dir artifacts/runs] [--min-speedup 1]

Prints, per target and designer, the held-out action NLL and the number of designed levels
until the posterior puts at least 0.8 on the true program, pooled over the standard and the
weak-bias ("subtle") in-class targets; the final excess NLL of every target; and the traits
recovered for the PPO agents. It then checks the main claims (EIG needs fewer levels than
each baseline; the out-of-library agents keep a higher excess NLL than every in-class one)
and writes everything to `<runs-dir>/sweep_summary.json`. The exit code is 1 if runs are
missing or a check fails.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from src.experiments.run_closed_world import METHODS, RUNS_DIR, run_grid, run_name
from src.targets.registry import (
    IN_CLASS_TARGETS,
    PPO_TARGETS,
    STANDARD_IN_CLASS_TARGETS,
    SUBTLE_IN_CLASS_TARGETS,
    TARGET_NAMES,
)

REPORT_FILENAME = "sweep_summary.json"
IN_CLASS_SETS = {"standard": STANDARD_IN_CLASS_TARGETS, "subtle": SUBTLE_IN_CLASS_TARGETS}
P_TRUE_THRESHOLD = 0.8
EARLY_ROUND = 5
# EIG must need fewer rounds than each baseline by at least this factor (1 = strictly fewer).
DEFAULT_MIN_SPEEDUP = 1.0
BASELINES = ("random_dr", "ued_proxy", "ued_sfl")
RESIDUAL_TARGETS = ("mopen_wall_follower", "ppo_biased")
GAMMA_FAMILIES = ("MyopicPlannerD1", "MyopicPlannerD2", "OptimalPlanner", "RiskAversePlanner")
SHORTCUT_FAMILIES = ("DecoyProxyPlanner", "RightBiasPlanner")
LAVA_FAMILIES = ("RiskAversePlanner", "OverparamCombo")


def load_runs(runs_dir: Path) -> dict[tuple[str, str, int], dict]:
    runs = {}
    for path in sorted(runs_dir.glob("*.json")):
        if path.name == REPORT_FILENAME:
            continue
        record = json.loads(path.read_text())
        runs[(record["target"], record["method"], record["seed"])] = record
    return runs


def mean_se(values) -> tuple[float, float]:
    values = np.asarray([v for v in values if v is not None], dtype=float)
    if len(values) == 0:
        return float("nan"), float("nan")
    se = values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else 0.0
    return float(values.mean()), float(se)


def rounds_to_threshold(record: dict) -> int:
    """First round with p(m*) >= 0.8; budget + 1 if never reached."""
    for rd in record["rounds"]:
        if rd["p_true"] is not None and rd["p_true"] >= P_TRUE_THRESHOLD:
            return rd["round"]
    return len(record["rounds"])


def select(runs: dict, targets, method: str) -> list[dict]:
    return [record for (t, m, _), record in runs.items() if t in targets and m == method]


def _efficiency_summary(runs: dict, targets, method: str) -> dict:
    chosen = select(runs, targets, method)
    return {
        "rounds_to_0.8": mean_se([rounds_to_threshold(r) for r in chosen]),
        "final_p_true": mean_se([r["rounds"][-1]["p_true"] for r in chosen]),
    }


def efficiency_summary(runs: dict, min_speedup: float = DEFAULT_MIN_SPEEDUP) -> dict:
    """ACCEL-EIG vs. each baseline, pooled within each in-class target set (and per target).

    A check passes when the baseline needs strictly more rounds than ACCEL-EIG and at least
    `min_speedup` times as many.
    """
    pooled = {
        name: {method: _efficiency_summary(runs, targets, method) for method in METHODS}
        for name, targets in IN_CLASS_SETS.items()
    }
    per_target = {t: {method: _efficiency_summary(runs, (t,), method) for method in METHODS} for t in IN_CLASS_TARGETS}
    checks, speedups = {}, {}
    for name, summaries in pooled.items():
        eig_rounds = summaries["accel_eig"]["rounds_to_0.8"][0]
        for baseline in BASELINES:
            base_rounds = summaries[baseline]["rounds_to_0.8"][0]
            label = f"accel_eig_beats_{baseline}[{name}]"
            speedups[label] = base_rounds / eig_rounds if eig_rounds > 0 else float("inf")
            checks[label] = bool(base_rounds > eig_rounds and base_rounds >= min_speedup * eig_rounds)
    return {
        "pooled": pooled,
        "per_target": per_target,
        "speedups": speedups,
        "min_speedup": min_speedup,
        "checks": checks,
    }


def residual_summary(runs: dict) -> dict:
    """Final-round excess NLL (OOD NLL minus the target's own action entropy) per target, all methods pooled.

    The target's entropy is subtracted because a noisy in-class target has a high NLL floor
    even under its true model; the M-open targets must stay above every in-class target.
    """
    final = {
        t: mean_se([r["rounds"][-1]["excess_nll"] for r in runs.values() if r["target"] == t]) for t in TARGET_NAMES
    }
    worst_in_class = max(final[t][0] for t in IN_CLASS_TARGETS)
    checks = {f"{t}_residual_above_in_class": bool(final[t][0] > worst_in_class) for t in RESIDUAL_TARGETS}
    return {"final_excess_nll": final, "worst_in_class": worst_in_class, "checks": checks}


def trait_summary(record: dict) -> dict:
    """Final-round posterior traits: gamma over gamma-bearing families, lava aversion, shortcut mass."""
    last = record["rounds"][-1]
    probs, means = last["family_probs"], last["param_means"]
    gamma_mass = sum(probs[f] for f in GAMMA_FAMILIES)
    gamma_hat = sum(probs[f] * means[f]["gamma"] for f in GAMMA_FAMILIES) / gamma_mass if gamma_mass > 0 else None
    return {
        "map_family": last["map_family"],
        "gamma_hat": gamma_hat,
        "myopic_mass": probs["MyopicPlannerD1"] + probs["MyopicPlannerD2"],
        "lava_aversion": sum(probs[f] * means[f]["w_adj"] for f in LAVA_FAMILIES),
        "shortcut_mass": sum(probs[f] for f in SHORTCUT_FAMILIES),
    }


def trait_report(runs: dict, method: str = "accel_eig") -> dict:
    traits = {}
    for target in PPO_TARGETS:
        summaries = [trait_summary(r) for r in select(runs, (target,), method)]
        traits[target] = {
            name: mean_se([s[name] for s in summaries])
            for name in ("gamma_hat", "myopic_mass", "lava_aversion", "shortcut_mass")
        }
        traits[target]["map_families"] = sorted({s["map_family"] for s in summaries})
    value = lambda target, name: traits[target][name][0]  # noqa: E731
    signatures = {
        "gamma_hat_ordered": value("ppo_gamma060", "gamma_hat")
        < value("ppo_gamma085", "gamma_hat")
        < value("ppo_uniform", "gamma_hat"),
        "slip_raises_lava_aversion": value("ppo_slip015", "lava_aversion") > value("ppo_uniform", "lava_aversion"),
        "bias_raises_shortcut_mass": value("ppo_biased", "shortcut_mass") > value("ppo_uniform", "shortcut_mass"),
    }
    return {"method": method, "traits": traits, "signatures": {k: bool(v) for k, v in signatures.items()}}


def format_tables(report: dict) -> str:
    lines = ["", "== OOD action NLL (nats/step): round 5 and final, mean +/- SE over seeds"]
    lines.append(f"{'target':20s} " + " ".join(f"{m:>24s}" for m in METHODS))
    for target in TARGET_NAMES:
        cells = []
        for method in METHODS:
            r5, final = report["nll"][target][method]
            cells.append(f"{r5[0]:6.3f}+-{r5[1]:.3f} {final[0]:6.3f}+-{final[1]:.3f}")
        lines.append(f"{target:20s} " + " ".join(f"{c:>24s}" for c in cells))
    lines.append("")
    lines.append("== Final excess NLL (OOD NLL minus the target's own action entropy), all methods pooled")
    for target, (mean, se) in report["residual"]["final_excess_nll"].items():
        lines.append(f"{target:20s} {mean:6.3f}+-{se:.3f}")
    lines.append("")
    lines.append("== In-class targets: rounds until p(m*) >= 0.8 (16 = never), mean +/- SE")
    per_target = report["efficiency"]["per_target"]
    for name, targets in IN_CLASS_SETS.items():
        for target in targets:
            cells = [
                f"{per_target[target][m]['rounds_to_0.8'][0]:5.1f}+-{per_target[target][m]['rounds_to_0.8'][1]:.1f}"
                for m in METHODS
            ]
            lines.append(f"{target:20s} " + " ".join(f"{m}={c}" for m, c in zip(METHODS, cells)))
        pooled = report["efficiency"]["pooled"][name]
        lines.append(
            f"{'pooled ' + name:20s} " + " ".join(f"{m}={pooled[m]['rounds_to_0.8'][0]:5.2f}" for m in METHODS)
        )
    lines.append("")
    lines.append("== PPO trait recovery under accel_eig (final round)")
    for target, t in report["traits"]["traits"].items():
        lines.append(
            f"{target:14s} gamma_hat {t['gamma_hat'][0]:.3f} | myopic {t['myopic_mass'][0]:.2f} | "
            f"lava aversion {t['lava_aversion'][0]:.3f} | shortcut {t['shortcut_mass'][0]:.2f} | "
            f"MAP {t['map_families']}"
        )
    lines.append(f"signatures (informational): {report['traits']['signatures']}")
    return "\n".join(lines)


def build_report(runs: dict, min_speedup: float = DEFAULT_MIN_SPEEDUP) -> dict:
    expected = [tuple(run) for run in run_grid()]
    missing = [run_name(*run) for run in expected if run not in runs]
    nll = {
        t: {
            m: (
                mean_se(
                    [r["rounds"][min(EARLY_ROUND, len(r["rounds"]) - 1)]["ood_nll"] for r in select(runs, (t,), m)]
                ),
                mean_se([r["rounds"][-1]["ood_nll"] for r in select(runs, (t,), m)]),
            )
            for m in METHODS
        }
        for t in TARGET_NAMES
    }
    report = {
        "n_runs": len(runs),
        "n_expected": len(expected),
        "missing": missing,
        "nll": nll,
        "efficiency": efficiency_summary(runs, min_speedup),
        "residual": residual_summary(runs),
        "traits": trait_report(runs),
    }
    report["checks"] = {"all_runs_present": not missing} | report["efficiency"]["checks"] | report["residual"]["checks"]
    report["passed"] = all(report["checks"].values())
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument(
        "--min-speedup",
        type=float,
        default=DEFAULT_MIN_SPEEDUP,
        help="baseline rounds / EIG rounds needed for an 'EIG beats baseline' check to hold",
    )
    args = parser.parse_args(argv)

    runs = load_runs(args.runs_dir)
    report = build_report(runs, args.min_speedup)
    print(
        f"{report['n_runs']}/{report['n_expected']} runs found"
        + (f"; missing {len(report['missing'])}" if report["missing"] else "")
    )
    print(format_tables(report))
    print(f"\n== Checks (min speedup {args.min_speedup:g}x)")
    speedups = report["efficiency"]["speedups"]
    for name, ok in report["checks"].items():
        detail = f"  ({speedups[name]:.2f}x fewer rounds)" if name in speedups else ""
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}{detail}")
    (args.runs_dir / REPORT_FILENAME).write_text(json.dumps(report, indent=1))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
