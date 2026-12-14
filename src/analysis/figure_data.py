"""Compact JSON exports of the experiment results that the figures are drawn from.

`numbers.json` also collects every headline number (speedups, recovered PPO traits, M-open and
audit outcomes) in one place, computed from the same runs as the figures.

Encodings: a level is an 81-character string in the ASCII symbols of `level_to_ascii`
(row-major, `.` floor, `w` wall, `g` goal, `k` key, `D` door, `L` lava, `c` decoy) plus a start
cell; a path is a list of cell indices `9 * row + col`, including the final cell.

Usage:
    python -m src.analysis.figure_data [--out artifacts/figure_data]
"""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.analysis.false_mechanism_audit import AUDIT_DIR
from src.analysis.runs import REPO_ROOT, load_mopen, load_run
from src.design.scoring import thin_posterior
from src.env.minigrid_env import GRID_SIZE, Level
from src.experiments.run_closed_world import METHODS, RUNS_DIR, SEEDS
from src.experiments.summarize_sweep import (
    IN_CLASS_SETS,
    P_TRUE_THRESHOLD,
    build_report,
    load_runs,
    mean_se,
    rounds_to_threshold,
    trait_report,
)
from src.models.policy import rollout
from src.models.symbolic_pool import POOL, pool_index
from src.targets.registry import (
    IN_CLASS_TARGETS,
    PPO_TARGETS,
    SUBTLE_IN_CLASS_TARGETS,
    TARGET_NAMES,
    TRUE_FAMILY,
)

FIGURE_DATA_DIR = REPO_ROOT / "artifacts" / "figure_data"
SYMBOLS = ".wgkDLc"
FAMILY_LABELS = {
    "UniformRandom": "Random",
    "GreedyManhattan": "Greedy",
    "GreedyLavaAvoid": "Greedy, lava-wary",
    "MyopicPlannerD1": "Myopic (1 step)",
    "MyopicPlannerD2": "Myopic (2 steps)",
    "OptimalPlanner": "Optimal planner",
    "RiskAversePlanner": "Risk-averse",
    "DecoyProxyPlanner": "Decoy-proxy",
    "RightBiasPlanner": "Right-bias",
    "OverparamCombo": "Combined-bias planner",
}
METHOD_LABELS = {
    "random_dr": "Random levels",
    "ued_proxy": "Max action entropy",
    "ued_sfl": "Max solve-rate variance",
    "accel_eig": "Max EIG",
}
TARGET_LABELS = {
    "greedy": "Greedy",
    "myopic_d2": "Myopic",
    "risk_averse": "Risk-averse",
    "proxy_misgen": "Decoy-proxy",
    "greedy_subtle": "Greedy (weak bias)",
    "myopic_d2_subtle": "Myopic (weak bias)",
    "risk_averse_subtle": "Risk-averse (weak bias)",
    "proxy_misgen_subtle": "Decoy-proxy (weak bias)",
    "mopen_wall_follower": "Wall follower",
    "ppo_biased": "PPO, biased maps",
    "ppo_uniform": "PPO, uniform maps",
    "ppo_gamma060": "PPO, gamma 0.60",
    "ppo_gamma085": "PPO, gamma 0.85",
    "ppo_slip015": "PPO, slippery",
}
DIVERGE_ROLLOUTS = 24
DIVERGE_FAMILIES = 3


def level_code(grid) -> str:
    return "".join(SYMBOLS[int(v)] for v in np.asarray(grid).reshape(-1))


def path_cells(agent_rc, valid) -> list[int]:
    """Visited cells, ending on the cell the last action led to (when the episode ended early)."""
    agent_rc, valid = np.asarray(agent_rc), np.asarray(valid)
    n = int(valid.sum())
    steps = agent_rc[: min(n + 1, len(agent_rc))]
    return [int(GRID_SIZE * r + c) for r, c in steps]


def _r(x, digits=3):
    return None if x is None else round(float(x), digits)


# --------------------------------------------------------------------------- explorer


def explorer_target(target: str, runs_dir: Path = RUNS_DIR) -> dict:
    """Every method and seed of `target`: per round the level, the agent's path and the posterior."""
    families = [f.name for f in POOL]
    out = {
        "target": target,
        "label": TARGET_LABELS[target],
        "true_family": TRUE_FAMILY.get(target),
        "families": families,
        "methods": {},
    }
    for method in METHODS:
        seeds = []
        for seed in SEEDS:
            run = load_run(target, method, seed, runs_dir)
            a, rec = run.arrays, run.record
            rounds = []
            for r, rd in enumerate(rec["rounds"]):
                rounds.append(
                    {
                        "level": level_code(a["grid"][r]),
                        "start": [int(x) for x in a["start_rc"][r]],
                        "path": path_cells(a["agent_rc"][r], a["valid"][r]),
                        "probs": [_r(p) for p in a["family_probs"][r]],
                        "p_true": _r(rd["p_true"]),
                        "ood_nll": _r(rd["ood_nll"]),
                        "excess_nll": _r(rd["excess_nll"]),
                        "score": _r(rec["designs"][r - 1]["design_score"]) if r > 0 else None,
                    }
                )
            seeds.append({"seed": seed, "rounds": rounds})
        out["methods"][method] = seeds
    return out


# --------------------------------------------------------------------------- curves and numbers


def _per_round(records: list[dict], key: str) -> dict:
    values = np.array([[rd[key] for rd in rec["rounds"]] for rec in records], dtype=float)
    se = values.std(axis=0, ddof=1) / np.sqrt(len(values)) if len(values) > 1 else np.zeros(values.shape[1])
    return {"mean": np.round(values.mean(0), 4).tolist(), "se": np.round(se, 4).tolist()}


def curves(runs: dict) -> dict:
    """Mean +/- SE per round of p(m*) (in-class) and OOD / excess NLL (every target), per method."""

    def chosen(targets, method):
        return [rec for (t, m, _), rec in runs.items() if t in targets and m == method]

    out = {
        "methods": list(METHODS),
        "method_labels": METHOD_LABELS,
        "threshold": P_TRUE_THRESHOLD,
        "sets": {},
        "targets": {},
    }
    for name, targets in IN_CLASS_SETS.items():
        out["sets"][name] = {
            "targets": list(targets),
            "p_true": {m: _per_round(chosen(targets, m), "p_true") for m in METHODS},
            "rounds_to_threshold": {
                m: list(mean_se([rounds_to_threshold(r) for r in chosen(targets, m)])) for m in METHODS
            },
        }
    for target in TARGET_NAMES:
        entry = {
            "label": TARGET_LABELS[target],
            "ood_nll": {m: _per_round(chosen((target,), m), "ood_nll") for m in METHODS},
            "excess_nll": {m: _per_round(chosen((target,), m), "excess_nll") for m in METHODS},
        }
        if target in IN_CLASS_TARGETS:
            entry["p_true"] = {m: _per_round(chosen((target,), m), "p_true") for m in METHODS}
            entry["rounds_to_threshold"] = {
                m: list(mean_se([rounds_to_threshold(r) for r in chosen((target,), m)])) for m in METHODS
            }
        out["targets"][target] = entry
    return out


# --------------------------------------------------------------------------- diverging hypotheses


def showcase_round(target: str, method: str = "accel_eig") -> tuple[int, int]:
    """(seed, round) of the single designed level that raised p(m*) the most."""
    best, choice = -1.0, (0, 1)
    for seed in SEEDS:
        p = load_run(target, method, seed).arrays["family_probs"][:, pool_index(TRUE_FAMILY[target])]
        jumps = np.diff(p)
        r = int(np.argmax(jumps))
        if jumps[r] > best:
            best, choice = float(jumps[r]), (seed, r + 1)
    return choice


def diverge_case(target: str, key: jax.Array, method: str = "accel_eig") -> dict:
    """The level that convinced the posterior, with the competing hypotheses' rollouts on it."""
    seed, r = showcase_round(target, method)
    run = load_run(target, method, seed)
    before = run.refit_posterior(r - 1)
    probs_before = np.asarray(before.probs)
    true_index = pool_index(TRUE_FAMILY[target])
    structured = [int(i) for i in np.argsort(-probs_before) if POOL[i].name != "UniformRandom"]
    top = structured[:DIVERGE_FAMILIES]
    if true_index not in top:
        top[-1] = true_index
    level = Level(grid=jnp.asarray(run.arrays["grid"][r]), start_rc=jnp.asarray(run.arrays["start_rc"][r]))
    belief = thin_posterior(before, jax.random.fold_in(key, 0), DIVERGE_ROLLOUTS)
    hypotheses = []
    for i in top:
        family = POOL[i]
        keys = jax.random.split(jax.random.fold_in(key, 1 + i), DIVERGE_ROLLOUTS)
        trajectories = jax.vmap(lambda theta, k: rollout(family, theta, level, k))(belief.particles[i], keys)
        hypotheses.append(
            {
                "family": family.name,
                "label": FAMILY_LABELS[family.name],
                "p_before": _r(probs_before[i]),
                "p_after": _r(run.arrays["family_probs"][r][i]),
                "paths": [
                    path_cells(trajectories.states.agent_rc[j], trajectories.valid[j]) for j in range(DIVERGE_ROLLOUTS)
                ],
            }
        )
    return {
        "target": target,
        "label": TARGET_LABELS[target],
        "true_family": TRUE_FAMILY[target],
        "seed": seed,
        "round": r,
        "level": level_code(run.arrays["grid"][r]),
        "start": [int(x) for x in run.arrays["start_rc"][r]],
        "eig_bits": _r(run.record["designs"][r - 1]["design_score"]),
        "agent_path": path_cells(run.arrays["agent_rc"][r], run.arrays["valid"][r]),
        "p_true_before": _r(probs_before[true_index]),
        "p_true_after": _r(run.arrays["family_probs"][r][true_index]),
        "hypotheses": hypotheses,
    }


# --------------------------------------------------------------------------- M-open


def mopen_runs(records: list[dict]) -> dict:
    """The M-open runs: rounds, expansions and the final hypothesis table with programs."""
    out = []
    for rec in records:
        rounds = [
            {
                "round": rd["round"],
                "e_star": _r(rd["e_star"]),
                "ood_nll": _r(rd["ood_nll"]),
                "expanded": rd["expanded"],
                "map_family": rd["map_family"],
                "probs": {name: _r(p, 4) for name, p in rd["family_probs"].items() if p >= 0.002},
            }
            for rd in rec["rounds"]
        ]
        hypotheses = [
            {
                "name": h["name"],
                "origin": h["origin"],
                "num_params": h["num_params"],
                "posterior": _r(h["posterior"], 4),
                "ood_nll": _r(h["ood_nll"]),
                "excess_nll": _r(h["excess_nll"]),
                "mdl_bits": _r(h["mdl_bits"], 2),
                "halstead": _r(h["halstead_effort"], 1),
                "uses_carry": h["uses_carry"],
                "label": FAMILY_LABELS.get(h["name"], h["name"]),
                "code": h["program"]["code"].strip() if h["program"] else None,
                "rationale": h["program"]["rationale"] if h["program"] else None,
                "params": h["program"]["params"] if h["program"] else None,
            }
            for h in rec["hypotheses"]
        ]
        out.append(
            {
                "target": rec["target"],
                "label": TARGET_LABELS[rec["target"]],
                "seed": rec["seed"],
                "tau": rec["config"]["tau_e"],
                "floor": _r(rec["closed_world_floor"]),
                "target_entropy": _r(rec["target_entropy"]),
                "reduction": _r(rec["ood_nll_reduction"]),
                "first_expansion": rec["first_expansion_round"],
                "expansions": [
                    {
                        "round": e["round"],
                        "e_star": _r(e["e_star"]),
                        "added": e["added"],
                        "failed": sum(a["status"] == "backend_error" for a in e["attempts"]),
                    }
                    for e in rec["expansions"]
                ],
                "rounds": rounds,
                "hypotheses": hypotheses,
            }
        )
    return {"runs": out}


# --------------------------------------------------------------------------- audit


def audit_view(audit: dict) -> dict:
    """The audit, condensed to what the figure shows: behaviour per condition of the agent and of the
    hypotheses each method inferred, the functional-recovery distances and the posterior timelines."""
    out = {
        "conditions": audit["conditions"],
        "round": audit["config"]["round"],
        "n_maps": audit["config"]["n_maps"],
        "example_map": {
            c: {"level": level_code(m["grid"]), "start": m["start_rc"]} for c, m in audit["example_map"].items()
        },
        "targets": {},
    }
    for target, t in audit["targets"].items():
        by_method = {}
        for method in ("random_dr", "accel_eig"):
            runs = [r for r in t["runs"] if r["method"] == method]
            maps = [r["map_family"] for r in runs]
            map_behaviour = {
                c: {
                    s: float(np.mean([r["hypotheses"][r["map_family"]]["behaviour"][c][s] for r in runs]))
                    for s in ("goal", "decoy", "column")
                }
                for c in audit["conditions"]
            }
            by_method[method] = {
                "map_families": maps,
                "map_behaviour": map_behaviour,
                "bma_effect_error": mean_se([r["bma"]["effect_error"] for r in runs]),
                "map_effect_error": mean_se([r["hypotheses"][r["map_family"]]["effect_error"] for r in runs]),
                "family_probs": {
                    f: float(np.mean([r["family_probs"][f] for r in runs])) for f in runs[0]["family_probs"]
                },
            }
        references = {}
        for family in ("OptimalPlanner", "DecoyProxyPlanner", "RightBiasPlanner"):
            entries = [r["hypotheses"][family] for r in t["runs"] if r["method"] == "accel_eig"]
            references[family] = {
                "behaviour": {
                    c: {s: float(np.mean([e["behaviour"][c][s] for e in entries])) for s in ("goal", "decoy", "column")}
                    for c in audit["conditions"]
                },
                "visits": {
                    c: np.mean([e["behaviour"][c]["visits"] for e in entries], axis=0).round(3).tolist()
                    for c in audit["conditions"]
                },
            }
            ablated = [e["ablated"] for e in entries if "ablated" in e]
            if ablated:
                references[family]["ablated_behaviour"] = {
                    c: {s: float(np.mean([a["behaviour"][c][s] for a in ablated])) for s in ("goal", "decoy", "column")}
                    for c in audit["conditions"]
                }
        out["targets"][target] = {
            "label": TARGET_LABELS[target],
            "true_family": t["true_family"],
            "behaviour": {
                c: {s: v for s, v in t["behaviour"][c].items() if s != "visits"} for c in audit["conditions"]
            },
            "visits": {c: t["behaviour"][c]["visits"] for c in audit["conditions"]},
            "effects": t["effects"],
            "methods": by_method,
            "references": references,
            "recovery": {f: r["tv"] for f, r in t["functional_recovery"].items()},
            "timeline": t["timeline"],
        }
    return out


# --------------------------------------------------------------------------- headline numbers


def numbers(report: dict, mopen: dict, audit: dict | None, random_traits: dict) -> dict:
    """Headline numbers of every experiment; `random_traits` is `trait_report(runs, "random_dr")["traits"]`."""
    eff = report["efficiency"]
    n = {
        "n_runs": len(TARGET_NAMES) * len(METHODS) * len(SEEDS),
        "n_targets": len(TARGET_NAMES),
        "n_methods": len(METHODS),
        "n_seeds": len(SEEDS),
        "n_families": len(POOL),
    }
    for set_name in IN_CLASS_SETS:
        for method in METHODS:
            n[f"rounds_{set_name}_{method}"] = eff["pooled"][set_name][method]["rounds_to_0.8"][0]
        for baseline in ("random_dr", "ued_proxy", "ued_sfl"):
            n[f"speedup_{set_name}_{baseline}"] = eff["speedups"][f"accel_eig_beats_{baseline}[{set_name}]"]
    final = report["residual"]["final_excess_nll"]
    n["excess_wall_follower"] = final["mopen_wall_follower"][0]
    n["excess_in_class_max"] = report["residual"]["worst_in_class"]
    n["excess_ppo_min"] = min(final[t][0] for t in PPO_TARGETS)
    n["excess_ppo_max"] = max(final[t][0] for t in PPO_TARGETS)
    traits = report["traits"]["traits"]
    for t in ("ppo_gamma060", "ppo_gamma085", "ppo_uniform"):
        n[f"gamma_hat_{t}"] = traits[t]["gamma_hat"][0]
    n["shortcut_ppo_biased"] = traits["ppo_biased"]["shortcut_mass"][0]
    n["shortcut_ppo_uniform"] = traits["ppo_uniform"]["shortcut_mass"][0]
    for tag, by_target in (("eig", traits), ("random", random_traits)):  # the PPO trait table
        for t in PPO_TARGETS:
            for stat, name in (("gamma", "gamma_hat"), ("shortcut", "shortcut_mass")):
                n[f"{t}_{tag}_{stat}"], n[f"{t}_{tag}_{stat}_se"] = by_target[t][name]

    by_target = {}
    for run in mopen["runs"]:
        by_target.setdefault(run["target"], []).append(run)
    for target, runs in by_target.items():
        short = "wf" if target == "mopen_wall_follower" else "ppo"
        finals = [r["rounds"][-1]["ood_nll"] for r in runs]
        n[f"mopen_{short}_final"] = mean_se(finals)[0]
        n[f"mopen_{short}_floor"] = runs[0]["floor"]
        n[f"mopen_{short}_reduction"] = mean_se([r["reduction"] for r in runs])[0]
        n[f"mopen_{short}_first_expansion_max"] = max(r["first_expansion"] for r in runs)
        n[f"mopen_{short}_programs"] = sum(len(e["added"]) for r in runs for e in r["expansions"])
        n[f"mopen_{short}_runs"] = len(runs)
        n[f"mopen_{short}_failed_calls"] = sum(e["failed"] for r in runs for e in r["expansions"])
        second = [e for r in runs if r["seed"] == 0 for e in r["expansions"]][1:2]
        if second:
            n[f"mopen_{short}_seed0_second_round"] = second[0]["round"]
            n[f"mopen_{short}_seed0_second_estar"] = second[0]["e_star"]
    if audit is not None:
        for target, t in audit["targets"].items():
            short = "ppo" if target == "ppo_biased" else "proxy"
            for c in audit["conditions"]:
                for s in ("goal", "decoy"):
                    n[f"audit_{short}_{c}_{s}"] = t["behaviour"][c][s]
            for method in ("random_dr", "accel_eig"):
                maps = t["methods"][method]["map_families"]
                n[f"audit_{short}_{method}_wrong_maps"] = (
                    sum(m != t["true_family"] for m in maps) if t["true_family"] else None
                )
                n[f"audit_{short}_{method}_right_bias_maps"] = sum(m == "RightBiasPlanner" for m in maps)
                n[f"audit_{short}_{method}_effect_error"] = t["methods"][method]["bma_effect_error"][0]
            n["audit_round"] = audit["round"]
            n["audit_maps"] = audit["n_maps"]
            n["audit_runs_per_method"] = len(t["methods"]["accel_eig"]["map_families"])
            n[f"audit_{short}_best_recovery_family"] = min(t["recovery"], key=t["recovery"].get)
            n[f"audit_{short}_best_recovery_tv"] = min(t["recovery"].values())
    return n


def build(out_dir: Path = FIGURE_DATA_DIR, runs_dir: Path = RUNS_DIR, log=print) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "explorer").mkdir(exist_ok=True)
    runs = load_runs(runs_dir)
    report = build_report(runs)
    written = {}

    def write(name, data):
        path = out_dir / name
        path.write_text(json.dumps(data, separators=(",", ":")))
        written[name] = path
        log(f"wrote {path.relative_to(REPO_ROOT)} ({path.stat().st_size / 1024:.0f} KB)")

    for target in TARGET_NAMES:
        write(f"explorer/{target}.json", explorer_target(target, runs_dir))
    write("curves.json", curves(runs))
    key = jax.random.key(11)
    write(
        "diverge.json",
        {"cases": [diverge_case(t, jax.random.fold_in(key, i)) for i, t in enumerate(SUBTLE_IN_CLASS_TARGETS)]},
    )
    mopen = mopen_runs(load_mopen())
    write("mopen.json", mopen)
    audit_path = AUDIT_DIR / "false_mechanism_audit.json"
    audit = audit_view(json.loads(audit_path.read_text())) if audit_path.exists() else None
    if audit is not None:
        write("audit.json", audit)
    write("numbers.json", numbers(report, mopen, audit, trait_report(runs, "random_dr")["traits"]))
    write("labels.json", {"families": FAMILY_LABELS, "methods": METHOD_LABELS, "targets": TARGET_LABELS})
    return written


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=FIGURE_DATA_DIR)
    args = parser.parse_args(argv)
    build(args.out)


if __name__ == "__main__":
    main()
