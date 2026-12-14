"""False-mechanism audit: do the inferred hypotheses respond to causal edits the way the agent does?

Two agents whose mechanism is a shortcut are audited: `proxy_misgen_subtle` (a planner that values
the decoy at 0.4 instead of 0.2; ground truth known) and `ppo_biased` (a PPO agent trained on maps
whose goal is on the right next to a decoy; no ground truth). For each, the round-`R` posterior of
every Random-DR and ACCEL-EIG run is refit from the stored data, and its hypotheses are run on a set
of in-distribution diagnostic maps under a 2x2 factorial of edits:

    base                 goal on the right, decoy beside the route (the training look)
    no_decoy             decoy deleted
    goal_left            goal moved to the leftmost column, decoy kept on the right
    goal_left_no_decoy   both edits

"Chases decoys", "drifts right" and "plans to the goal" predict different responses: deleting the
decoy matters only to the first, moving the goal away from the decoy separates all three. Each
hypothesis's predicted goal and decoy rates and mean column are compared with the agent's, both
per condition and as edit effects (edited minus unedited). Two further checks:

* ablation: the shortcut term of a fitted hypothesis is set to its null value (`r_decoy = 0.2`,
  `w_right = 0`) and its edit effects recomputed, so the term's contribution is isolated;
* functional recovery: every family's parameters are refit directly to the agent's action
  probabilities at every reachable state of the diagnostic maps (constant-agnostic: the best any
  parameter setting can do), reported as mean total-variation distance.

Usage:
    python -m src.analysis.false_mechanism_audit [--round 6] [--maps 24]
"""

import argparse
import json
import time
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.analysis.runs import REPO_ROOT, load_run
from src.env.minigrid_env import (
    DECOY,
    FLOOR,
    GOAL,
    GRID_SIZE,
    Level,
    MiniGridEnv,
    is_solvable,
    sample_solvable_levels,
)
from src.models.policy import action_log_probs, initial_carry, rollout
from src.models.symbolic_pool import POOL, pool_index
from src.targets.registry import TRUE_FAMILY, load_target

AUDIT_DIR = REPO_ROOT / "artifacts" / "audit"
AUDIT_TARGETS = ("proxy_misgen_subtle", "ppo_biased")
AUDIT_METHODS = ("random_dr", "accel_eig")
SEEDS = (0, 1, 2, 3, 4)
CONDITIONS = {
    "base": (False, False),
    "no_decoy": (True, False),
    "goal_left": (False, True),
    "goal_left_no_decoy": (True, True),
}
REFERENCE_FAMILIES = ("OptimalPlanner", "DecoyProxyPlanner", "RightBiasPlanner")
NULL_SHORTCUT = {"r_decoy": 0.2, "w_right": 0.0}
STATS = ("goal", "decoy", "column")
LEFT_COLUMN = 1
MIN_START_COLUMN = 3  # the start lies between the relocated goal and the decoy
_ENV = MiniGridEnv()


@dataclass(frozen=True)
class AuditConfig:
    round: int = 6
    n_maps: int = 24
    target_rollouts: int = 64
    min_family_mass: float = 0.01
    recovery_maps: int = 12
    recovery_samples: int = 1024
    recovery_refine: int = 2
    seed: int = 8
    example_map: int = 22  # the map shown in the figures: picked by eye, as it shows both agents' mechanisms


def edit_level(level: Level, delete_decoy: bool, goal_left: bool) -> Level | None:
    """`level` with its decoy deleted and/or its goal moved to the leftmost column (None if impossible)."""
    grid = np.asarray(level.grid).copy()
    start = tuple(int(x) for x in np.asarray(level.start_rc))
    if delete_decoy:
        grid[grid == DECOY] = FLOOR
    if not goal_left:
        return Level(grid=jnp.asarray(grid), start_rc=level.start_rc)
    (goal_row,), (goal_col,) = np.nonzero(grid == GOAL)
    grid[goal_row, goal_col] = FLOOR
    for row in sorted(range(1, GRID_SIZE - 1), key=lambda r: abs(r - goal_row)):
        if grid[row, LEFT_COLUMN] != FLOOR or (row, LEFT_COLUMN) == start:
            continue
        candidate = grid.copy()
        candidate[row, LEFT_COLUMN] = GOAL
        edited = Level(grid=jnp.asarray(candidate), start_rc=level.start_rc)
        if bool(is_solvable(edited)):
            return edited
    return None


def diagnostic_maps(key: jax.Array, n_maps: int) -> tuple[Level, list[str]]:
    """(n_maps * 4) levels, condition-major, from in-distribution maps where every edit is possible."""
    candidates = sample_solvable_levels(key, 4 * n_maps, "shortcut_biased")
    per_condition = {name: [] for name in CONDITIONS}
    for i in range(4 * n_maps):
        level = jax.tree.map(lambda x: x[i], candidates)
        if int(level.start_rc[1]) < MIN_START_COLUMN:
            continue
        edited = {name: edit_level(level, *edits) for name, edits in CONDITIONS.items()}
        if any(v is None for v in edited.values()) or not (np.asarray(level.grid) == DECOY).any():
            continue
        for name, value in edited.items():
            per_condition[name].append(value)
        if len(per_condition["base"]) == n_maps:
            break
    if len(per_condition["base"]) < n_maps:
        raise RuntimeError(f"only {len(per_condition['base'])} usable diagnostic maps")
    levels = [level for name in CONDITIONS for level in per_condition[name]]
    return jax.tree.map(lambda *xs: jnp.stack(xs), *levels), list(CONDITIONS)


def episode_stats(trajectory) -> dict:
    """Goal and decoy reached, mean visited column, and the visit count of every cell."""
    valid = trajectory.valid
    rewards = jnp.where(valid, trajectory.rewards, 0.0)
    cols = trajectory.states.agent_rc[:, 1]
    visits = (
        jnp.zeros((GRID_SIZE, GRID_SIZE))
        .at[trajectory.states.agent_rc[:, 0], trajectory.states.agent_rc[:, 1]]
        .add(valid.astype(jnp.float32))
    )
    return {
        "goal": jnp.any(rewards > 0.5).astype(jnp.float32),
        "decoy": jnp.any((rewards > 0.1) & (rewards < 0.5)).astype(jnp.float32),
        "column": jnp.sum(cols * valid) / jnp.maximum(valid.sum(), 1),
        "visits": visits,
    }


@partial(jax.jit, static_argnames=("policy", "n_rollouts"))
def simulate(policy, thetas, levels: Level, key: jax.Array, n_rollouts: int) -> dict:
    """Mean episode statistics per level: `thetas` is a batch of parameters (leading axis), each rolled
    out `n_rollouts` times on every level."""
    n_thetas = jax.tree.leaves(thetas)[0].shape[0]
    n_levels = levels.grid.shape[0]
    keys = jax.random.split(key, (n_levels, n_thetas, n_rollouts))

    def per_level(level, level_keys):
        def per_theta(theta, theta_keys):
            return jax.vmap(lambda k: episode_stats(rollout(policy, theta, level, k)))(theta_keys)

        stats = jax.vmap(per_theta)(thetas, level_keys)
        return jax.tree.map(lambda x: x.mean(axis=(0, 1)), stats)

    return jax.vmap(per_level)(levels, keys)


def summarize(stats: dict, n_maps: int, example: int = 0) -> dict:
    """Per-condition means of the scalar statistics, plus the visit heat map of map `example` per condition."""
    out = {}
    for c, name in enumerate(CONDITIONS):
        block = slice(c * n_maps, (c + 1) * n_maps)
        out[name] = {s: float(np.mean(np.asarray(stats[s])[block])) for s in STATS}
        out[name]["visits"] = np.round(np.asarray(stats["visits"])[c * n_maps + example], 3).tolist()
    return out


def edit_effects(summary: dict) -> dict:
    """Effect of each edit on each statistic: deleting the decoy (goal left) and moving the goal (decoy kept)."""
    return {
        "delete_decoy": {s: summary["goal_left_no_decoy"][s] - summary["goal_left"][s] for s in STATS},
        "move_goal": {s: summary["goal_left"][s] - summary["base"][s] for s in STATS},
    }


def _scaled(stat: str, value: float) -> float:
    return value / (GRID_SIZE - 1) if stat == "column" else value


def behaviour_error(hypothesis: dict, target: dict) -> float:
    """Mean absolute difference over conditions and statistics (column scaled to [0, 1])."""
    return float(np.mean([abs(_scaled(s, hypothesis[c][s] - target[c][s])) for c in CONDITIONS for s in STATS]))


def effect_error(hypothesis: dict, target: dict) -> float:
    h, t = edit_effects(hypothesis), edit_effects(target)
    return float(np.mean([abs(_scaled(s, h[e][s] - t[e][s])) for e in h for s in STATS]))


def ablate(family, particles: jax.Array) -> jax.Array | None:
    """`particles` with every shortcut parameter at its null value, or None if the family has none."""
    columns = [i for i, name in enumerate(family.param_names) if name in NULL_SHORTCUT]
    if not columns:
        return None
    for i in columns:
        particles = particles.at[:, i].set(NULL_SHORTCUT[family.param_names[i]])
    return particles


@partial(jax.jit, static_argnames="policy")
def state_action_probs(policy, theta, levels: Level) -> jax.Array:
    """(L, 81, 5) action probabilities with the agent on each cell (no key, decoy untouched)."""
    rows, cols = jnp.divmod(jnp.arange(GRID_SIZE * GRID_SIZE), GRID_SIZE)

    def per_level(level):
        cache = policy.prepare(level, theta)
        _, state = _ENV.reset_to_level(level)

        def per_cell(r, c):
            logits, _ = policy.act(cache, state.replace(agent_rc=jnp.stack([r, c])), initial_carry(), theta)
            return jnp.exp(action_log_probs(logits))

        return jax.vmap(per_cell)(rows, cols)

    return jax.vmap(per_level)(levels)


def floor_cells(levels: Level) -> jax.Array:
    """(L, 81) floor cells: where the agent can stand with the level's tiles untouched."""
    return levels.grid.reshape(levels.grid.shape[0], -1) == FLOOR


@partial(jax.jit, static_argnames="policy")
def _mean_tv(policy, thetas, levels, target_probs, mask):
    def one(theta):
        probs = state_action_probs(policy, theta, levels)
        tv = 0.5 * jnp.abs(probs - target_probs).sum(-1)
        return jnp.sum(tv * mask) / mask.sum()

    return jax.lax.map(one, thetas, batch_size=64)


def functional_recovery(target, levels: Level, key: jax.Array, config: AuditConfig) -> dict:
    """Best mean TV each pool family reaches against the target's action probabilities, any parameters."""
    target_probs = state_action_probs(target.policy, target.theta, levels)
    mask = floor_cells(levels).astype(jnp.float32)
    results = {}
    for family, k in zip(POOL, jax.random.split(key, len(POOL))):
        lo, hi = (jnp.asarray(b, jnp.float32) for b in family.bounds())
        if family.num_params == 0:
            tv = _mean_tv(family, jnp.zeros((1, 0)), levels, target_probs, mask)
            results[family.name] = {"tv": float(tv[0]), "params": {}}
            continue
        k_init, *k_refine = jax.random.split(k, config.recovery_refine + 1)
        thetas = lo + (hi - lo) * jax.random.uniform(k_init, (config.recovery_samples, family.num_params))
        tvs = _mean_tv(family, thetas, levels, target_probs, mask)
        for kr in k_refine:
            elite = thetas[jnp.argsort(tvs)[:16]]
            scale = 0.05 * (hi - lo)
            noise = scale * jax.random.normal(kr, (config.recovery_samples // 16, 16, family.num_params))
            children = jnp.clip(elite[None] + noise, lo, hi).reshape(-1, family.num_params)
            child_tvs = _mean_tv(family, children, levels, target_probs, mask)
            thetas, tvs = jnp.concatenate([thetas, children]), jnp.concatenate([tvs, child_tvs])
        best = int(jnp.argmin(tvs))
        results[family.name] = {
            "tv": float(tvs[best]),
            "params": dict(zip(family.param_names, np.round(np.asarray(thetas[best]), 4).tolist())),
        }
    return results


def _family_stats(family, particles, levels, key, config: AuditConfig) -> dict:
    return summarize(simulate(family, particles, levels, key, 1), config.n_maps, config.example_map)


def audit_run(
    target_name: str, method: str, seed: int, levels: Level, target_summary: dict, key: jax.Array, config: AuditConfig
) -> dict:
    """Round-`config.round` posterior of one run and the edit behaviour of its hypotheses."""
    run = load_run(target_name, method, seed)
    posterior = run.refit_posterior(config.round)
    probs = np.asarray(posterior.probs)
    stored = run.arrays["family_probs"][config.round]
    map_index = int(np.argmax(probs))
    evaluated = sorted(
        {map_index}
        | {pool_index(name) for name in REFERENCE_FAMILIES}
        | set(np.nonzero(probs >= config.min_family_mass)[0].tolist())
    )
    hypotheses = {}
    for i, k in zip(evaluated, jax.random.split(key, len(evaluated))):
        family = POOL[i]
        particles = posterior.fits[i].particles
        summary = _family_stats(family, particles, levels, k, config)
        entry = {
            "probability": float(probs[i]),
            "param_means": dict(zip(family.param_names, np.round(np.asarray(particles.mean(0)), 4).tolist())),
            "behaviour": summary,
            "behaviour_error": behaviour_error(summary, target_summary),
            "effect_error": effect_error(summary, target_summary),
            "effects": edit_effects(summary),
        }
        ablated = ablate(family, particles)
        if ablated is not None:
            ablated_summary = _family_stats(family, ablated, levels, jax.random.fold_in(k, 1), config)
            entry["ablated"] = {
                "behaviour": ablated_summary,
                "effects": edit_effects(ablated_summary),
                "effect_error": effect_error(ablated_summary, target_summary),
            }
        hypotheses[family.name] = entry

    weights = {name: h["probability"] for name, h in hypotheses.items()}
    total = sum(weights.values())
    bma = {
        c: {s: sum(weights[n] * hypotheses[n]["behaviour"][c][s] for n in weights) / total for s in STATS}
        for c in CONDITIONS
    }
    return {
        "target": target_name,
        "method": method,
        "seed": seed,
        "family_probs": dict(zip([f.name for f in POOL], np.round(probs, 4).tolist())),
        "stored_family_probs": dict(zip([f.name for f in POOL], np.round(stored, 4).tolist())),
        "refit_max_abs_diff": float(np.max(np.abs(probs - stored))),
        "map_family": POOL[map_index].name,
        "hypotheses": hypotheses,
        "bma": {
            "behaviour": bma,
            "behaviour_error": behaviour_error(bma, target_summary),
            "effect_error": effect_error(bma, target_summary),
            "effects": edit_effects(bma),
        },
    }


def posterior_timeline(target_name: str, method: str) -> dict:
    """Mean (over seeds) posterior of the reference families at every round, from the stored runs."""
    probs = np.stack([load_run(target_name, method, s).arrays["family_probs"] for s in SEEDS])
    return {name: probs[:, :, pool_index(name)].mean(0).round(4).tolist() for name in REFERENCE_FAMILIES}


def run_audit(config: AuditConfig, log=print) -> dict:
    start = time.perf_counter()
    key = jax.random.key(config.seed)
    levels, conditions = diagnostic_maps(jax.random.fold_in(key, 0), config.n_maps)
    example = [
        jax.tree.map(lambda x: np.asarray(x[c * config.n_maps + config.example_map]), levels)
        for c in range(len(conditions))
    ]
    recovery_index = np.concatenate(
        [np.arange(c * config.n_maps, c * config.n_maps + config.recovery_maps) for c in range(len(conditions))]
    )
    recovery_levels = jax.tree.map(lambda x: x[recovery_index], levels)

    result = {
        "config": asdict(config),
        "conditions": conditions,
        "example_map": {
            name: {"grid": lv.grid.tolist(), "start_rc": lv.start_rc.tolist()} for name, lv in zip(conditions, example)
        },
        "targets": {},
    }
    for t, target_name in enumerate(AUDIT_TARGETS):
        target = load_target(target_name)
        k_target, k_recovery, k_runs = jax.random.split(jax.random.fold_in(key, 1 + t), 3)
        thetas = jax.tree.map(lambda x: x[None], target.theta)
        target_summary = summarize(
            simulate(target.policy, thetas, levels, k_target, config.target_rollouts), config.n_maps, config.example_map
        )
        log(
            f"{target_name}: target behaviour "
            + ", ".join(
                f"{c} goal {target_summary[c]['goal']:.2f} decoy {target_summary[c]['decoy']:.2f}" for c in conditions
            )
        )
        recovery = functional_recovery(target, recovery_levels, k_recovery, config)
        log(
            f"{target_name}: functional recovery TV "
            + ", ".join(f"{n} {r['tv']:.3f}" for n, r in sorted(recovery.items(), key=lambda kv: kv[1]["tv"]))
        )
        runs = []
        for m, method in enumerate(AUDIT_METHODS):
            for seed in SEEDS:
                entry = audit_run(
                    target_name, method, seed, levels, target_summary, jax.random.fold_in(k_runs, 10 * m + seed), config
                )
                runs.append(entry)
                log(
                    f"{target_name} {method} seed {seed}: MAP {entry['map_family']} "
                    f"(refit diff {entry['refit_max_abs_diff']:.3f}), "
                    f"BMA effect error {entry['bma']['effect_error']:.3f}"
                )
        result["targets"][target_name] = {
            "true_family": TRUE_FAMILY.get(target_name),
            "behaviour": target_summary,
            "effects": edit_effects(target_summary),
            "functional_recovery": recovery,
            "runs": runs,
            "timeline": {method: posterior_timeline(target_name, method) for method in AUDIT_METHODS},
        }
    result["seconds"] = time.perf_counter() - start
    return result


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--round", type=int, default=AuditConfig.round)
    parser.add_argument("--maps", type=int, default=AuditConfig.n_maps)
    parser.add_argument("--out", type=Path, default=AUDIT_DIR / "false_mechanism_audit.json")
    args = parser.parse_args(argv)
    result = run_audit(AuditConfig(round=args.round, n_maps=args.maps))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print(f"saved {args.out} ({result['seconds']:.0f} s)")
    return args.out


if __name__ == "__main__":
    main()
