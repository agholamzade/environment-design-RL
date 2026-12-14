"""Closed-world active experiment design: which pool family drives a frozen target?

Usage:
    python -m src.experiments.run_closed_world --target risk_averse --method accel_eig --seed 0 [--budget 5]
    python -m src.experiments.run_closed_world --shard I --num-shards K   # every K-th run of the full grid

Every run starts from the same N_0 passive levels per seed, so round 0 is identical across
methods. Each round refits the 10-family posterior on all data, scores its Bayes-model-average
predictions against the target's cached behaviour on the held-out query suite, designs one new
level with the chosen method and observes one target trajectory on it.
"""

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import yaml
from jax.scipy.special import logsumexp

from src.design.accel_search import ACCELConfig, evolve_level, random_dr_level
from src.design.scoring import DesignBelief, LevelScorer, thin_posterior
from src.env.minigrid_env import sample_solvable_levels
from src.env.vgdl_export import level_to_vgdl
from src.experiments.query_suite import DEFAULT_PATH as QUERY_SUITE_PATH
from src.experiments.query_suite import QuerySuite, load_query_suite
from src.inference.smc import SMCConfig, action_log_probs_along, compute_model_posterior, make_dataset
from src.models.policy import Trajectory
from src.models.symbolic_pool import POOL
from src.targets.registry import TARGET_NAMES, TRUE_FAMILY, load_target

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = REPO_ROOT / "artifacts" / "runs"
METHODS = ("random_dr", "ued_proxy", "accel_eig", "ued_sfl")
OBJECTIVE = {"ued_proxy": "ued_proxy", "accel_eig": "eig", "ued_sfl": "ued_sfl"}
# Each method's random-key offset. Fixed (index 3 belonged to a designer that is not part of this
# release) so that rerunning reproduces the stored runs exactly; give a new method a new index.
METHOD_KEY_INDEX = {"random_dr": 0, "ued_proxy": 1, "accel_eig": 2, "ued_sfl": 4}
SEEDS = tuple(range(5))
FAMILY_NAMES = tuple(family.name for family in POOL)


@dataclass(frozen=True)
class RunConfig:
    budget: int = 15
    passive_levels: int = 2
    design_particles: int = 8
    eval_particles: int = 16
    rollouts: int = 4
    smc: SMCConfig = field(default_factory=SMCConfig)
    accel: ACCELConfig = field(default_factory=ACCELConfig)

    @classmethod
    def from_settings(cls, settings: dict, **overrides) -> "RunConfig":
        """Build from `configs/default.yaml`, then apply overrides."""
        config = cls(
            budget=settings["budget"],
            passive_levels=settings["passive_seeds"],
            design_particles=settings["smc_eval_particles"],
            rollouts=settings["accel_rollouts"],
            smc=SMCConfig.from_settings(settings),
            accel=ACCELConfig.from_settings(settings),
        )
        return replace(config, **overrides)


def run_grid(methods=METHODS) -> list[tuple[str, str, int]]:
    """Every (target, method, seed) of the sweep for `methods`, in a fixed order."""
    return [(target, method, seed) for target in TARGET_NAMES for method in methods for seed in SEEDS]


def run_name(target: str, method: str, seed: int) -> str:
    return f"{target}_{method}_seed{seed}"


@partial(jax.jit, static_argnames=("pool",))
def predictive_log_probs(pool, belief: DesignBelief, trajectories: Trajectory) -> jax.Array:
    """(Q, T, 5) Bayes-model-average action log-probabilities at every recorded query state."""
    per_family = []
    for family, particles, log_w, log_m in zip(
        pool, belief.particles, belief.log_particle_weights, belief.log_model_probs
    ):

        def per_query(trajectory, family=family, particles=particles):
            level = jax.tree.map(lambda x: x[0], trajectory.states.level)
            caches = jax.vmap(family.prepare, in_axes=(None, 0))(level, particles)
            return jax.vmap(lambda c, theta: action_log_probs_along(family, c, theta, trajectory))(caches, particles)

        log_probs = jax.vmap(per_query)(trajectories)  # (Q, n_particles, T, 5)
        per_family.append(log_m + logsumexp(log_w[None, :, None, None] + log_probs, axis=1))
    return logsumexp(jnp.stack(per_family), axis=0)


def query_errors(log_bma: jax.Array, target_probs: jax.Array, valid: jax.Array) -> tuple[float, float]:
    """Per-step action cross-entropy (nats) and total-variation distance to the target, over valid steps."""
    cross_entropy = -(target_probs * log_bma).sum(-1)
    total_variation = 0.5 * jnp.abs(target_probs - jnp.exp(log_bma)).sum(-1)
    n = valid.sum()
    return float(jnp.where(valid, cross_entropy, 0.0).sum() / n), float(
        jnp.where(valid, total_variation, 0.0).sum() / n
    )


def action_entropy(target_probs: jax.Array, valid: jax.Array) -> float:
    """The target's own per-step action entropy (nats): the floor of any model's cross-entropy."""
    entropy = -(target_probs * jnp.log(jnp.clip(target_probs, 1e-12, 1.0))).sum(-1)
    return float(jnp.where(valid, entropy, 0.0).sum() / valid.sum())


def design_level(method: str, posterior, key: jax.Array, config: RunConfig, pool=POOL):
    """The next level to test and the design objective's score for it (None for random levels)."""
    k_thin, _, k_search = jax.random.split(key, 3)  # three keys, as in the stored runs
    if method == "random_dr":
        return random_dr_level(k_search), None
    belief = thin_posterior(posterior, k_thin, config.design_particles)
    result = evolve_level(LevelScorer(OBJECTIVE[method], pool, config.rollouts), belief, k_search, config.accel)
    return result.best_level, float(result.best_score)


def summarize_posterior(posterior, pool=POOL) -> dict:
    names = [family.name for family in pool]
    probs = np.asarray(posterior.probs)
    nonzero = probs[probs > 0]
    return {
        "map_family": names[int(probs.argmax())],
        "entropy_bits": float(-(nonzero * np.log2(nonzero)).sum()),
        "family_probs": dict(zip(names, probs.tolist())),
        "log_evidence": dict(zip(names, np.asarray(posterior.log_evidence).tolist())),
        "param_means": {
            family.name: dict(zip(family.param_names, np.asarray(fit.particles).mean(axis=0).tolist()))
            for family, fit in zip(pool, posterior.fits)
        },
    }


def run_closed_world(
    target_name: str, method: str, seed: int, config: RunConfig, suite: QuerySuite, log=None
) -> tuple[dict, dict[str, np.ndarray]]:
    """One run; returns its JSON record and NPZ arrays."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    start = time.perf_counter()
    target = load_target(target_name)
    true_index = FAMILY_NAMES.index(TRUE_FAMILY[target_name]) if target_name in TRUE_FAMILY else None
    query_trajectories = suite.target_trajectories(target_name)
    query_probs = suite.target_probs(target_name)
    target_entropy = action_entropy(query_probs, query_trajectories.valid)

    seed_key = jax.random.key(seed)
    method_key = jax.random.fold_in(jax.random.fold_in(seed_key, 2), METHOD_KEY_INDEX[method])
    levels = list(_unstack(sample_solvable_levels(jax.random.fold_in(seed_key, 0), config.passive_levels, "uniform")))
    passive_keys = jax.random.split(jax.random.fold_in(seed_key, 1), config.passive_levels)
    trajectories = [target.rollout(level, k) for level, k in zip(levels, passive_keys)]
    capacity = config.passive_levels + config.budget

    rounds, designs = [], []
    for r in range(config.budget + 1):
        posterior = compute_model_posterior(
            POOL,
            make_dataset(trajectories, capacity),
            jax.random.fold_in(jax.random.fold_in(seed_key, 3), r),
            config.smc,
        )
        k_eval, k_design, k_execute = jax.random.split(jax.random.fold_in(method_key, r), 3)
        eval_belief = thin_posterior(posterior, k_eval, config.eval_particles)
        nll, tv = query_errors(
            predictive_log_probs(POOL, eval_belief, query_trajectories), query_probs, query_trajectories.valid
        )
        initial_tv = rounds[0]["action_tv"] if rounds else tv
        record = {
            "round": r,
            "ood_nll": nll,
            "excess_nll": nll - target_entropy,
            "action_tv": tv,
            "delta": (initial_tv - tv) / initial_tv,
            "p_true": float(posterior.probs[true_index]) if true_index is not None else None,
        }
        record |= summarize_posterior(posterior)
        rounds.append(record)
        if log is not None:
            log(record)

        if r < config.budget:
            level, score = design_level(method, posterior, k_design, config)
            trajectory = target.rollout(level, k_execute)
            levels.append(level)
            trajectories.append(trajectory)
            designs.append(
                {
                    "round": r + 1,
                    "design_score": score,
                    "target_return": float(trajectory.rewards.sum()),
                    "target_steps": int(trajectory.valid.sum()),
                    "vgdl": level_to_vgdl(level),
                }
            )

    record = {
        "target": target_name,
        "method": method,
        "seed": seed,
        "true_family": TRUE_FAMILY.get(target_name),
        "families": FAMILY_NAMES,
        "target_entropy": target_entropy,
        "config": asdict(config),
        "backend": jax.default_backend(),
        "seconds": time.perf_counter() - start,
        "rounds": rounds,
        "designs": designs,
    }
    stacked = jax.tree.map(lambda *xs: np.stack([np.asarray(x) for x in xs]), *trajectories)
    arrays = {
        "grid": np.stack([np.asarray(level.grid) for level in levels]),
        "start_rc": np.stack([np.asarray(level.start_rc) for level in levels]),
        "actions": stacked.actions,
        "agent_rc": stacked.states.agent_rc,
        "rewards": stacked.rewards,
        "valid": stacked.valid,
        "family_probs": np.array([[rd["family_probs"][f] for f in FAMILY_NAMES] for rd in rounds]),
        "ood_nll": np.array([rd["ood_nll"] for rd in rounds]),
        "excess_nll": np.array([rd["excess_nll"] for rd in rounds]),
        "action_tv": np.array([rd["action_tv"] for rd in rounds]),
    }
    return record, arrays


def _unstack(batch):
    return [jax.tree.map(lambda x: x[i], batch) for i in range(batch.grid.shape[0])]


def save_run(record: dict, arrays: dict[str, np.ndarray], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / run_name(record["target"], record["method"], record["seed"])
    np.savez_compressed(stem.with_suffix(".npz"), **arrays)
    stem.with_suffix(".json").write_text(json.dumps(record, indent=1))
    return stem.with_suffix(".json")


def main(argv: list[str] | None = None) -> list[Path]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--target", choices=TARGET_NAMES)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--shard", type=int, help="run every --num-shards-th run of the grid, starting here")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS, help="restrict --shard to these")
    parser.add_argument("--budget", type=int, default=None, help="default: configs/default.yaml")
    parser.add_argument("--out-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--query-suite", type=Path, default=QUERY_SUITE_PATH)
    parser.add_argument("--overwrite", action="store_true", help="rerun runs whose JSON already exists")
    parser.add_argument(
        "--wandb-mode", choices=("online", "offline", "disabled"), default=os.environ.get("WANDB_MODE", "online")
    )
    args = parser.parse_args(argv)

    if args.shard is not None:
        runs = run_grid(tuple(args.methods))[args.shard :: args.num_shards]
    elif args.target and args.method:
        runs = [(args.target, args.method, args.seed)]
    else:
        parser.error("give --target and --method, or --shard")

    settings = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text())
    overrides = {"budget": args.budget} if args.budget is not None else {}
    config = RunConfig.from_settings(settings, **overrides)
    suite = load_query_suite(args.query_suite)

    import wandb

    saved = []
    for target, method, seed in runs:
        name = run_name(target, method, seed)
        if (args.out_dir / f"{name}.json").exists() and not args.overwrite:
            print(f"skip {name}: already done", flush=True)
            continue
        run = wandb.init(
            project=settings["wandb_project"],
            entity=settings["wandb_entity"],
            mode=args.wandb_mode,
            group="closed_world",
            job_type="closed_world",
            name=name,
            reinit="finish_previous",
            config={"target": target, "method": method, "seed": seed} | asdict(config),
        )

        def log(record, run=run, name=name):
            scalars = {k: v for k, v in record.items() if isinstance(v, (int, float)) and v is not None}
            run.log(scalars | {f"p/{f}": p for f, p in record["family_probs"].items()}, step=record["round"])
            p_true = "" if record["p_true"] is None else f" | p(m*) {record['p_true']:.3f}"
            print(
                f"{name} r{record['round']:2d} | OOD NLL {record['ood_nll']:.3f} | TV {record['action_tv']:.3f}"
                f"{p_true} | MAP {record['map_family']}",
                flush=True,
            )

        record, arrays = run_closed_world(target, method, seed, config, suite, log)
        saved.append(save_run(record, arrays, args.out_dir))
        run.summary.update({"seconds": record["seconds"], "final_ood_nll": record["rounds"][-1]["ood_nll"]})
        run.finish()
        print(f"saved {saved[-1]} ({record['seconds']:.0f} s)", flush=True)
    return saved


if __name__ == "__main__":
    main()
