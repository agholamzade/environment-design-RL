"""Open-world (M-open) runs: the EIG designer plus LLM-written programs when no library program fits.

Usage:
    python -m src.experiments.run_mopen --target mopen_wall_follower --seed 0 [--backend claude_code]
    python -m src.experiments.run_mopen --all [--backend claude_code|openai] [--cache-only]

The loop is the closed-world ACCEL-EIG loop (same keys, so rounds before the first expansion
match that run exactly) plus a prequential predictive check (as in the Model Discovery Agent,
Murphy 2026) from round 1 on: the
previous round's MAP model scores the newest trajectory and every earlier one, and if their
median per-step NLL exceeds `tau_e` while fewer than `max_expansions` expansions have
happened, the proposer writes new policy programs from the worst-explained episodes. Validated
programs join the pool, the posterior is refit, and the pool is pruned back to `pool_cap`
families by posterior mass. At the end every surviving hypothesis is reported with its OOD
cross-entropy, parameter count, MDL complexity (-log2 posterior) and Halstead effort.
"""

import argparse
import dataclasses
import inspect
import json
import math
import os
import re
import time
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import yaml
from jax.scipy.special import logsumexp
from radon.metrics import h_visit

from src.design.scoring import DesignBelief, thin_posterior
from src.env.minigrid_env import sample_solvable_levels
from src.env.vgdl_export import level_to_vgdl
from src.experiments.query_suite import DEFAULT_PATH as QUERY_SUITE_PATH
from src.experiments.query_suite import QuerySuite, load_query_suite
from src.experiments.run_closed_world import (
    METHOD_KEY_INDEX,
    RUNS_DIR,
    RunConfig,
    _unstack,
    action_entropy,
    design_level,
    predictive_log_probs,
    query_errors,
    summarize_posterior,
)
from src.inference.smc import (
    ModelPosterior,
    action_log_probs_along,
    compute_model_posterior,
    make_dataset,
    trajectory_loglik,
)
from src.models import symbolic_pool
from src.models.policy import initial_carry
from src.models.symbolic_pool import CORE_FAMILIES, POOL
from src.mopen.proposer import (
    DEFAULT_TIMEOUT_S,
    SYSTEM_PROMPT,
    ClaudeCodeBackend,
    OpenAICompatibleBackend,
    Proposer,
    anonymous_id,
    contrast_rows,
    expansion_prompt,
)
from src.targets.registry import load_target

REPO_ROOT = Path(__file__).resolve().parents[2]
MOPEN_DIR = REPO_ROOT / "artifacts" / "mopen"
MOPEN_TARGETS = ("mopen_wall_follower", "ppo_biased")
MOPEN_SEEDS = (0, 1, 2)
DESIGN_METHOD = "accel_eig"
_CORE_BY_NAME = {family.name: family for family in CORE_FAMILIES}


@dataclass(frozen=True)
class MOpenConfig:
    run: RunConfig = field(default_factory=RunConfig)
    tau_e: float = 0.65
    max_expansions: int = 3
    n_new: int = 3
    pool_cap: int = 16
    worst_episodes: int = 2

    @classmethod
    def from_settings(cls, settings: dict, **run_overrides) -> "MOpenConfig":
        """Build from `configs/default.yaml`, with `RunConfig` overrides (e.g. budget)."""
        return cls(
            run=RunConfig.from_settings(settings, **run_overrides),
            tau_e=settings["mopen_tau_e"],
            max_expansions=settings["mopen_max_expansions"],
        )


@partial(jax.jit, static_argnames="family")
def per_step_nll(family, particles: jax.Array, log_weights: jax.Array, trajectories) -> jax.Array:
    """(N,) per-step NLL of each trajectory under the family's particle-mixture predictive."""

    def one(trajectory):
        loglik = jax.vmap(lambda theta: trajectory_loglik(family, theta, trajectory))(particles)
        return -logsumexp(log_weights + loglik) / jnp.maximum(trajectory.valid.sum(), 1)

    return jax.vmap(one)(trajectories)


@partial(jax.jit, static_argnames="family")
def predictive_action_probs(family, particles: jax.Array, log_weights: jax.Array, trajectory) -> jax.Array:
    """(T, 5) the family's particle-mixture action probabilities at each recorded state."""
    level = jax.tree.map(lambda x: x[0], trajectory.states.level)

    def per_particle(theta):
        return action_log_probs_along(family, family.prepare(level, theta), theta, trajectory)

    log_probs = jax.vmap(per_particle)(particles)
    return jnp.exp(logsumexp(log_weights[:, None, None] + log_probs, axis=0))


@partial(jax.jit, static_argnames="family")
def carry_changes(family, theta: jax.Array, trajectories) -> jax.Array:
    """(N,) whether the family's carry ever changes along each recorded trajectory (teacher-forced)."""

    def one(trajectory):
        cache = family.prepare(jax.tree.map(lambda x: x[0], trajectory.states.level), theta)

        def step(carry, inputs):
            state, valid = inputs
            next_carry = family.act(cache, state, carry, theta)[1]
            return jnp.where(valid, next_carry, carry), valid & jnp.any(next_carry != carry)

        return jax.lax.scan(step, initial_carry(), (trajectory.states, trajectory.valid))[1].any()

    return jax.vmap(one)(trajectories)


def predictive_check(pool, posterior: ModelPosterior, dataset, key: jax.Array, n_eval: int) -> dict:
    """Median per-step NLL of the MAP model over every stored trajectory (the newest included)."""
    belief = thin_posterior(posterior, key, n_eval)
    best = int(np.argmax(np.asarray(posterior.probs)))
    nll = per_step_nll(pool[best], belief.particles[best], belief.log_particle_weights[best], dataset.trajectories)
    nll = np.asarray(nll)[np.asarray(dataset.mask)]
    return {
        "map_index": best,
        "map_family": pool[best].name,
        "belief": belief,
        "nll": nll,
        "e_star": float(np.median(nll)),
    }


def _unique_name(base: str, taken: set[str]) -> str:
    base = re.sub(r"\W+", "_", base).strip("_")[:48] or "program"
    name, k = base, 2
    while name in taken:
        name, k = f"{base}_{k}", k + 1
    return name


def expand(
    pool: list,
    programs: dict,
    check: dict,
    dataset,
    levels: list,
    trajectories: list,
    proposer: Proposer,
    config: MOpenConfig,
    agent_id: str,
    index: int,
) -> dict:
    """Ask for new programs from the worst-explained episodes; append the validated ones to `pool`."""
    belief, mask, best = check["belief"], np.asarray(dataset.mask), check["map_index"]
    tried = []
    for i, family in enumerate(pool):
        nll = per_step_nll(family, belief.particles[i], belief.log_particle_weights[i], dataset.trajectories)
        tried.append((family.name, family.param_names, float(np.median(np.asarray(nll)[mask]))))

    worst = []
    for idx in np.argsort(-check["nll"])[: config.worst_episodes]:
        trajectory = trajectories[idx]
        predicted = predictive_action_probs(
            pool[best], belief.particles[best], belief.log_particle_weights[best], trajectory
        )
        rows = contrast_rows(
            np.asarray(trajectory.states.agent_rc),
            np.asarray(trajectory.states.has_key),
            np.asarray(trajectory.actions),
            np.asarray(trajectory.valid),
            np.asarray(predicted),
        )
        worst.append((level_to_vgdl(levels[idx]), rows, float(check["nll"][idx])))

    prompt = expansion_prompt(agent_id, check["e_star"], config.tau_e, check["map_family"], tried, worst, config.n_new)
    accepted, attempts = proposer.propose(prompt, n_new=config.n_new)
    added = []
    for hypothesis, family in accepted:
        name = _unique_name(f"LLM{index}_{hypothesis.name}", {f.name for f in pool})
        pool.append(dataclasses.replace(family, name=name))
        programs[name] = hypothesis
        added.append(name)
    return {
        "index": index,
        "e_star": check["e_star"],
        "map_family": check["map_family"],
        "prompt_key": proposer.cache_key(SYSTEM_PROMPT, prompt),
        "tried": tried,
        "attempts": attempts,
        "added": added,
    }


def prune(pool: list, posterior: ModelPosterior, cap: int) -> tuple[list, ModelPosterior, list[str]]:
    """Keep the `cap` families with the highest posterior mass."""
    if len(pool) <= cap:
        return pool, posterior, []
    keep = np.sort(np.argsort(-np.asarray(posterior.log_posterior))[:cap])
    log_posterior = posterior.log_posterior[keep]
    kept = ModelPosterior(
        jax.nn.softmax(log_posterior),
        posterior.log_evidence[keep],
        log_posterior,
        tuple(posterior.fits[i] for i in keep),
    )
    removed = [family.name for i, family in enumerate(pool) if i not in set(keep.tolist())]
    return [pool[i] for i in keep], kept, removed


def halstead_effort(source: str | None) -> float | None:
    if not source:
        return None
    try:
        return float(h_visit(source).total.effort)
    except Exception:  # noqa: BLE001 (unparseable fragments have no Halstead effort)
        return None


_UNIFORM_SOURCE = "def logits_table(level, params):\n    return jnp.zeros(Q_SHAPE)\n"
_GREEDY_SOURCE = inspect.getsource(symbolic_pool._aimed_cells) + inspect.getsource(symbolic_pool._greedy_table)
_PLANNER_SOURCE = inspect.getsource(symbolic_pool._planner_table)


def family_source(name: str, programs: dict) -> str | None:
    """The program text of an LLM hypothesis, or the logits-table code of a closed-world family.

    Both count the shared primitives (`solve_vi`, `manhattan_route`, ...) as single calls, so
    their Halstead efforts are comparable.
    """
    if name in programs:
        return programs[name].code
    if name not in _CORE_BY_NAME:
        return None
    if name == "UniformRandom":
        return _UNIFORM_SOURCE
    return _GREEDY_SOURCE if name.startswith("Greedy") else _PLANNER_SOURCE


def hypothesis_table(
    pool,
    posterior: ModelPosterior,
    programs: dict,
    suite_trajectories,
    suite_probs,
    target_entropy: float,
    key: jax.Array,
    n_eval: int,
) -> list[dict]:
    belief = thin_posterior(posterior, key, n_eval)
    log2_posterior = np.asarray(jax.nn.log_softmax(posterior.log_posterior)) / math.log(2)
    rows = []
    for i, family in enumerate(pool):
        single = DesignBelief(jnp.zeros(1), (belief.particles[i],), (belief.log_particle_weights[i],))
        nll, _ = query_errors(
            predictive_log_probs((family,), single, suite_trajectories), suite_probs, suite_trajectories.valid
        )
        program = programs.get(family.name)
        rows.append(
            {
                "name": family.name,
                "origin": "llm" if program else "closed_world",
                "num_params": family.num_params,
                "param_names": list(family.param_names),
                "posterior": float(posterior.probs[i]),
                "mdl_bits": max(float(-log2_posterior[i]), 0.0),
                "uses_carry": family.stateful
                and bool(carry_changes(family, belief.particles[i][0], suite_trajectories).any()),
                "ood_nll": nll,
                "excess_nll": nll - target_entropy,
                "halstead_effort": halstead_effort(family_source(family.name, programs)),
                "program": program.to_dict() if program else None,
            }
        )
    return rows


def closed_world_floor(target: str, runs_dir: Path = RUNS_DIR) -> float | None:
    """Mean final OOD NLL of the closed-world EIG runs on `target`, if available."""
    finals = [
        json.loads(p.read_text())["rounds"][-1]["ood_nll"]
        for p in runs_dir.glob(f"{target}_{DESIGN_METHOD}_seed*.json")
    ]
    return float(np.mean(finals)) if finals else None


def run_mopen(
    target_name: str, seed: int, config: MOpenConfig, suite: QuerySuite, proposer: Proposer, log=None
) -> dict:
    """One M-open run; returns its JSON record."""
    start, calls_before = time.perf_counter(), proposer.calls
    run = config.run
    target = load_target(target_name)
    agent_id = anonymous_id(target_name)
    suite_trajectories = suite.target_trajectories(target_name)
    suite_probs = suite.target_probs(target_name)
    target_entropy = action_entropy(suite_probs, suite_trajectories.valid)

    seed_key = jax.random.key(seed)
    method_key = jax.random.fold_in(jax.random.fold_in(seed_key, 2), METHOD_KEY_INDEX[DESIGN_METHOD])
    levels = list(_unstack(sample_solvable_levels(jax.random.fold_in(seed_key, 0), run.passive_levels, "uniform")))
    passive_keys = jax.random.split(jax.random.fold_in(seed_key, 1), run.passive_levels)
    trajectories = [target.rollout(level, k) for level, k in zip(levels, passive_keys)]
    capacity = run.passive_levels + run.budget

    pool, programs, expansions, rounds, designs = list(POOL), {}, [], [], []
    previous = None
    for r in range(run.budget + 1):
        dataset = make_dataset(trajectories, capacity)
        k_eval, k_design, k_execute = jax.random.split(jax.random.fold_in(method_key, r), 3)
        check, expansion = None, None
        if previous is not None:
            check = predictive_check(*previous, dataset, jax.random.fold_in(seed_key, 1000 + r), run.eval_particles)
            if check["e_star"] > config.tau_e and len(expansions) < config.max_expansions:
                expansion = expand(
                    pool,
                    programs,
                    check,
                    dataset,
                    levels,
                    trajectories,
                    proposer,
                    config,
                    agent_id,
                    len(expansions) + 1,
                )
                expansion["round"] = r
                expansions.append(expansion)

        posterior = compute_model_posterior(
            tuple(pool), dataset, jax.random.fold_in(jax.random.fold_in(seed_key, 3), r), run.smc
        )
        pool, posterior, removed = prune(pool, posterior, config.pool_cap)
        if expansion is not None:
            expansion["pruned"] = removed

        belief = thin_posterior(posterior, k_eval, run.eval_particles)
        nll, tv = query_errors(
            predictive_log_probs(tuple(pool), belief, suite_trajectories), suite_probs, suite_trajectories.valid
        )
        record = {
            "round": r,
            "ood_nll": nll,
            "excess_nll": nll - target_entropy,
            "action_tv": tv,
            "pool_size": len(pool),
            "e_star": None if check is None else check["e_star"],
            "expanded": expansion is not None,
        } | summarize_posterior(posterior, pool)
        rounds.append(record)
        if log is not None:
            log(record)

        if r < run.budget:
            level, score = design_level(DESIGN_METHOD, posterior, k_design, run, tuple(pool))
            trajectory = target.rollout(level, k_execute)
            levels.append(level)
            trajectories.append(trajectory)
            designs.append(
                {
                    "round": r + 1,
                    "design_score": score,
                    "target_steps": int(trajectory.valid.sum()),
                    "vgdl": level_to_vgdl(level),
                }
            )
        previous = (tuple(pool), posterior)

    floor = closed_world_floor(target_name)
    final_nll = rounds[-1]["ood_nll"]
    return {
        "target": target_name,
        "seed": seed,
        "agent_id": agent_id,
        "backend": proposer.backend.model_id,
        "config": asdict(config),
        "jax_backend": jax.default_backend(),
        "seconds": time.perf_counter() - start,
        "target_entropy": target_entropy,
        "rounds": rounds,
        "expansions": expansions,
        "designs": designs,
        "first_expansion_round": expansions[0]["round"] if expansions else None,
        "closed_world_floor": floor,
        "ood_nll_reduction": None if floor is None else (floor - final_nll) / floor,
        "llm_calls": proposer.calls - calls_before,
        "hypotheses": hypothesis_table(
            pool,
            posterior,
            programs,
            suite_trajectories,
            suite_probs,
            target_entropy,
            jax.random.fold_in(seed_key, 2000),
            run.eval_particles,
        ),
    }


def make_proposer(args, temperature: float) -> Proposer:
    if args.backend == "openai":
        if not (args.base_url and args.model):
            raise SystemExit("--backend openai needs --base-url and --model")
        backend = OpenAICompatibleBackend(args.base_url, args.model, args.api_key_env, temperature, args.llm_timeout)
    else:
        backend = ClaudeCodeBackend(model=args.model, timeout_s=args.llm_timeout)
    return Proposer(backend, temperature=temperature, cache_only=args.cache_only)


def main(argv: list[str] | None = None) -> list[Path]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--target", choices=MOPEN_TARGETS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--all", action="store_true", help="every M-open target x seeds 0-2")
    parser.add_argument("--budget", type=int, default=None, help="default: configs/default.yaml")
    parser.add_argument("--backend", choices=("claude_code", "openai"), default="claude_code")
    parser.add_argument("--model", default=None, help="model name (Claude Code alias or the endpoint's model)")
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible endpoint, e.g. http://node:8000/v1")
    parser.add_argument("--api-key-env", default=None, help="environment variable holding the endpoint's key")
    parser.add_argument("--cache-only", action="store_true", help="replay cached LLM responses; never call out")
    parser.add_argument("--llm-timeout", type=int, default=DEFAULT_TIMEOUT_S, help="seconds per LLM call")
    parser.add_argument("--out-dir", type=Path, default=MOPEN_DIR)
    parser.add_argument("--query-suite", type=Path, default=QUERY_SUITE_PATH)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--wandb-mode", choices=("online", "offline", "disabled"), default=os.environ.get("WANDB_MODE", "online")
    )
    args = parser.parse_args(argv)

    if args.all:
        runs = [(t, s) for t in MOPEN_TARGETS for s in MOPEN_SEEDS]
    elif args.target:
        runs = [(args.target, args.seed)]
    else:
        parser.error("give --target or --all")

    settings = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text())
    overrides = {"budget": args.budget} if args.budget is not None else {}
    config = MOpenConfig.from_settings(settings, **overrides)
    suite = load_query_suite(args.query_suite)
    proposer = make_proposer(args, settings["llm_temperature"])

    import wandb

    saved = []
    for target, seed in runs:
        path = args.out_dir / f"{target}_seed{seed}.json"
        if path.exists() and not args.overwrite:
            print(f"skip {path.name}: already done", flush=True)
            continue
        run = wandb.init(
            project=settings["wandb_project"],
            entity=settings["wandb_entity"],
            mode=args.wandb_mode,
            group="mopen",
            job_type="mopen",
            name=f"{target}_mopen_seed{seed}",
            reinit="finish_previous",
            config={"target": target, "seed": seed, "backend": proposer.backend.model_id} | asdict(config),
        )

        def log(record, run=run, target=target, seed=seed):
            run.log(
                {k: v for k, v in record.items() if isinstance(v, (int, float)) and not isinstance(v, bool)},
                step=record["round"],
            )
            check = "" if record["e_star"] is None else f" | e* {record['e_star']:.2f}"
            print(
                f"{target}_seed{seed} r{record['round']:2d} | OOD NLL {record['ood_nll']:.3f}{check} | "
                f"pool {record['pool_size']}{' (expanded)' if record['expanded'] else ''} | MAP {record['map_family']}",
                flush=True,
            )

        record = run_mopen(target, seed, config, suite, proposer, log)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=1))
        run.summary.update(
            {
                "final_ood_nll": record["rounds"][-1]["ood_nll"],
                "llm_calls": record["llm_calls"],
                "first_expansion_round": record["first_expansion_round"] or -1,
            }
        )
        run.finish()
        saved.append(path)
        print(f"saved {path} ({record['seconds']:.0f} s, {record['llm_calls']} LLM calls)", flush=True)
    return saved


if __name__ == "__main__":
    main()
