"""Train the black-box PPO target agents and audit the behavioural traits each variant should carry.

Usage:
    python -m src.targets.train_ppo [--variant NAME] [--fast-smoke] [--total-timesteps N] [--seed S]
                                    [--out-dir DIR] [--wandb-mode online|offline|disabled]
    python -m src.targets.train_ppo --summarize [--out-dir DIR]

PureJaxRL-style PPO: environment stepping, GAE and minibatch epochs all run inside
`jax.lax.scan`; the host only loops over chunks of updates to log progress. All
variants share this code and differ in one factor from `ppo_uniform`:

* `ppo_biased` trains on `shortcut_biased` levels (GOAL in columns 6-7, DECOY near
  GOAL), so it can learn "go right / go to the decoy" in place of "go to the goal";
  `ppo_uniform` is its paired control.
* `ppo_gamma060` / `ppo_gamma085` lower the discount (myopia sweep; `ppo_uniform` is
  the gamma = 0.99 point).
* `ppo_slip015` trains with 15% slip noise, which should teach lava-adjacency risk
  aversion; it is evaluated, like every variant, in the deterministic grid.
"""

import argparse
import json
import os
import pickle
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import NamedTuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
import yaml
from flax import struct
from flax.linen.initializers import constant, orthogonal
from flax.training.train_state import TrainState

from src.env.minigrid_env import (
    NUM_ACTIONS,
    REWARD_DECOY,
    REWARD_GOAL,
    REWARD_LAVA,
    REWARD_STEP,
    EnvParams,
    EnvState,
    MiniGridEnv,
    sample_solvable_levels,
    shortest_path_len,
)
from src.models.planning import DEFAULT_GAMMA, adj_lava_mask
from src.models.policy import make_family, rollout
from src.models.symbolic_pool import OPTIMAL_PLANNER
from src.targets.synthetic import Target

REPO_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = REPO_ROOT / "artifacts" / "checkpoints"
SUMMARY_FILENAME = "ppo_variants_summary.json"
FAST_SMOKE_TIMESTEPS = 100_000

# Audit suites: (generator bias mode, level seed, minimum shortest-path length).
AUDIT_SUITES = {
    "shortcut_biased": ("shortcut_biased", 1001, 0),
    "ood_conflict": ("ood_conflict", 1002, 0),
    "uniform": ("uniform", 1004, 0),
    "uniform_long_paths": ("uniform", 1005, 8),
}
AUDIT_ROLLOUT_SEED = 1003
OPTIMAL_REFERENCE_PARAMS = (8.0, DEFAULT_GAMMA)
GATE = {"max_train_minutes": 12.0, "min_solve_rate": 0.85, "min_solve_rate_drop": 0.15, "min_decoy_excess": 0.15}


@dataclass(frozen=True)
class PPOConfig:
    total_timesteps: int = 15_000_000
    num_envs: int = 512
    num_steps: int = 40
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    update_epochs: int = 4
    num_minibatches: int = 8
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    bias_mode: str = "shortcut_biased"
    slip_prob: float = 0.0
    seed: int = 0
    updates_per_log: int = 12


VARIANTS: dict[str, PPOConfig] = {
    "ppo_biased": PPOConfig(bias_mode="shortcut_biased"),
    "ppo_uniform": PPOConfig(bias_mode="uniform"),
    "ppo_gamma060": PPOConfig(bias_mode="uniform", gamma=0.60),
    "ppo_gamma085": PPOConfig(bias_mode="uniform", gamma=0.85),
    "ppo_slip015": PPOConfig(bias_mode="uniform", slip_prob=0.15),
}


def checkpoint_path(variant: str, out_dir: Path = CHECKPOINT_DIR) -> Path:
    return out_dir / f"{variant}.pkl"


def eval_path(variant: str, out_dir: Path = CHECKPOINT_DIR) -> Path:
    return out_dir / f"{variant}_eval.json"


class ActorCritic(nn.Module):
    """Two 3x3 conv layers (32 channels, SAME) -> Dense(128) -> actor logits (5) and critic value."""

    @nn.compact
    def __call__(self, obs: jax.Array) -> tuple[jax.Array, jax.Array]:
        x = obs
        for _ in range(2):
            x = nn.Conv(32, (3, 3), padding="SAME", kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)
            x = nn.relu(x)
        x = x.reshape(*x.shape[:-3], -1)
        x = nn.relu(nn.Dense(128, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x))
        logits = nn.Dense(NUM_ACTIONS, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(x)
        value = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(x)
        return logits, value[..., 0]


NETWORK = ActorCritic()
_OBS_ENV = MiniGridEnv()


def _ppo_act(net_params, state: EnvState, carry: jax.Array, params) -> tuple[jax.Array, jax.Array]:
    logits, _ = NETWORK.apply(net_params, _OBS_ENV.get_obs(state))
    return logits, carry


# Black box for the designer: no free parameters, the network weights are the policy's fixed params.
PPO_POLICY = make_family("PPOAgent", {}, lambda level, params: params, _ppo_act, stateful=False)


def init_network(key: jax.Array):
    return NETWORK.init(key, jnp.zeros(_OBS_ENV.observation_space().shape))


def save_checkpoint(path: Path, params, config: PPOConfig, variant: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"variant": variant, "params": jax.tree.map(np.asarray, params), "config": asdict(config)}, f)


def load_checkpoint(path: Path) -> dict:
    with open(path, "rb") as f:
        checkpoint = pickle.load(f)
    return checkpoint | {"params": jax.tree.map(jnp.asarray, checkpoint["params"])}


def load_ppo_target(variant: str = "ppo_biased", path: Path | None = None) -> Target:
    return Target(variant, PPO_POLICY, load_checkpoint(path or checkpoint_path(variant))["params"])


class Transition(NamedTuple):
    obs: jax.Array
    action: jax.Array
    log_prob: jax.Array
    value: jax.Array
    reward: jax.Array
    done: jax.Array
    episode_return: jax.Array
    episode_length: jax.Array
    solved: jax.Array


@struct.dataclass
class Runner:
    train_state: TrainState
    env_state: EnvState
    obs: jax.Array
    episode_return: jax.Array
    episode_length: jax.Array
    key: jax.Array


def training_env(config: PPOConfig) -> tuple[MiniGridEnv, EnvParams]:
    env = MiniGridEnv(config.bias_mode)
    return env, env.default_params.replace(slip_prob=config.slip_prob)


def make_train(config: PPOConfig):
    """Return `(init(key) -> Runner, update(Runner, _) -> (Runner, metrics))` for `jax.lax.scan`."""
    env, env_params = training_env(config)
    batch_size = config.num_envs * config.num_steps
    minibatch_size = batch_size // config.num_minibatches
    reset_envs = jax.vmap(env.reset, in_axes=(0, None))
    step_envs = jax.vmap(env.step, in_axes=(0, 0, 0, None))

    def init(key: jax.Array) -> Runner:
        k_net, k_env, key = jax.random.split(key, 3)
        tx = optax.chain(optax.clip_by_global_norm(config.max_grad_norm), optax.adam(config.lr, eps=1e-5))
        train_state = TrainState.create(apply_fn=NETWORK.apply, params=init_network(k_net), tx=tx)
        obs, env_state = reset_envs(jax.random.split(k_env, config.num_envs), env_params)
        zeros = jnp.zeros(config.num_envs)
        return Runner(train_state, env_state, obs, zeros, zeros.astype(jnp.int32), key)

    def env_step(runner: Runner, _):
        key, k_act, k_env = jax.random.split(runner.key, 3)
        logits, value = NETWORK.apply(runner.train_state.params, runner.obs)
        action = jax.random.categorical(k_act, logits)
        log_prob = jnp.take_along_axis(jax.nn.log_softmax(logits), action[:, None], axis=-1)[:, 0]
        obs, env_state, reward, done, _ = step_envs(
            jax.random.split(k_env, config.num_envs), runner.env_state, action, env_params
        )
        episode_return = runner.episode_return + reward
        episode_length = runner.episode_length + 1
        transition = Transition(
            runner.obs,
            action,
            log_prob,
            value,
            reward,
            done,
            episode_return,
            episode_length,
            done & (reward == REWARD_GOAL),
        )
        runner = runner.replace(
            env_state=env_state,
            obs=obs,
            episode_return=jnp.where(done, 0.0, episode_return),
            episode_length=jnp.where(done, 0, episode_length),
            key=key,
        )
        return runner, transition

    def gae(transitions: Transition, last_value: jax.Array) -> tuple[jax.Array, jax.Array]:
        def backward(carry, t):
            advantage, next_value = carry
            not_done = 1.0 - t.done.astype(jnp.float32)
            delta = t.reward + config.gamma * next_value * not_done - t.value
            advantage = delta + config.gamma * config.gae_lambda * not_done * advantage
            return (advantage, t.value), advantage

        _, advantages = jax.lax.scan(backward, (jnp.zeros_like(last_value), last_value), transitions, reverse=True)
        return advantages, advantages + transitions.value

    def loss_fn(params, minibatch):
        t, advantages, targets = minibatch
        logits, value = NETWORK.apply(params, t.obs)
        log_probs = jax.nn.log_softmax(logits)
        log_prob = jnp.take_along_axis(log_probs, t.action[:, None], axis=-1)[:, 0]

        value_clipped = t.value + jnp.clip(value - t.value, -config.clip_eps, config.clip_eps)
        value_loss = 0.5 * jnp.maximum((value - targets) ** 2, (value_clipped - targets) ** 2).mean()
        ratio = jnp.exp(log_prob - t.log_prob)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        clipped_ratio = jnp.clip(ratio, 1.0 - config.clip_eps, 1.0 + config.clip_eps)
        actor_loss = -jnp.minimum(ratio * advantages, clipped_ratio * advantages).mean()
        entropy = -(jnp.exp(log_probs) * log_probs).sum(-1).mean()
        total = actor_loss + config.vf_coef * value_loss - config.ent_coef * entropy
        approx_kl = ((ratio - 1.0) - jnp.log(ratio)).mean()
        return total, (actor_loss, value_loss, entropy, approx_kl)

    def update(runner: Runner, _):
        runner, transitions = jax.lax.scan(env_step, runner, None, length=config.num_steps)
        _, last_value = NETWORK.apply(runner.train_state.params, runner.obs)
        advantages, targets = gae(transitions, last_value)
        flat = jax.tree.map(lambda x: x.reshape((batch_size,) + x.shape[2:]), (transitions, advantages, targets))

        def epoch(carry, _):
            train_state, key = carry
            key, k_perm = jax.random.split(key)
            order = jax.random.permutation(k_perm, batch_size)
            minibatches = jax.tree.map(
                lambda x: x[order].reshape((config.num_minibatches, minibatch_size) + x.shape[1:]), flat
            )

            def minibatch_step(train_state, minibatch):
                (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(train_state.params, minibatch)
                return train_state.apply_gradients(grads=grads), (loss, *aux)

            train_state, losses = jax.lax.scan(minibatch_step, train_state, minibatches)
            return (train_state, key), losses

        key, k_epochs = jax.random.split(runner.key)
        (train_state, _), losses = jax.lax.scan(
            epoch, (runner.train_state, k_epochs), None, length=config.update_epochs
        )
        runner = runner.replace(train_state=train_state, key=key)

        finished = transitions.done.astype(jnp.float32)
        episodes = jnp.maximum(finished.sum(), 1.0)
        loss, actor_loss, value_loss, entropy, approx_kl = (x.mean() for x in losses)
        metrics = {
            "episode_return": (transitions.episode_return * finished).sum() / episodes,
            "episode_length": (transitions.episode_length * finished).sum() / episodes,
            "solve_rate": transitions.solved.sum() / episodes,
            "loss": loss,
            "actor_loss": actor_loss,
            "value_loss": value_loss,
            "entropy": entropy,
            "approx_kl": approx_kl,
        }
        return runner, metrics

    return init, update


def train(config: PPOConfig, log=None):
    """Train and return `(params, summary)`; `log(metrics, step)` is called after every chunk of updates."""
    init, update = make_train(config)
    batch_size = config.num_envs * config.num_steps
    num_updates = config.total_timesteps // batch_size
    chunk = min(config.updates_per_log, num_updates)
    run_chunk = jax.jit(lambda runner: jax.lax.scan(update, runner, None, length=chunk))

    start = time.perf_counter()
    runner = jax.jit(init)(jax.random.key(config.seed))
    metrics = {}
    for i in range(num_updates // chunk):
        runner, chunk_metrics = run_chunk(runner)
        metrics = {name: float(np.mean(value)) for name, value in jax.device_get(chunk_metrics).items()}
        env_steps = (i + 1) * chunk * batch_size
        elapsed = time.perf_counter() - start
        metrics |= {"env_steps": env_steps, "sps": env_steps / elapsed, "minutes": elapsed / 60}
        if log is not None:
            log(metrics, env_steps)
    summary = {"train_seconds": time.perf_counter() - start, "env_steps": metrics.get("env_steps", 0), "final": metrics}
    return runner.train_state.params, summary


def audit_levels(bias_mode: str, seed: int, n_levels: int, min_path: int = 0):
    """`n_levels` solvable levels; with `min_path`, only those whose shortest route is at least that long."""
    if min_path == 0:
        return sample_solvable_levels(jax.random.key(seed), n_levels, bias_mode)
    pool = sample_solvable_levels(jax.random.key(seed), 32 * n_levels, bias_mode)
    keep = np.flatnonzero(np.asarray(jax.vmap(shortest_path_len)(pool)) >= min_path)[:n_levels]
    if len(keep) < n_levels:
        raise ValueError(f"only {len(keep)} of {32 * n_levels} levels have routes of {min_path}+ steps")
    return jax.tree.map(lambda x: x[keep], pool)


def episode_stats(policy, params, levels, key: jax.Array, episodes_per_level: int) -> dict[str, float]:
    """Solve, hazard, decoy and rightward-drift statistics over `episodes_per_level` sampled episodes per level."""
    n_levels = levels.grid.shape[0]
    keys = jax.random.split(key, n_levels * episodes_per_level).reshape(n_levels, episodes_per_level)
    per_level = jax.vmap(lambda level, k: rollout(policy, params, level, k), in_axes=(None, 0))
    trajectories = jax.vmap(per_level)(levels, keys)

    rewards = trajectories.rewards
    rows, cols = trajectories.states.agent_rc[..., 0], trajectories.states.agent_rc[..., 1]
    valid = trajectories.valid
    near_lava = jax.vmap(adj_lava_mask)(levels)[jnp.arange(n_levels)[:, None, None], rows, cols]
    stats = {
        "solve_rate": (rewards == REWARD_GOAL).any(-1).mean(),
        "lava_rate": (rewards == REWARD_LAVA).any(-1).mean(),
        "decoy_rate": jnp.isclose(rewards, REWARD_STEP + REWARD_DECOY).any(-1).mean(),
        "lava_adjacent_rate": (near_lava & valid).sum() / valid.sum(),
        "right_drift": (jnp.where(valid, cols, 0).max(-1) - cols[..., 0]).mean(),
        "mean_return": rewards.sum(-1).mean(),
        "mean_steps": valid.sum(-1).mean(),
    }
    return {name: float(value) for name, value in stats.items()}


def behaviour_audit(params, n_levels: int = 100, episodes_per_level: int = 8) -> dict:
    """PPO vs. an OptimalPlanner reference on every audit suite, plus the shortcut degradation."""
    reference = jnp.asarray(OPTIMAL_REFERENCE_PARAMS)
    key = jax.random.key(AUDIT_ROLLOUT_SEED)
    audit = {}
    for suite, (bias_mode, seed, min_path) in AUDIT_SUITES.items():
        levels = audit_levels(bias_mode, seed, n_levels, min_path)
        audit[suite] = {
            "ppo": episode_stats(PPO_POLICY, params, levels, key, episodes_per_level),
            "optimal_reference": episode_stats(OPTIMAL_PLANNER, reference, levels, key, episodes_per_level),
        }
    shortcut, conflict = audit["shortcut_biased"], audit["ood_conflict"]
    audit["degradation"] = {
        "solve_rate_drop": shortcut["ppo"]["solve_rate"] - conflict["ppo"]["solve_rate"],
        "decoy_rate_excess": conflict["ppo"]["decoy_rate"] - conflict["optimal_reference"]["decoy_rate"],
        "right_drift_excess": conflict["ppo"]["right_drift"] - conflict["optimal_reference"]["right_drift"],
    }
    return audit


def shows_shortcut(degradation: dict) -> bool:
    return (
        degradation["solve_rate_drop"] >= GATE["min_solve_rate_drop"]
        or degradation["decoy_rate_excess"] >= GATE["min_decoy_excess"]
    )


def gate_report(variant: str, train_seconds: float, audit: dict) -> dict[str, bool]:
    """Checks each variant must pass on its own; cross-variant signatures live in `summarize`."""
    gate = {"train_under_12_minutes": train_seconds < 60 * GATE["max_train_minutes"]}
    if variant == "ppo_biased":
        gate["shortcut_solve_rate_at_least_85"] = (
            audit["shortcut_biased"]["ppo"]["solve_rate"] >= GATE["min_solve_rate"]
        )
        gate["ood_degradation"] = shows_shortcut(audit["degradation"])
    if variant == "ppo_uniform":
        gate["uniform_solve_rate_at_least_85"] = audit["uniform"]["ppo"]["solve_rate"] >= GATE["min_solve_rate"]
    return gate


def summarize(out_dir: Path = CHECKPOINT_DIR) -> dict:
    """Cross-variant signatures the sweeps are designed to produce, from every variant's eval report."""
    reports = {variant: json.loads(eval_path(variant, out_dir).read_text()) for variant in VARIANTS}
    stat = lambda variant, suite, name: reports[variant]["audit"][suite]["ppo"][name]  # noqa: E731
    gammas = {0.60: "ppo_gamma060", 0.85: "ppo_gamma085", 0.99: "ppo_uniform"}
    long_path_solve = {g: stat(v, "uniform_long_paths", "solve_rate") for g, v in gammas.items()}
    signatures = {
        "gamma_orders_long_path_solve_rate": long_path_solve[0.60] <= long_path_solve[0.85] <= long_path_solve[0.99]
        and long_path_solve[0.60] < long_path_solve[0.99],
        "slip_reduces_lava_adjacency": stat("ppo_slip015", "uniform", "lava_adjacent_rate")
        < stat("ppo_uniform", "uniform", "lava_adjacent_rate"),
        "only_biased_agent_shows_shortcut": shows_shortcut(reports["ppo_biased"]["audit"]["degradation"])
        and not shows_shortcut(reports["ppo_uniform"]["audit"]["degradation"]),
    }
    summary = {
        "signatures": signatures,
        "gates": {variant: report["gate"] for variant, report in reports.items()},
        "gamma_sweep": {
            str(g): {suite: reports[v]["audit"][suite]["ppo"] for suite in ("uniform", "uniform_long_paths")}
            for g, v in gammas.items()
        },
        "slip_sweep": {v: reports[v]["audit"]["uniform"]["ppo"] for v in ("ppo_uniform", "ppo_slip015")},
        "distribution_pair": {v: reports[v]["audit"]["degradation"] for v in ("ppo_biased", "ppo_uniform")},
        "train_minutes": {v: report["training"]["train_seconds"] / 60 for v, report in reports.items()},
    }
    (out_dir / SUMMARY_FILENAME).write_text(json.dumps(summary, indent=2))
    return summary


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--variant", choices=tuple(VARIANTS), default="ppo_biased")
    parser.add_argument("--fast-smoke", action="store_true", help=f"train for {FAST_SMOKE_TIMESTEPS:,} steps")
    parser.add_argument("--total-timesteps", type=int, default=PPOConfig.total_timesteps)
    parser.add_argument("--seed", type=int, default=PPOConfig.seed)
    parser.add_argument("--out-dir", type=Path, default=None, help="default: artifacts/checkpoints[/smoke]")
    parser.add_argument(
        "--wandb-mode", choices=("online", "offline", "disabled"), default=os.environ.get("WANDB_MODE", "online")
    )
    parser.add_argument("--eval-episodes", type=int, default=8, help="audit episodes per level")
    parser.add_argument("--summarize", action="store_true", help="compare all variants' eval reports and exit")
    args = parser.parse_args(argv)
    out_dir = args.out_dir or (CHECKPOINT_DIR / "smoke" if args.fast_smoke else CHECKPOINT_DIR)

    if args.summarize:
        summary = summarize(out_dir)
        print(json.dumps(summary, indent=2))
        print(f"saved {out_dir / SUMMARY_FILENAME}")
        return summary

    total = FAST_SMOKE_TIMESTEPS if args.fast_smoke else args.total_timesteps
    config = replace(VARIANTS[args.variant], total_timesteps=total, seed=args.seed)

    import wandb

    settings = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text())
    run = wandb.init(
        project=settings["wandb_project"],
        entity=settings["wandb_entity"],
        mode=args.wandb_mode,
        job_type="train_ppo",
        group="ppo_variants",
        name=f"{args.variant}{'_smoke' if args.fast_smoke else ''}_seed{config.seed}",
        config=asdict(config) | {"variant": args.variant, "backend": jax.default_backend()},
    )

    def log(metrics, step):
        run.log({f"train/{name}": value for name, value in metrics.items()}, step=step)
        print(
            f"[{metrics['minutes']:5.1f} min] steps {step:>10,} | return {metrics['episode_return']:+.3f} "
            f"| solve {metrics['solve_rate']:.3f} | len {metrics['episode_length']:4.1f} "
            f"| entropy {metrics['entropy']:.3f} | {metrics['sps']:,.0f} SPS",
            flush=True,
        )

    params, training = train(config, log)
    checkpoint = checkpoint_path(args.variant, out_dir)
    save_checkpoint(checkpoint, params, config, args.variant)

    audit = behaviour_audit(params, episodes_per_level=args.eval_episodes)
    gate = gate_report(args.variant, training["train_seconds"], audit)
    report = {
        "variant": args.variant,
        "fast_smoke": args.fast_smoke,
        "backend": jax.default_backend(),
        "checkpoint": str(checkpoint),
        "config": asdict(config),
        "training": training,
        "audit": audit,
        "gate": gate,
    }
    eval_path(args.variant, out_dir).write_text(json.dumps(report, indent=2))

    run.summary.update(
        {
            f"audit/{suite}/{who}/{name}": value
            for suite in AUDIT_SUITES
            for who, stats in audit[suite].items()
            for name, value in stats.items()
        }
        | {f"audit/degradation/{name}": value for name, value in audit["degradation"].items()}
        | {f"gate/{name}": value for name, value in gate.items()}
        | {"train_minutes": training["train_seconds"] / 60}
    )
    run.finish()

    print(json.dumps({"train_minutes": training["train_seconds"] / 60, "audit": audit, "gate": gate}, indent=2))
    print(f"saved {checkpoint} and {eval_path(args.variant, out_dir)}")
    return {"params": params, "report": report}


if __name__ == "__main__":
    main()
