"""Loading the closed-world sweep and the M-open runs, and rebuilding what they did not store.

Runs store levels, actions and positions but not full environment states or posterior
particles. The environment is deterministic at evaluation time (`slip_prob = 0`), so replaying
the recorded actions rebuilds every state exactly, and refitting a round's posterior with the
run's own keys rebuilds its particles.
"""

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.design.accel_search import ACCELConfig
from src.env.minigrid_env import Level, MiniGridEnv
from src.experiments.run_closed_world import RUNS_DIR, RunConfig, run_name
from src.inference.smc import ModelPosterior, SMCConfig, compute_model_posterior, make_dataset
from src.models.policy import Trajectory
from src.models.symbolic_pool import POOL

REPO_ROOT = Path(__file__).resolve().parents[2]
MOPEN_DIR = REPO_ROOT / "artifacts" / "mopen"
_ENV = MiniGridEnv()


def run_config(record: dict) -> RunConfig:
    """The `RunConfig` a run was made with, from its JSON record."""
    config = dict(record["config"])
    accel = dict(config.pop("accel"))
    accel["path_bucket_edges"] = tuple(accel["path_bucket_edges"])
    return RunConfig(**config | {"smc": SMCConfig(**config["smc"]), "accel": ACCELConfig(**accel)})


@jax.jit
def replay(level: Level, actions: jax.Array, valid: jax.Array) -> Trajectory:
    """The trajectory of `actions` on `level` in the deterministic environment."""
    _, state = _ENV.reset_to_level(level)

    def step(state, action):
        _, next_state, reward, _, _ = _ENV.step_env(jax.random.key(0), state, action, _ENV.default_params)
        return next_state, (state, reward)

    _, (states, rewards) = jax.lax.scan(step, state, actions)
    return Trajectory(states=states, actions=actions, rewards=jnp.where(valid, rewards, 0.0), valid=valid)


@dataclass(frozen=True)
class Run:
    """One closed-world run: its JSON record and NPZ arrays."""

    record: dict
    arrays: dict

    @property
    def name(self) -> str:
        return run_name(self.record["target"], self.record["method"], self.record["seed"])

    @property
    def config(self) -> RunConfig:
        return run_config(self.record)

    @property
    def levels(self) -> list[Level]:
        return [
            Level(grid=jnp.asarray(g), start_rc=jnp.asarray(s))
            for g, s in zip(self.arrays["grid"], self.arrays["start_rc"])
        ]

    @cached_property
    def trajectories(self) -> list[Trajectory]:
        return [
            replay(level, jnp.asarray(a), jnp.asarray(v))
            for level, a, v in zip(self.levels, self.arrays["actions"], self.arrays["valid"])
        ]

    def refit_posterior(self, round_: int, pool=POOL) -> ModelPosterior:
        """The posterior of round `round_` (fit on the passive levels plus `round_` designed ones)."""
        config = self.config
        seed_key = jax.random.key(self.record["seed"])
        dataset = make_dataset(
            self.trajectories[: config.passive_levels + round_], config.passive_levels + config.budget
        )
        return compute_model_posterior(
            pool, dataset, jax.random.fold_in(jax.random.fold_in(seed_key, 3), round_), config.smc
        )


def load_run(target: str, method: str, seed: int, runs_dir: Path = RUNS_DIR) -> Run:
    stem = runs_dir / run_name(target, method, seed)
    with np.load(stem.with_suffix(".npz")) as arrays:
        return Run(json.loads(stem.with_suffix(".json").read_text()), {k: arrays[k] for k in arrays.files})


def load_records(runs_dir: Path = RUNS_DIR) -> list[dict]:
    """Every closed-world JSON record in `runs_dir`."""
    return [json.loads(path.read_text()) for path in sorted(runs_dir.glob("*_seed*.json"))]


def load_mopen(mopen_dir: Path = MOPEN_DIR) -> list[dict]:
    """Every M-open JSON record in `mopen_dir`."""
    return [json.loads(path.read_text()) for path in sorted(mopen_dir.glob("*_seed*.json"))]
