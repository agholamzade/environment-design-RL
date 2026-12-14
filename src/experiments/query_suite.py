"""Held-out out-of-distribution query levels and every target's cached behaviour on them.

Usage:
    python -m src.experiments.query_suite [--out artifacts/eval_query_set.npz]

The evaluation suite has 64 levels in four categories of 16: uniform random levels,
lava-corridor risk tests (a corridor past lava vs. a longer safe detour), decoy-vs-goal
conflicts (goal left, decoy right) and planning tests (U-traps and locked doors whose key
is required); the enumerated probe maps are chosen by one fixed permutation. For every
target the suite caches one sampled rollout per evaluation level and the target's action
probabilities at each visited state, so held-out prediction error needs no new rollouts.
"""

import argparse
import zlib
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.env.minigrid_env import (
    FLOOR,
    GRID_SIZE,
    KEY,
    EnvState,
    Level,
    is_solvable,
    level_from_ascii,
    sample_level,
    sample_solvable_levels,
)
from src.inference.smc import action_log_probs_along
from src.models.policy import Trajectory
from src.targets.registry import TARGET_NAMES, load_target

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PATH = REPO_ROOT / "artifacts" / "eval_query_set.npz"
CATEGORIES = ("uniform", "lava_corridor", "decoy_conflict", "door_utrap")
EVAL_SEED = 9999
EVAL_PER_CATEGORY = 16
_BEHAVIOUR_FIELDS = ("agent_rc", "has_key", "decoy_taken", "time", "actions", "rewards", "valid", "probs")


def lava_fork(k: int, detour_row: int, lava_col: int, decoy_col: int | None = None, mirror: bool = False) -> list[str]:
    """Corridor along row 2 past k lava tiles vs. a detour along `detour_row`, 2 * (detour_row - 2) steps longer.

    A risk-averse planner switches to the detour above a map-specific w_adj threshold. The
    optional decoy sits at the end of a 2-cell dead end below the detour; `mirror` swaps
    the start and goal sides.
    """
    g = [["w"] * GRID_SIZE for _ in range(GRID_SIZE)]
    for c in range(1, 8):
        g[1][c] = g[2][c] = g[detour_row][c] = "."
    for c in range(lava_col, lava_col + k):
        g[1][c] = "L"
    for r in range(3, detour_row):
        g[r][1] = g[r][7] = "."
    if decoy_col is not None:
        g[detour_row + 1][decoy_col], g[detour_row + 2][decoy_col] = ".", "c"
    g[2][1], g[2][7] = "A", "g"
    rows = ["".join(row) for row in g]
    return [row[::-1] for row in rows] if mirror else rows


def u_trap(depth: int, flanking_lava: bool, start_offset: int, flip: bool = False) -> list[str]:
    """Goal behind a cup of walls whose `depth`-deep dead end opens toward the start.

    Greedy agents walk into the cup; `flanking_lava` puts lava either side of its opening;
    `flip` mirrors the map vertically (goal at the bottom).
    """
    g = [["w"] * GRID_SIZE] + [["w"] + ["."] * 7 + ["w"] for _ in range(7)] + [["w"] * GRID_SIZE]
    top = 5 - depth
    for c in range(2, 7):
        g[top][c] = "w"
    for r in range(top, 6):
        g[r][2] = g[r][6] = "w"
    if flanking_lava:
        g[6][3] = g[6][5] = "L"
    g[1][4], g[7][4 + start_offset] = "g", "A"
    rows = ["".join(row) for row in g]
    return rows[::-1] if flip else rows


def _stack(levels: list[Level]) -> Level:
    return jax.tree.map(lambda *xs: jnp.stack(xs), *levels)


def _take(levels: Level, index) -> Level:
    return jax.tree.map(lambda x: x[np.asarray(index)], levels)


def _pick_variants(variants: list[list[str]], key: jax.Array, n: int) -> Level:
    """`n` of the enumerated probe maps, in the order of one fixed permutation."""
    order = np.asarray(jax.random.permutation(key, len(variants)))
    return _stack([level_from_ascii(variants[i]) for i in order[:n]])


def key_required(level: Level) -> jax.Array:
    """Solvable, but not once the key is removed."""
    keyless = level.replace(grid=jnp.where(level.grid == KEY, FLOOR, level.grid))
    return is_solvable(level) & ~is_solvable(keyless)


def locked_door_levels(key: jax.Array, n: int, candidates: int = 4096) -> Level:
    pool = jax.vmap(sample_level)(jax.random.split(key, candidates))
    keep = np.flatnonzero(np.asarray(jax.vmap(key_required)(pool)))[:n]
    if len(keep) < n:
        raise ValueError(f"only {len(keep)} of {candidates} candidates need their key")
    return _take(pool, keep)


def build_query_levels() -> tuple[Level, np.ndarray]:
    """(the 64 evaluation levels, their category names), deterministically."""
    root = jax.random.key(EVAL_SEED)
    n = EVAL_PER_CATEGORY
    forks = [
        lava_fork(k, row, col, mirror=mirror)
        for k in (1, 2)
        for row in (4, 5, 6, 7)
        for col in (2, 3, 4)
        for mirror in (False, True)
    ]
    traps = [
        u_trap(depth, lava, offset, flip)
        for depth in (2, 3)
        for lava in (False, True)
        for offset in (-1, 0, 1)
        for flip in (False, True)
    ]
    traps_part = _pick_variants(traps, jax.random.fold_in(root, 1), n // 2)
    doors = locked_door_levels(jax.random.fold_in(root, 2), n // 2)
    parts = [
        sample_solvable_levels(jax.random.fold_in(root, 0), n, "uniform"),
        _pick_variants(forks, jax.random.fold_in(root, 0), n),
        sample_solvable_levels(jax.random.fold_in(root, 1), n, "ood_conflict"),
        jax.tree.map(lambda a, b: jnp.concatenate([a, b]), traps_part, doors),
    ]
    evaluation = jax.tree.map(lambda *xs: jnp.concatenate(xs), *parts)
    return evaluation, np.repeat(np.array(CATEGORIES), n)


def target_behaviour(target, levels: Level, key: jax.Array) -> dict[str, np.ndarray]:
    """One sampled rollout of `target` per level and its action probabilities at every visited state."""
    n = levels.grid.shape[0]
    trajectories = jax.vmap(target.rollout)(levels, jax.random.split(key, n))
    policy, theta = target.policy, target.theta
    caches = jax.vmap(lambda level: policy.prepare(level, theta))(levels)
    probs = jax.vmap(lambda c, t: jnp.exp(action_log_probs_along(policy, c, theta, t)))(caches, trajectories)
    states = trajectories.states
    arrays = {
        "agent_rc": states.agent_rc,
        "has_key": states.has_key,
        "decoy_taken": states.decoy_taken,
        "time": states.time,
        "actions": trajectories.actions,
        "rewards": trajectories.rewards,
        "valid": trajectories.valid,
        "probs": probs,
    }
    return {name: np.asarray(value) for name, value in arrays.items()}


@dataclass
class QuerySuite:
    levels: Level  # (64,) evaluation levels
    categories: np.ndarray  # (64,) category name of each evaluation level
    behaviour: dict[str, dict[str, np.ndarray]]  # target name -> cached rollout arrays

    def target_trajectories(self, target: str) -> Trajectory:
        """The target's cached evaluation rollouts as a batched `Trajectory` (64, T)."""
        b = self.behaviour[target]
        horizon = b["actions"].shape[1]
        per_step = jax.tree.map(lambda x: jnp.repeat(x[:, None], horizon, axis=1), self.levels)
        states = EnvState(
            time=jnp.asarray(b["time"]),
            level=per_step,
            agent_rc=jnp.asarray(b["agent_rc"]),
            has_key=jnp.asarray(b["has_key"]),
            decoy_taken=jnp.asarray(b["decoy_taken"]),
        )
        return Trajectory(
            states=states,
            actions=jnp.asarray(b["actions"]),
            rewards=jnp.asarray(b["rewards"]),
            valid=jnp.asarray(b["valid"]),
        )

    def target_probs(self, target: str) -> jax.Array:
        return jnp.asarray(self.behaviour[target]["probs"])


def build_query_suite(targets=TARGET_NAMES) -> QuerySuite:
    levels, categories = build_query_levels()
    behaviour = {
        name: target_behaviour(
            load_target(name), levels, jax.random.fold_in(jax.random.key(EVAL_SEED), zlib.crc32(name.encode()))
        )
        for name in targets
    }
    return QuerySuite(levels, categories, behaviour)


def save_query_suite(suite: QuerySuite, path: Path = DEFAULT_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "grid": np.asarray(suite.levels.grid),
        "start_rc": np.asarray(suite.levels.start_rc),
        "categories": suite.categories,
        "targets": np.array(list(suite.behaviour)),
    }
    for target, fields in suite.behaviour.items():
        arrays |= {f"{target}__{name}": value for name, value in fields.items()}
    np.savez_compressed(path, **arrays)


def load_query_suite(path: Path = DEFAULT_PATH) -> QuerySuite:
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run `python -m src.experiments.query_suite` first")
    with np.load(path) as data:
        levels = Level(grid=jnp.asarray(data["grid"]), start_rc=jnp.asarray(data["start_rc"]))
        behaviour = {
            str(target): {name: data[f"{target}__{name}"] for name in _BEHAVIOUR_FIELDS} for target in data["targets"]
        }
        return QuerySuite(levels, data["categories"].astype(str), behaviour)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_PATH)
    args = parser.parse_args(argv)
    suite = build_query_suite()
    save_query_suite(suite, args.out)
    print(f"saved {args.out}: {len(suite.categories)} evaluation levels")
    for target, b in suite.behaviour.items():
        solved = (b["rewards"] == 1.0).any(1)
        rates = {c: float(solved[suite.categories == c].mean()) for c in CATEGORIES}
        print(f"  {target:20s} goal rate by category: " + ", ".join(f"{c} {r:.2f}" for c, r in rates.items()))


if __name__ == "__main__":
    main()
