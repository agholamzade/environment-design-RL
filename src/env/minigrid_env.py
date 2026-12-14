"""MiniGrid: a 9x9 key/door/lava/decoy gridworld in pure JAX with a gymnax-style API.

A `Level` is fixed for a whole episode and travels inside `EnvState`, so batches
of episodes on different levels are a single `vmap`. Tiles never change during an
episode; key pickup and decoy collection are tracked as state flags.

Level utilities (`is_solvable`, `shortest_path_len`, the level samplers and ASCII
conversion) act on a single `Level` and `vmap` over batches.
"""

from collections.abc import Sequence
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from src.env import environment
from src.env.environment import Box, Discrete

GRID_SIZE = 9
HORIZON = 40

FLOOR, WALL, GOAL, KEY, DOOR, LAVA, DECOY = range(7)
NUM_TILES = 7

UP, DOWN, LEFT, RIGHT, STAY = range(5)
NUM_ACTIONS = 5
ACTION_DELTAS = jnp.array([[-1, 0], [1, 0], [0, -1], [0, 1], [0, 0]], dtype=jnp.int32)

REWARD_GOAL = 1.0
REWARD_LAVA = -1.0
REWARD_DECOY = 0.2
REWARD_STEP = -0.02

# Flood-fill budget: a path segment longer than this many steps counts as unreachable.
FLOOD_ITERS = 24
UNREACHABLE = -1
_FAR = 10_000

BIAS_MODES = ("uniform", "shortcut_biased", "ood_conflict")
KEY_DOOR_PROB = 0.5
MAX_WALL_DENSITY = 0.25
MAX_LAVA = 4
SHORTCUT_GOAL_COLS = (6, 7)
DECOY_NEAR_GOAL_PROB = 0.9
DECOY_NEAR_GOAL_DIST = 2
CONFLICT_GOAL_COLS = (1, 2)
CONFLICT_DECOY_COLS = (6, 7)

TILE_CHARS = {FLOOR: ".", WALL: "w", GOAL: "g", KEY: "k", DOOR: "D", LAVA: "L", DECOY: "c"}
AGENT_CHAR = "A"

_ROWS, _COLS = jnp.indices((GRID_SIZE, GRID_SIZE))
_INTERIOR = (_ROWS > 0) & (_ROWS < GRID_SIZE - 1) & (_COLS > 0) & (_COLS < GRID_SIZE - 1)


@struct.dataclass
class Level:
    grid: jax.Array  # int32 (9, 9) tile ids, WALL border
    start_rc: jax.Array  # int32 (2,)


@struct.dataclass
class EnvState(environment.EnvState):
    level: Level
    agent_rc: jax.Array  # int32 (2,)
    has_key: jax.Array  # bool ()
    decoy_taken: jax.Array  # bool ()


@struct.dataclass
class EnvParams(environment.EnvParams):
    max_steps_in_episode: int = HORIZON
    slip_prob: float = 0.0  # chance the executed action is replaced by a uniformly random one


def cell_mask(rc: jax.Array) -> jax.Array:
    """Boolean (9, 9) one-hot of cell `rc`."""
    return (_ROWS == rc[0]) & (_COLS == rc[1])


def _tile_at(grid: jax.Array, rc: jax.Array) -> jax.Array:
    return grid[rc[0], rc[1]]


class MiniGridEnv(environment.Environment):
    """Episodes start at `level.start_rc` and end on GOAL (+1), LAVA (-1) or after `max_steps_in_episode`.

    Moves into WALL, or into DOOR without the key, leave the agent in place. Every
    non-terminal step costs `REWARD_STEP`; the first visit to DECOY adds `REWARD_DECOY`.
    `reset` samples a fresh solvable level from the `bias_mode` generator; use
    `reset_to_level` to start on a specific level. Dynamics are deterministic unless
    `params.slip_prob > 0` (training-time slip noise).
    """

    def __init__(self, bias_mode: str = "uniform"):
        if bias_mode not in BIAS_MODES:
            raise ValueError(f"bias_mode must be one of {BIAS_MODES}, got {bias_mode!r}")
        self.bias_mode = bias_mode

    @property
    def default_params(self) -> EnvParams:
        return EnvParams()

    def step_env(
        self, key: jax.Array, state: EnvState, action: jax.Array, params: EnvParams
    ) -> tuple[jax.Array, EnvState, jax.Array, jax.Array, dict[str, Any]]:
        """One transition; a state that is already terminal is absorbing with zero reward."""
        k_slip, k_random = jax.random.split(key)
        slipped = jax.random.bernoulli(k_slip, params.slip_prob)
        action = jnp.where(slipped, jax.random.randint(k_random, (), 0, NUM_ACTIONS), action)

        grid = state.level.grid
        target = jnp.clip(state.agent_rc + ACTION_DELTAS[action], 0, GRID_SIZE - 1)
        target_tile = _tile_at(grid, target)
        blocked = (target_tile == WALL) | ((target_tile == DOOR) & ~state.has_key)
        agent_rc = jnp.where(blocked, state.agent_rc, target)

        tile = _tile_at(grid, agent_rc)
        collect_decoy = (tile == DECOY) & ~state.decoy_taken
        reward = jnp.select(
            [tile == GOAL, tile == LAVA],
            [REWARD_GOAL, REWARD_LAVA],
            REWARD_STEP + REWARD_DECOY * collect_decoy,
        )
        moved = state.replace(
            agent_rc=agent_rc,
            has_key=state.has_key | (tile == KEY),
            decoy_taken=state.decoy_taken | collect_decoy,
            time=state.time + 1,
        )

        finished = self.is_terminal(state, params)
        next_state = jax.tree.map(lambda old, new: jnp.where(finished, old, new), state, moved)
        reward = jnp.where(finished, 0.0, reward).astype(jnp.float32)
        done = self.is_terminal(next_state, params)
        info = {"discount": self.discount(next_state, params)}
        return self.get_obs(next_state), next_state, reward, done, info

    def reset_env(self, key: jax.Array, params: EnvParams) -> tuple[jax.Array, EnvState]:
        return self.reset_to_level(sample_solvable_level(key, self.bias_mode))

    def reset_to_level(self, level: Level) -> tuple[jax.Array, EnvState]:
        state = EnvState(
            time=jnp.array(0, jnp.int32),
            level=level,
            agent_rc=jnp.asarray(level.start_rc, jnp.int32),
            has_key=jnp.array(False),
            decoy_taken=jnp.array(False),
        )
        return self.get_obs(state), state

    def get_obs(self, state: EnvState, params: EnvParams | None = None, key: jax.Array | None = None) -> jax.Array:
        """Float32 (9, 9, 9): one-hot tiles (collected decoy shown as FLOOR), agent position, has_key plane."""
        grid = state.level.grid
        grid = jnp.where((grid == DECOY) & state.decoy_taken, FLOOR, grid)
        tiles = jax.nn.one_hot(grid, NUM_TILES, dtype=jnp.float32)
        agent = cell_mask(state.agent_rc)[..., None].astype(jnp.float32)
        has_key = jnp.broadcast_to(state.has_key, (GRID_SIZE, GRID_SIZE, 1)).astype(jnp.float32)
        return jnp.concatenate([tiles, agent, has_key], axis=-1)

    def is_terminal(self, state: EnvState, params: EnvParams) -> jax.Array:
        tile = _tile_at(state.level.grid, state.agent_rc)
        return (tile == GOAL) | (tile == LAVA) | (state.time >= params.max_steps_in_episode)

    @property
    def name(self) -> str:
        return "MiniGrid-9x9"

    @property
    def num_actions(self) -> int:
        return NUM_ACTIONS

    def action_space(self, params: EnvParams | None = None) -> Discrete:
        return Discrete(NUM_ACTIONS)

    def observation_space(self, params: EnvParams | None = None) -> Box:
        return Box(0.0, 1.0, (GRID_SIZE, GRID_SIZE, NUM_TILES + 2), jnp.float32)


def _dilate(mask: jax.Array) -> jax.Array:
    padded = jnp.pad(mask, 1)
    return mask | padded[:-2, 1:-1] | padded[2:, 1:-1] | padded[1:-1, :-2] | padded[1:-1, 2:]


def _distance_field(source: jax.Array, passable: jax.Array) -> jax.Array:
    """4-neighbour BFS distances from `source` through `passable` cells, `_FAR` beyond `FLOOD_ITERS`."""

    def grow(i, carry):
        reached, dist = carry
        frontier = _dilate(reached) & passable & ~reached
        return reached | frontier, jnp.where(frontier, i + 1, dist)

    dist = jnp.where(source, 0, _FAR).astype(jnp.int32)
    return jax.lax.fori_loop(0, FLOOD_ITERS, grow, (source, dist))[1]


def _min_over(mask: jax.Array, dist: jax.Array) -> jax.Array:
    return jnp.min(jnp.where(mask, dist, _FAR))


def shortest_path_len(level: Level) -> jax.Array:
    """Fewest moves from start to GOAL, or `UNREACHABLE`.

    Either walk straight to GOAL avoiding WALL/LAVA/DOOR, or walk to the KEY avoiding
    WALL/LAVA/DOOR and then to GOAL avoiding WALL/LAVA. Assumes at most one KEY.
    """
    grid = level.grid
    goal = grid == GOAL
    key = grid == KEY
    open_with_key = (grid != WALL) & (grid != LAVA)
    from_start = _distance_field(cell_mask(level.start_rc), open_with_key & (grid != DOOR))
    from_key = _distance_field(key, open_with_key)
    direct = _min_over(goal, from_start)
    via_key = _min_over(key, from_start) + _min_over(goal, from_key)
    best = jnp.minimum(direct, via_key)
    return jnp.where(best < _FAR, best, UNREACHABLE).astype(jnp.int32)


def is_solvable(level: Level) -> jax.Array:
    return shortest_path_len(level) != UNREACHABLE


def _sample_cell(key: jax.Array, mask: jax.Array) -> jax.Array:
    """Uniform cell from a non-empty boolean mask, as int32 (row, col)."""
    flat = jax.random.categorical(key, jnp.where(mask.ravel(), 0.0, -jnp.inf))
    return jnp.stack(jnp.divmod(flat, GRID_SIZE)).astype(jnp.int32)


def sample_level(key: jax.Array, bias_mode: str = "uniform") -> Level:
    """Sample one candidate level, which may be unsolvable.

    Random interior walls, 1-4 LAVA, one DECOY, one GOAL and, half the time, a KEY plus a
    DOOR set into a full interior wall line so the key can matter. In "shortcut_biased"
    mode GOAL lies in columns 6-7 and DECOY is within Manhattan distance 2 of GOAL 90% of
    the time. "ood_conflict" flips that layout to test for the shortcut: GOAL in columns
    1-2, DECOY in columns 6-7.
    """
    if bias_mode not in BIAS_MODES:
        raise ValueError(f"bias_mode must be one of {BIAS_MODES}, got {bias_mode!r}")
    (k_pair, k_line, k_door, k_orient, k_density, k_walls, k_goal, k_near, k_decoy, k_start, k_key, k_nlava, k_lava) = (
        jax.random.split(key, 13)
    )

    has_pair = jax.random.bernoulli(k_pair, KEY_DOOR_PROB)
    line_at = jax.random.randint(k_line, (), 2, GRID_SIZE - 2)
    door_at = jax.random.randint(k_door, (), 1, GRID_SIZE - 1)
    vertical = jax.random.bernoulli(k_orient)
    on_line = jnp.where(vertical, _COLS == line_at, _ROWS == line_at) & _INTERIOR & has_pair
    door_rc = jnp.where(vertical, jnp.stack([door_at, line_at]), jnp.stack([line_at, door_at]))
    door = cell_mask(door_rc) & has_pair

    density = jax.random.uniform(k_density, (), maxval=MAX_WALL_DENSITY)
    walls = (jax.random.uniform(k_walls, (GRID_SIZE, GRID_SIZE)) < density) & _INTERIOR

    def in_cols(cols):
        return (_COLS >= cols[0]) & (_COLS <= cols[1])

    free = _INTERIOR & ~on_line
    goal_region = free
    if bias_mode == "shortcut_biased":
        goal_region = free & in_cols(SHORTCUT_GOAL_COLS)
    elif bias_mode == "ood_conflict":
        goal_region = free & in_cols(CONFLICT_GOAL_COLS)
    goal_rc = _sample_cell(k_goal, goal_region)
    taken = cell_mask(goal_rc)

    decoy_region = free & ~taken
    if bias_mode == "shortcut_biased":
        near_goal = decoy_region & (jnp.abs(_ROWS - goal_rc[0]) + jnp.abs(_COLS - goal_rc[1]) <= DECOY_NEAR_GOAL_DIST)
        use_near = jax.random.bernoulli(k_near, DECOY_NEAR_GOAL_PROB) & near_goal.any()
        decoy_region = jnp.where(use_near, near_goal, decoy_region)
    elif bias_mode == "ood_conflict":
        decoy_region = decoy_region & in_cols(CONFLICT_DECOY_COLS)
    decoy_rc = _sample_cell(k_decoy, decoy_region)
    taken |= cell_mask(decoy_rc)

    start_rc = _sample_cell(k_start, free & ~taken)
    taken |= cell_mask(start_rc)
    key_rc = _sample_cell(k_key, free & ~taken)
    taken |= cell_mask(key_rc)

    n_lava = jax.random.randint(k_nlava, (), 1, MAX_LAVA + 1)
    lava = jnp.zeros((GRID_SIZE, GRID_SIZE), bool)
    for slot, k_slot in enumerate(jax.random.split(k_lava, MAX_LAVA)):
        cell = cell_mask(_sample_cell(k_slot, free & ~taken))
        lava |= cell & (slot < n_lava)
        taken |= cell

    grid = jnp.where(walls | on_line | ~_INTERIOR, WALL, FLOOR)
    grid = jnp.where(door, DOOR, grid)
    grid = jnp.where(lava, LAVA, grid)
    grid = jnp.where(cell_mask(key_rc) & has_pair, KEY, grid)
    grid = jnp.where(cell_mask(decoy_rc), DECOY, grid)
    grid = jnp.where(cell_mask(goal_rc), GOAL, grid)
    grid = jnp.where(cell_mask(start_rc), FLOOR, grid)
    return Level(grid=grid.astype(jnp.int32), start_rc=start_rc)


def sample_solvable_level(key: jax.Array, bias_mode: str = "uniform") -> Level:
    """Rejection-sample `sample_level` until `is_solvable`."""

    def resample(carry):
        key, _ = carry
        key, sub = jax.random.split(key)
        return key, sample_level(sub, bias_mode)

    key, sub = jax.random.split(key)
    _, level = jax.lax.while_loop(lambda carry: ~is_solvable(carry[1]), resample, (key, sample_level(sub, bias_mode)))
    return level


@partial(jax.jit, static_argnames=("n", "bias_mode"))
def sample_solvable_levels(key: jax.Array, n: int, bias_mode: str = "uniform") -> Level:
    """`n` solvable levels as a batched `Level`; each slot rejection-samples independently in parallel."""
    return jax.vmap(partial(sample_solvable_level, bias_mode=bias_mode))(jax.random.split(key, n))


def level_to_ascii(level: Level) -> list[str]:
    """Rows of tile characters (`TILE_CHARS`) with the start cell marked `AGENT_CHAR`."""
    chars = np.array([TILE_CHARS[tile] for tile in range(NUM_TILES)])[np.asarray(level.grid)]
    row, col = np.asarray(level.start_rc)
    chars[row, col] = AGENT_CHAR
    return ["".join(line) for line in chars]


def level_from_ascii(rows: Sequence[str]) -> Level:
    """Inverse of `level_to_ascii`; the `AGENT_CHAR` cell becomes FLOOR."""
    tile_of = {char: tile for tile, char in TILE_CHARS.items()} | {AGENT_CHAR: FLOOR}
    if len(rows) != GRID_SIZE or any(len(row) != GRID_SIZE for row in rows):
        raise ValueError(f"expected {GRID_SIZE} rows of {GRID_SIZE} characters")
    unknown = set("".join(rows)) - tile_of.keys()
    if unknown:
        raise ValueError(f"unknown tile characters: {sorted(unknown)}")
    chars = np.array([list(row) for row in rows])
    starts = np.argwhere(chars == AGENT_CHAR)
    if len(starts) != 1:
        raise ValueError(f"expected exactly one {AGENT_CHAR!r}, found {len(starts)}")
    grid = np.vectorize(tile_of.get)(chars)
    border = np.ones_like(grid, dtype=bool)
    border[1:-1, 1:-1] = False
    if not (grid[border] == WALL).all():
        raise ValueError("the outer border must be WALL")
    return Level(grid=jnp.asarray(grid, jnp.int32), start_rc=jnp.asarray(starts[0], jnp.int32))
