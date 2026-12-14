"""Planning primitives shared by the symbolic policy families.

`solve_vi` runs value iteration on the exact MiniGrid MDP of one level. A state is
(has_key, decoy_taken, row, col): tracking `decoy_taken` keeps the decoy a one-time
reward, as in the environment, so no planner can farm it. Transitions follow
`MiniGridEnv.step_env`; optional terms reshape the planner's reward. All functions
take a single level and are jit/vmap compatible.
"""

import jax
import jax.numpy as jnp

from src.env.minigrid_env import (
    ACTION_DELTAS,
    DECOY,
    DOOR,
    GOAL,
    GRID_SIZE,
    KEY,
    LAVA,
    REWARD_DECOY,
    REWARD_GOAL,
    REWARD_LAVA,
    REWARD_STEP,
    WALL,
    Level,
)

DEFAULT_GAMMA = 0.95
STEP_COST = -REWARD_STEP
# Q-table axes: (action, has_key, decoy_taken, row, col).
Q_SHAPE = (len(ACTION_DELTAS), 2, 2, GRID_SIZE, GRID_SIZE)

_ROWS, _COLS = jnp.indices((GRID_SIZE, GRID_SIZE))
_HERE = jnp.stack([_ROWS, _COLS], axis=-1)


def manhattan_dist(a: jax.Array, b: jax.Array) -> jax.Array:
    """L1 distance between (..., 2) row/col arrays (broadcasting)."""
    return jnp.abs(a[..., 0] - b[..., 0]) + jnp.abs(a[..., 1] - b[..., 1])


def tile_position(grid: jax.Array, tile: int) -> tuple[jax.Array, jax.Array]:
    """(row, col) of the first `tile` in row-major order and whether the tile exists."""
    mask = grid == tile
    flat = jnp.argmax(mask.ravel())
    return jnp.stack(jnp.divmod(flat, GRID_SIZE)).astype(jnp.int32), mask.any()


def manhattan_route(level: Level) -> jax.Array:
    """Int (2, 9, 9): Manhattan length of the remaining route per has_key layer.

    Without the key the route goes to the KEY first (when the level has one) and then to GOAL.
    Walls, doors and lava are ignored.
    """
    goal, _ = tile_position(level.grid, GOAL)
    key, key_exists = tile_position(level.grid, KEY)
    to_goal = manhattan_dist(_HERE, goal)
    via_key = manhattan_dist(_HERE, key) + manhattan_dist(key, goal)
    return jnp.stack([jnp.where(key_exists, via_key, to_goal), to_goal]).astype(jnp.int32)


def adj_lava_mask(level: Level) -> jax.Array:
    """Bool (9, 9): non-lava cells orthogonally adjacent to LAVA."""
    lava = level.grid == LAVA
    padded = jnp.pad(lava, 1)
    near = padded[:-2, 1:-1] | padded[2:, 1:-1] | padded[1:-1, :-2] | padded[1:-1, 2:]
    return near & ~lava


def _transitions(level: Level):
    """Deterministic successor of every (action, has_key, decoy_taken, row, col), each broadcast to `Q_SHAPE`."""
    grid = level.grid
    deltas = ACTION_DELTAS[:, :, None, None, None, None]
    target_r = jnp.clip(_ROWS + deltas[:, 0], 0, GRID_SIZE - 1)
    target_c = jnp.clip(_COLS + deltas[:, 1], 0, GRID_SIZE - 1)
    target_tile = grid[target_r, target_c]
    has_key = jnp.array([False, True])[None, :, None, None, None]
    taken = jnp.array([False, True])[None, None, :, None, None]

    blocked = (target_tile == WALL) | ((target_tile == DOOR) & ~has_key)
    next_r = jnp.where(blocked, _ROWS, target_r)
    next_c = jnp.where(blocked, _COLS, target_c)
    tile = grid[next_r, next_c]
    collect = (tile == DECOY) & ~taken
    return {
        name: jnp.broadcast_to(value, Q_SHAPE)
        for name, value in {
            "has_key": has_key | (tile == KEY),
            "taken": taken | (tile == DECOY),
            "row": next_r,
            "col": next_c,
            "tile": tile,
            "collect": collect,
            "shift": next_c - _COLS,
        }.items()
    }


def manhattan_value(level: Level, gamma: jax.Array) -> jax.Array:
    """Float (2, 2, 9, 9) leaf values: the return of walking the Manhattan route straight to GOAL."""
    steps = jnp.maximum(manhattan_route(level), 1).astype(jnp.float32)
    value = REWARD_STEP * (1 - gamma ** (steps - 1)) / (1 - gamma) + gamma ** (steps - 1) * REWARD_GOAL
    return jnp.broadcast_to(value[:, None], Q_SHAPE[1:])


def solve_vi(
    level: Level,
    gamma: jax.Array,
    n_iters: int,
    r_decoy: jax.Array = REWARD_DECOY,
    w_adj: jax.Array = 0.0,
    w_right: jax.Array = 0.0,
    manhattan_init: bool = False,
) -> jax.Array:
    """Float `Q_SHAPE` Q-values after `n_iters` Bellman backups (`n_iters=1` is one-step lookahead).

    The reward is the environment's, except that collecting the DECOY pays `r_decoy` instead
    of 0.2, entering a lava-adjacent cell costs `w_adj`, and each column moved right (left)
    earns (loses) `w_right / 6`, so that ending in the rightmost column is worth `w_right`
    more than the leftmost. Values start at 0, or at `manhattan_value` when `manhattan_init`
    (depth-limited lookahead with a Manhattan leaf heuristic).
    """
    nxt = _transitions(level)
    tile = nxt["tile"]
    reward = jnp.select(
        [tile == GOAL, tile == LAVA],
        [REWARD_GOAL, REWARD_LAVA],
        REWARD_STEP + r_decoy * nxt["collect"],
    )
    reward = reward - w_adj * adj_lava_mask(level)[nxt["row"], nxt["col"]] + w_right * nxt["shift"] / (GRID_SIZE - 3)
    continues = (tile != GOAL) & (tile != LAVA)
    next_index = (nxt["has_key"].astype(jnp.int32), nxt["taken"].astype(jnp.int32), nxt["row"], nxt["col"])

    def q_values(value):
        return reward + gamma * jnp.where(continues, value[next_index], 0.0)

    value = manhattan_value(level, gamma) if manhattan_init else jnp.zeros(Q_SHAPE[1:])
    value = jax.lax.fori_loop(0, n_iters - 1, lambda _, v: q_values(v).max(axis=0), value)
    return q_values(value)
