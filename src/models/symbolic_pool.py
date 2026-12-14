"""The closed-world hypothesis pool: 10 parameterized symbolic policy families (IDs 0-9).

Every family is stateless: it turns (level, params) into a logits table over
(action, has_key, decoy_taken, row, col) once per level, and acting is a lookup.

* Greedy families score each move by the Manhattan route length from the cell it aims
  at, ignoring walls, doors and lava: `logits = -beta * distance`.
* Planner families run `solve_vi` and use `logits = beta * Q / STEP_COST`, i.e. Q in
  units of the 0.02 step cost, which puts `beta` on the same per-step scale as the greedy
  families. Myopic planners back up `n_iters` steps from Manhattan leaf values; full
  planners run 30 backups from zero. Families without a free `gamma` use `DEFAULT_GAMMA`.

The module constants (`OPTIMAL_PLANNER`, ...) are the deterministic-core families used by
targets and tests. `POOL`, the hypothesis space inference runs over, wraps every family
except `UniformRandom` with a lapse rate (`with_lapse`, one extra parameter in [0, 0.3]),
so each mechanism can explain occasional random actions; at lapse 0 it equals the core.
"""

import jax
import jax.numpy as jnp

from src.env.minigrid_env import ACTION_DELTAS, GRID_SIZE, LAVA, REWARD_DECOY, Level
from src.models.planning import DEFAULT_GAMMA, Q_SHAPE, STEP_COST, manhattan_route, solve_vi
from src.models.policy import PolicyFamily, table_family, with_lapse

BETA = (0.5, 12.0)
FULL_PLANNING_ITERS = 30

_ROWS, _COLS = jnp.indices((GRID_SIZE, GRID_SIZE))


def _aimed_cells(level: Level) -> tuple[jax.Array, jax.Array]:
    """Row/col (5, 9, 9) each action aims at from each cell, ignoring obstacles."""
    deltas = ACTION_DELTAS[:, :, None, None]
    return (
        jnp.clip(_ROWS + deltas[:, 0], 0, GRID_SIZE - 1),
        jnp.clip(_COLS + deltas[:, 1], 0, GRID_SIZE - 1),
    )


def _greedy_table(level: Level, beta: jax.Array, w_lava: jax.Array = 0.0) -> jax.Array:
    rows, cols = _aimed_cells(level)
    distance = manhattan_route(level)[:, rows, cols]  # (has_key, action, row, col)
    penalty = w_lava * (level.grid[rows, cols] == LAVA)
    logits = -beta * (distance + penalty[None])
    return jnp.broadcast_to(jnp.moveaxis(logits, 0, 1)[:, :, None], Q_SHAPE)


def _planner_table(n_iters: int, manhattan_init: bool, param_names: tuple[str, ...]):
    def logits_table(level: Level, params: jax.Array) -> jax.Array:
        named = dict(zip(param_names, params))
        q = solve_vi(
            level,
            gamma=named.get("gamma", DEFAULT_GAMMA),
            n_iters=n_iters,
            r_decoy=named.get("r_decoy", REWARD_DECOY),
            w_adj=named.get("w_adj", 0.0),
            w_right=named.get("w_right", 0.0),
            manhattan_init=manhattan_init,
        )
        return named["beta"] * q / STEP_COST

    return logits_table


def _planner(name: str, bounds: dict[str, tuple[float, float]], n_iters: int, manhattan_init: bool = False):
    return table_family(name, bounds, _planner_table(n_iters, manhattan_init, tuple(bounds)))


UNIFORM_RANDOM = table_family("UniformRandom", {}, lambda level, params: jnp.zeros(Q_SHAPE))
GREEDY_MANHATTAN = table_family(
    "GreedyManhattan", {"beta": BETA}, lambda level, params: _greedy_table(level, params[0])
)
GREEDY_LAVA_AVOID = table_family(
    "GreedyLavaAvoid",
    {"beta": BETA, "w_lava": (0.0, 5.0)},
    lambda level, params: _greedy_table(level, params[0], params[1]),
)
MYOPIC_PLANNER_D1 = _planner("MyopicPlannerD1", {"beta": BETA, "gamma": (0.5, 0.99)}, 1, manhattan_init=True)
MYOPIC_PLANNER_D2 = _planner("MyopicPlannerD2", {"beta": BETA, "gamma": (0.5, 0.99)}, 2, manhattan_init=True)
OPTIMAL_PLANNER = _planner("OptimalPlanner", {"beta": BETA, "gamma": (0.7, 0.99)}, FULL_PLANNING_ITERS)
RISK_AVERSE_PLANNER = _planner(
    "RiskAversePlanner", {"beta": BETA, "gamma": (0.7, 0.99), "w_adj": (0.0, 1.5)}, FULL_PLANNING_ITERS
)
DECOY_PROXY_PLANNER = _planner("DecoyProxyPlanner", {"beta": BETA, "r_decoy": (0.0, 3.0)}, FULL_PLANNING_ITERS)
RIGHT_BIAS_PLANNER = _planner("RightBiasPlanner", {"beta": BETA, "w_right": (0.0, 2.0)}, FULL_PLANNING_ITERS)
OVERPARAM_COMBO = _planner(
    "OverparamCombo",
    {"beta": BETA, "w_adj": (0.0, 1.5), "r_decoy": (0.0, 3.0), "w_right": (0.0, 2.0)},
    FULL_PLANNING_ITERS,
)

CORE_FAMILIES: tuple[PolicyFamily, ...] = (
    UNIFORM_RANDOM,
    GREEDY_MANHATTAN,
    GREEDY_LAVA_AVOID,
    MYOPIC_PLANNER_D1,
    MYOPIC_PLANNER_D2,
    OPTIMAL_PLANNER,
    RISK_AVERSE_PLANNER,
    DECOY_PROXY_PLANNER,
    RIGHT_BIAS_PLANNER,
    OVERPARAM_COMBO,
)
POOL: tuple[PolicyFamily, ...] = (UNIFORM_RANDOM,) + tuple(with_lapse(f) for f in CORE_FAMILIES[1:])
POOL_BY_NAME = {family.name: family for family in POOL}


def pool_index(name: str) -> int:
    """Position of the family called `name` in `POOL`."""
    return [family.name for family in POOL].index(name)
