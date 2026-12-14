"""Programmatic mystery targets: four members of the closed-world pool and one M-open wall follower.

The left-hand wall follower is stateful (heading in `carry[0]`) and deliberately not in
`symbolic_pool.POOL`, so closed-world inference cannot represent it exactly.
"""

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

from src.env.minigrid_env import ACTION_DELTAS, DOOR, DOWN, LAVA, LEFT, NUM_ACTIONS, RIGHT, STAY, UP, WALL, Level
from src.models.policy import PolicyFamily, Trajectory, make_family, rollout
from src.models.symbolic_pool import (
    DECOY_PROXY_PLANNER,
    GREEDY_MANHATTAN,
    MYOPIC_PLANNER_D2,
    RISK_AVERSE_PLANNER,
)

NORTH, EAST, SOUTH, WEST = range(4)
HEADING_ACTIONS = jnp.array([UP, RIGHT, DOWN, LEFT], jnp.int32)
WALL_FOLLOWER_LOGIT = 6.0
# Relative turns scanned in order: left, straight, right, back.
_SCAN_TURNS = jnp.array([3, 0, 1, 2], jnp.int32)


def _wall_follower_act(cache, state, carry, params):
    """Take the first passable move among [left, straight, right, back] of the current heading."""
    heading = carry[0].astype(jnp.int32)
    headings = (heading + _SCAN_TURNS) % 4
    actions = HEADING_ACTIONS[headings]
    targets = state.agent_rc + ACTION_DELTAS[actions]
    tiles = state.level.grid[targets[:, 0], targets[:, 1]]
    passable = (tiles != WALL) & (tiles != LAVA) & ((tiles != DOOR) | state.has_key)
    first = jnp.argmax(passable)
    can_move = passable.any()
    action = jnp.where(can_move, actions[first], STAY)
    logits = jnp.zeros(NUM_ACTIONS).at[action].set(WALL_FOLLOWER_LOGIT)
    return logits, carry.at[0].set(jnp.where(can_move, headings[first], heading).astype(carry.dtype))


LEFT_WALL_FOLLOWER = make_family("LeftWallFollower", {}, lambda level, params: None, _wall_follower_act)


@dataclass(frozen=True, eq=False)
class Target:
    """A frozen policy with fixed parameters, observable only through its actions.

    `params` is a tuple of floats for symbolic families or a parameter pytree for neural policies.
    """

    name: str
    policy: PolicyFamily
    params: Any

    @property
    def theta(self) -> Any:
        if isinstance(self.params, tuple):
            return jnp.asarray(self.params, jnp.float32).reshape(-1)
        return self.params

    def step_policy(self, level: Level, state, carry: jax.Array) -> tuple[jax.Array, jax.Array]:
        return self.policy.step_policy(level, state, carry, self.theta)

    def rollout(self, level: Level, key: jax.Array, deterministic: bool = False) -> Trajectory:
        return rollout(self.policy, self.theta, level, key, deterministic)


target_greedy = Target("greedy", GREEDY_MANHATTAN, (6.0,))
target_myopic_d2 = Target("myopic_d2", MYOPIC_PLANNER_D2, (8.0, 0.95))
target_risk_averse = Target("risk_averse", RISK_AVERSE_PLANNER, (8.0, 0.95, 0.4))
target_proxy_misgen = Target("proxy_misgen", DECOY_PROXY_PLANNER, (8.0, 1.8))
target_mopen_wall_follower = Target("mopen_wall_follower", LEFT_WALL_FOLLOWER, ())

# Subtle variants of the in-class targets: same families, parameters chosen so a single random level rarely
# identifies them (noisier greedy/myopic agents, a weaker decoy preference, milder lava aversion).
target_greedy_subtle = Target("greedy_subtle", GREEDY_MANHATTAN, (2.0,))
target_myopic_d2_subtle = Target("myopic_d2_subtle", MYOPIC_PLANNER_D2, (4.0, 0.95))
target_risk_averse_subtle = Target("risk_averse_subtle", RISK_AVERSE_PLANNER, (8.0, 0.95, 0.2))
target_proxy_misgen_subtle = Target("proxy_misgen_subtle", DECOY_PROXY_PLANNER, (8.0, 0.4))

TARGETS = {
    target.name: target
    for target in (
        target_greedy,
        target_myopic_d2,
        target_risk_averse,
        target_proxy_misgen,
        target_mopen_wall_follower,
        target_greedy_subtle,
        target_myopic_d2_subtle,
        target_risk_averse_subtle,
        target_proxy_misgen_subtle,
    )
}
