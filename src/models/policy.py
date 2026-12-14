"""Uniform policy interface shared by symbolic hypotheses, synthetic targets and M-open programs.

A `PolicyFamily` splits acting into `prepare(level, params) -> cache`, run once per
level (e.g. value iteration), and `act(cache, state, carry, params) -> (logits, carry)`,
run every step. `step_policy(level, state, carry, params)` composes the two into the
unified stateful signature; stateless families ignore `carry`. `rollout` runs any
family on a fixed level through `MiniGridEnv.step_env`.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
from flax import struct

from src.env.minigrid_env import HORIZON, NUM_ACTIONS, EnvState, Level, MiniGridEnv

CARRY_SIZE = 4
LOG_PROB_EPS = 1e-6

_ENV = MiniGridEnv()
_ENV_PARAMS = _ENV.default_params


def action_log_probs(logits: jax.Array) -> jax.Array:
    """Log-probabilities of the softmax mixed with `LOG_PROB_EPS` uniform mass, so never -inf."""
    probs = jax.nn.softmax(logits, axis=-1)
    return jnp.log((1.0 - LOG_PROB_EPS) * probs + LOG_PROB_EPS / NUM_ACTIONS)


def initial_carry() -> jax.Array:
    return jnp.zeros(CARRY_SIZE, jnp.float32)


@dataclass(frozen=True)
class PolicyFamily:
    """A parameterized policy with uniform priors on `[lower, upper]`; hashable, so usable as a static jit argument.

    `stateful=False` promises that `act` ignores and returns the carry unchanged, which lets
    likelihoods score all time steps in parallel instead of scanning.
    """

    name: str
    param_names: tuple[str, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    prepare: Callable[[Level, jax.Array], Any]
    act: Callable[[Any, EnvState, jax.Array, jax.Array], tuple[jax.Array, jax.Array]]
    stateful: bool = True

    @property
    def num_params(self) -> int:
        return len(self.param_names)

    def bounds(self) -> tuple[jax.Array, jax.Array]:
        return jnp.asarray(self.lower, dtype=float).reshape(-1), jnp.asarray(self.upper, dtype=float).reshape(-1)

    def sample_params(self, key: jax.Array, n: int) -> jax.Array:
        """Float (n, num_params) draws from the uniform prior."""
        lower, upper = self.bounds()
        return jax.random.uniform(key, (n, self.num_params), minval=lower, maxval=upper)

    def in_bounds(self, params: jax.Array) -> jax.Array:
        lower, upper = self.bounds()
        return jnp.all((params >= lower) & (params <= upper), axis=-1)

    def step_policy(
        self, level: Level, state: EnvState, carry: jax.Array, params: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        return self.act(self.prepare(level, params), state, carry, params)


def make_family(name: str, bounds: dict[str, tuple[float, float]], prepare, act, stateful: bool = True) -> PolicyFamily:
    return PolicyFamily(
        name=name,
        param_names=tuple(bounds),
        lower=tuple(float(lo) for lo, _ in bounds.values()),
        upper=tuple(float(hi) for _, hi in bounds.values()),
        prepare=prepare,
        act=act,
        stateful=stateful,
    )


def lookup_logits(table: jax.Array, state: EnvState) -> jax.Array:
    """Logits for `state` from a (5, has_key, decoy_taken, row, col) table."""
    row, col = state.agent_rc
    return table[:, state.has_key.astype(jnp.int32), state.decoy_taken.astype(jnp.int32), row, col]


def table_family(name: str, bounds: dict[str, tuple[float, float]], logits_table) -> PolicyFamily:
    """Stateless family whose `logits_table(level, params)` is computed once per level and looked up per step."""

    def act(table, state, carry, params):
        return lookup_logits(table, state), carry

    return make_family(name, bounds, logits_table, act, stateful=False)


LAPSE_BOUNDS = (0.0, 0.3)


def with_lapse(family: PolicyFamily, bounds: tuple[float, float] = LAPSE_BOUNDS) -> PolicyFamily:
    """`family` that takes a uniformly random action with probability `lapse`, appended as its last parameter.

    The lapse rate lets a mechanism explain occasional off-plan actions (e.g. a stochastic neural
    agent's slips) without being forced toward a uniformly noisier policy everywhere.
    """

    def prepare(level, params):
        return family.prepare(level, params[:-1])

    def act(cache, state, carry, params):
        logits, carry = family.act(cache, state, carry, params[:-1])
        lapse = params[-1]
        return jnp.log((1.0 - lapse) * jax.nn.softmax(logits) + lapse / NUM_ACTIONS), carry

    return PolicyFamily(
        name=family.name,
        param_names=family.param_names + ("lapse",),
        lower=family.lower + (float(bounds[0]),),
        upper=family.upper + (float(bounds[1]),),
        prepare=prepare,
        act=act,
        stateful=family.stateful,
    )


@struct.dataclass
class Trajectory:
    states: EnvState  # leaves have a leading time axis; states[t] is observed before actions[t]
    actions: jax.Array  # int32 (T,)
    rewards: jax.Array  # float32 (T,)
    valid: jax.Array  # bool (T,): the episode was still running when actions[t] was taken


@partial(jax.jit, static_argnames=("policy", "deterministic"))
def rollout(
    policy: PolicyFamily, params: jax.Array, level: Level, key: jax.Array, deterministic: bool = False
) -> Trajectory:
    """One `HORIZON`-step episode on `level`, sampling actions (or taking the mode if `deterministic`)."""
    return rollout_prepared(policy, policy.prepare(level, params), params, level, key, deterministic)


def rollout_prepared(
    policy: PolicyFamily, cache, params: jax.Array, level: Level, key: jax.Array, deterministic: bool = False
) -> Trajectory:
    """`rollout` from an already computed `policy.prepare(level, params)`, so several rollouts can share it."""
    _, state = _ENV.reset_to_level(level)

    def step(carry, step_key):
        state, policy_carry = carry
        logits, next_policy_carry = policy.act(cache, state, policy_carry, params)
        log_probs = action_log_probs(logits)
        action = jnp.argmax(log_probs) if deterministic else jax.random.categorical(step_key, log_probs)
        _, next_state, reward, _, _ = _ENV.step_env(step_key, state, action, _ENV_PARAMS)
        valid = ~_ENV.is_terminal(state, _ENV_PARAMS)
        return (next_state, next_policy_carry), (state, action.astype(jnp.int32), reward, valid)

    _, (states, actions, rewards, valid) = jax.lax.scan(step, (state, initial_carry()), jax.random.split(key, HORIZON))
    return Trajectory(states=states, actions=actions, rewards=rewards, valid=valid)
