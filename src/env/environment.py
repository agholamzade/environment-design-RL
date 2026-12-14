"""Gymnax-style environment interface, reimplemented without the gymnax dependency.

Signatures match ``gymnax.environments.environment.Environment`` so PureJaxRL-style
training code works unchanged: subclasses implement ``step_env``, ``reset_env``,
``get_obs`` and ``is_terminal``; ``step`` adds auto-reset at episode end.
"""

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
from flax import struct


@struct.dataclass
class EnvState:
    time: jax.Array


@struct.dataclass
class EnvParams:
    max_steps_in_episode: int = 1


class Discrete:
    """Integer actions ``0 .. n - 1``."""

    def __init__(self, num_categories: int):
        self.n = num_categories
        self.shape: tuple[int, ...] = ()
        self.dtype = jnp.int32

    def sample(self, key: jax.Array) -> jax.Array:
        return jax.random.randint(key, self.shape, 0, self.n, dtype=self.dtype)

    def contains(self, x: jax.Array) -> jax.Array:
        return (x >= 0) & (x < self.n)


class Box:
    """Continuous array space with elementwise bounds."""

    def __init__(self, low: float, high: float, shape: tuple[int, ...], dtype=jnp.float32):
        self.low = low
        self.high = high
        self.shape = shape
        self.dtype = dtype

    def sample(self, key: jax.Array) -> jax.Array:
        return jax.random.uniform(key, self.shape, self.dtype, self.low, self.high)

    def contains(self, x: jax.Array) -> jax.Array:
        return jnp.all((x >= self.low) & (x <= self.high))


class Environment:
    """Base class for jittable environments with gymnax call signatures."""

    @property
    def default_params(self) -> EnvParams:
        return EnvParams()

    @partial(jax.jit, static_argnums=0)
    def step(
        self, key: jax.Array, state: EnvState, action: jax.Array, params: EnvParams | None = None
    ) -> tuple[jax.Array, EnvState, jax.Array, jax.Array, dict[str, Any]]:
        """Advance one step; when the episode ends, return the first state of a fresh episode."""
        if params is None:
            params = self.default_params
        key_step, key_reset = jax.random.split(key)
        obs_st, state_st, reward, done, info = self.step_env(key_step, state, action, params)
        obs_re, state_re = self.reset_env(key_reset, params)
        state = jax.tree.map(lambda re, st: jnp.where(done, re, st), state_re, state_st)
        obs = jax.tree.map(lambda re, st: jnp.where(done, re, st), obs_re, obs_st)
        return obs, state, reward, done, info

    @partial(jax.jit, static_argnums=0)
    def reset(self, key: jax.Array, params: EnvParams | None = None) -> tuple[jax.Array, EnvState]:
        if params is None:
            params = self.default_params
        return self.reset_env(key, params)

    def step_env(
        self, key: jax.Array, state: EnvState, action: jax.Array, params: EnvParams
    ) -> tuple[jax.Array, EnvState, jax.Array, jax.Array, dict[str, Any]]:
        raise NotImplementedError

    def reset_env(self, key: jax.Array, params: EnvParams) -> tuple[jax.Array, EnvState]:
        raise NotImplementedError

    def get_obs(self, state: EnvState, params: EnvParams | None = None, key: jax.Array | None = None) -> jax.Array:
        raise NotImplementedError

    def is_terminal(self, state: EnvState, params: EnvParams) -> jax.Array:
        raise NotImplementedError

    def discount(self, state: EnvState, params: EnvParams) -> jax.Array:
        return jnp.where(self.is_terminal(state, params), 0.0, 1.0)

    @property
    def name(self) -> str:
        return type(self).__name__

    @property
    def num_actions(self) -> int:
        raise NotImplementedError

    def action_space(self, params: EnvParams | None = None) -> Discrete:
        raise NotImplementedError

    def observation_space(self, params: EnvParams | None = None) -> Box:
        raise NotImplementedError
