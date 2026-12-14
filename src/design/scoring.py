"""Level-scoring objectives for active experiment design: trajectory EIG and two UED baselines.

Every scorer takes the current `DesignBelief` (each family's posterior thinned to a few
equally weighted particles), one candidate level and a key, and `vmap`s over candidate
populations. On a candidate level each particle's per-level cache (e.g. its value
iteration table) is computed once and shared by its rollouts and by teacher-forced scoring.

* `score_level_eig`: expected information gain about the model identity, in bits, from
  one trajectory on the level (Monte Carlo over rollouts from each model's posterior).
* `score_level_ued_proxy`: total entropy of the posterior-predictive action distribution
  along rollouts. It rewards any uncertainty, including irreducible randomness, so it is
  the naive baseline EIG improves on.
* `score_level_ued_sfl`: SFL-style learnability p(1 - p) of the posterior-predictive
  probability p of reaching the goal. It only sees success, so a level every hypothesis
  solves by a different route (corridor vs. detour, decoy or not) scores 0.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from flax import struct
from jax.scipy.special import logsumexp

from src.env.minigrid_env import REWARD_GOAL, Level
from src.inference.smc import ModelPosterior, action_log_probs_along, trajectory_loglik_prepared
from src.models.policy import PolicyFamily, Trajectory, rollout_prepared

LN2 = math.log(2.0)
ACTIVE_MODEL_THRESHOLD = 1e-4
OBJECTIVES = ("eig", "ued_proxy", "ued_sfl")


@struct.dataclass
class DesignBelief:
    log_model_probs: jax.Array  # (N_m,) log w_m
    particles: tuple[jax.Array, ...]  # per family (n_eval, C_m)
    log_particle_weights: tuple[jax.Array, ...]  # per family (n_eval,) log W_j, normalized


def _uniform_log_weights(n: int) -> jax.Array:
    return jnp.full((n,), -math.log(n))


def thin_posterior(posterior: ModelPosterior, key: jax.Array, n_eval: int = 8) -> DesignBelief:
    """Stratified thinning of each family's equally weighted SMC particles to `n_eval` equally weighted ones."""
    particles = []
    for fit, k in zip(posterior.fits, jax.random.split(key, len(posterior.fits))):
        n = fit.particles.shape[0]
        strata = (jnp.arange(n_eval) + jax.random.uniform(k, (n_eval,))) * n / n_eval
        particles.append(fit.particles[jnp.floor(strata).astype(jnp.int32)])
    log_weights = tuple(_uniform_log_weights(n_eval) for _ in particles)
    return DesignBelief(jnp.log(posterior.probs), tuple(particles), log_weights)


def prior_belief(pool: Sequence[PolicyFamily], key: jax.Array, n_eval: int = 8) -> DesignBelief:
    """Uniform over families, with `n_eval` prior draws per family (the belief before any data)."""
    keys = jax.random.split(key, len(pool))
    particles = tuple(family.sample_params(k, n_eval) for family, k in zip(pool, keys))
    log_weights = tuple(_uniform_log_weights(n_eval) for _ in pool)
    return DesignBelief(_uniform_log_weights(len(pool)), particles, log_weights)


def _particle_caches(pool, belief: DesignBelief, level: Level) -> tuple:
    return tuple(jax.vmap(f.prepare, in_axes=(None, 0))(level, p) for f, p in zip(pool, belief.particles))


def _rollouts(family: PolicyFamily, caches, particles: jax.Array, level: Level, keys: jax.Array) -> Trajectory:
    """One rollout per (cache, particle, key) row."""
    return jax.vmap(lambda c, theta, k: rollout_prepared(family, c, theta, level, k))(caches, particles, keys)


def _loglik_by_particle(family: PolicyFamily, caches, particles: jax.Array, trajectories: Trajectory) -> jax.Array:
    """(S, n_eval): teacher-forced log-likelihood of every trajectory under every particle."""

    def per_trajectory(trajectory):
        return jax.vmap(lambda c, theta: trajectory_loglik_prepared(family, c, theta, trajectory))(caches, particles)

    return jax.vmap(per_trajectory)(trajectories)


def _simulate(pool, belief: DesignBelief, caches, level: Level, key: jax.Array, n_rollouts: int) -> Trajectory:
    """`n_rollouts` trajectories per family from evenly spaced thinned particles, stacked family-major."""
    batches = []
    for family, particles, cache, k in zip(pool, belief.particles, caches, jax.random.split(key, len(pool))):
        index = (jnp.arange(n_rollouts) * particles.shape[0]) // n_rollouts
        sub_caches = jax.tree.map(lambda c: c[index], cache)
        batches.append(_rollouts(family, sub_caches, particles[index], level, jax.random.split(k, n_rollouts)))
    return jax.tree.map(lambda *xs: jnp.concatenate(xs), *batches)


def _cross_loglik(pool, belief: DesignBelief, caches, trajectories: Trajectory) -> jax.Array:
    """(N_m, S): log P_m'(tau_s | L), each family's likelihood marginalized over its thinned particles."""
    return jnp.stack(
        [
            logsumexp(log_w + _loglik_by_particle(family, cache, particles, trajectories), axis=-1)
            for family, particles, cache, log_w in zip(pool, belief.particles, caches, belief.log_particle_weights)
        ]
    )


def eig_bits(
    log_model_probs: jax.Array, log_lik: jax.Array, generator: jax.Array, sample_weights: jax.Array
) -> jax.Array:
    """Trajectory EIG in bits from cross-likelihoods.

    `log_lik[m', s] = log P_m'(tau_s | L)` for samples `tau_s` drawn from model `generator[s]`;
    `sample_weights[s]` weighs the samples within each generating model (1 / n_rollouts for
    Monte Carlo, outcome probabilities for exact enumeration). Models with posterior mass
    below `ACTIVE_MODEL_THRESHOLD` are not simulated from.
    """
    mixture = logsumexp(log_model_probs[:, None] + log_lik, axis=0)
    own = log_lik[generator, jnp.arange(log_lik.shape[1])]
    probs = jnp.exp(log_model_probs)
    model_weight = jnp.where(probs > ACTIVE_MODEL_THRESHOLD, probs, 0.0)[generator]
    return jnp.sum(model_weight * sample_weights * (own - mixture)) / LN2


def score_level_eig(pool, belief: DesignBelief, level: Level, key: jax.Array, n_rollouts: int = 4) -> jax.Array:
    """Expected information gain (bits) about which model generated one trajectory on `level`."""
    caches = _particle_caches(pool, belief, level)
    trajectories = _simulate(pool, belief, caches, level, key, n_rollouts)
    log_lik = _cross_loglik(pool, belief, caches, trajectories)
    generator = jnp.repeat(jnp.arange(len(pool)), n_rollouts)
    return eig_bits(belief.log_model_probs, log_lik, generator, jnp.full(generator.shape, 1.0 / n_rollouts))


def score_level_ued_proxy(pool, belief: DesignBelief, level: Level, key: jax.Array, n_rollouts: int = 4) -> jax.Array:
    """Total posterior-predictive action entropy (bits) along rollouts, averaged over rollouts."""
    caches = _particle_caches(pool, belief, level)
    trajectories = _simulate(pool, belief, caches, level, key, n_rollouts)
    log_mixture = []
    for family, particles, cache, log_w, log_m in zip(
        pool, belief.particles, caches, belief.log_particle_weights, belief.log_model_probs
    ):

        def per_trajectory(trajectory, family=family, cache=cache, particles=particles):
            return jax.vmap(lambda c, theta: action_log_probs_along(family, c, theta, trajectory))(cache, particles)

        per_particle = jax.vmap(per_trajectory)(trajectories)  # (S, n_eval, T, 5)
        log_mixture.append(log_m + logsumexp(log_w[None, :, None, None] + per_particle, axis=1))
    log_probs = logsumexp(jnp.stack(log_mixture), axis=0)  # (S, T, 5)
    entropy = -(jnp.exp(log_probs) * log_probs).sum(-1) / LN2
    totals = jnp.where(trajectories.valid, entropy, 0.0).sum(-1)
    generator = jnp.repeat(jnp.arange(len(pool)), n_rollouts)
    return jnp.sum(jnp.exp(belief.log_model_probs)[generator] * totals) / n_rollouts


def score_level_ued_sfl(pool, belief: DesignBelief, level: Level, key: jax.Array, n_rollouts: int = 4) -> jax.Array:
    """SFL learnability p(1 - p), p = posterior-predictive probability of reaching the goal on `level`."""
    caches = _particle_caches(pool, belief, level)
    trajectories = _simulate(pool, belief, caches, level, key, n_rollouts)
    solved = (trajectories.rewards == REWARD_GOAL).any(-1).astype(jnp.float32)
    generator = jnp.repeat(jnp.arange(len(pool)), n_rollouts)
    p_solve = jnp.sum(jnp.exp(belief.log_model_probs)[generator] * solved) / n_rollouts
    return p_solve * (1.0 - p_solve)


@dataclass(frozen=True)
class LevelScorer:
    """`score(belief, level, key)` for one objective; hashable, so usable as a static jit argument."""

    objective: str
    pool: tuple[PolicyFamily, ...]
    n_rollouts: int = 4

    def __post_init__(self):
        if self.objective not in OBJECTIVES:
            raise ValueError(f"objective must be one of {OBJECTIVES}, got {self.objective!r}")

    def __call__(self, context, level: Level, key: jax.Array) -> jax.Array:
        if self.objective == "eig":
            return score_level_eig(self.pool, context, level, key, self.n_rollouts)
        if self.objective == "ued_sfl":
            return score_level_ued_sfl(self.pool, context, level, key, self.n_rollouts)
        return score_level_ued_proxy(self.pool, context, level, key, self.n_rollouts)
