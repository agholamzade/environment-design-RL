"""Teacher-forced likelihoods, adaptive-tempering parameter SMC and the Occam-weighted model posterior.

* `trajectory_loglik` scores the recorded actions on the recorded states without
  re-stepping the environment: stateless families score every step in parallel,
  stateful ones thread their carry along the observed states with `lax.scan`.
* `param_posterior_smc` (Model Discovery Agent, Murphy 2026, Algorithm 5) tempers one family's uniform prior to its
  posterior on the full dataset, choosing each tempering increment by bisection so the
  effective sample size stays at `ess_target`, and returns the evidence estimate log Z.
* `compute_model_posterior` (ibid., Algorithm 6) refits every family on the full dataset
  (never sequentially across rounds, so particle sets cannot degenerate) and weighs them
  by `log Z_m - occam_lambda * C_m`.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
from flax import struct
from jax.scipy.special import logsumexp

from src.models.policy import PolicyFamily, Trajectory, action_log_probs, initial_carry

# Smallest random-walk step, as a fraction of each parameter's prior width, so a collapsed cloud can still move.
MIN_STEP_FRACTION = 1e-3


@dataclass(frozen=True)
class SMCConfig:
    n_particles: int = 64
    rejuv_steps: int = 3
    max_rungs: int = 15
    ess_target: float = 0.6
    bisection_steps: int = 20
    proposal_scale: float = 0.5
    occam_lambda: float = 2.0

    @classmethod
    def from_settings(cls, settings: dict) -> "SMCConfig":
        """Build from the `configs/default.yaml` keys."""
        return cls(
            n_particles=settings["smc_n_particles"],
            rejuv_steps=settings["smc_rejuv_steps"],
            max_rungs=settings["smc_max_rungs"],
            ess_target=settings["smc_ess_target"],
            occam_lambda=settings["occam_lambda"],
        )


@struct.dataclass
class Dataset:
    trajectories: Trajectory  # leaves have leading axes (N, T)
    mask: jax.Array  # bool (N,): rows holding real data; the rest is padding


def make_dataset(trajectories: Trajectory | Sequence[Trajectory], capacity: int | None = None) -> Dataset:
    """Stack trajectories (or take an already batched one), padded to `capacity` rows.

    A fixed capacity keeps one compiled shape while the dataset grows round by round.
    """
    if not isinstance(trajectories, Trajectory):
        trajectories = jax.tree.map(lambda *xs: jnp.stack(xs), *trajectories)
    n = trajectories.actions.shape[0]
    capacity = capacity or n
    if n > capacity:
        raise ValueError(f"{n} trajectories exceed capacity {capacity}")
    padded = jax.tree.map(lambda x: jnp.concatenate([x, jnp.repeat(x[:1], capacity - n, axis=0)]), trajectories)
    return Dataset(trajectories=padded, mask=jnp.arange(capacity) < n)


def action_log_probs_along(policy: PolicyFamily, cache, params: jax.Array, trajectory: Trajectory) -> jax.Array:
    """Float (T, 5) floored action log-probabilities at every recorded state, threading the carry if stateful."""
    if policy.stateful:

        def step(carry, state):
            logits, carry = policy.act(cache, state, carry, params)
            return carry, action_log_probs(logits)

        return jax.lax.scan(step, initial_carry(), trajectory.states)[1]
    logits = jax.vmap(lambda state: policy.act(cache, state, initial_carry(), params)[0])(trajectory.states)
    return action_log_probs(logits)


def trajectory_loglik_prepared(policy: PolicyFamily, cache, params: jax.Array, trajectory: Trajectory) -> jax.Array:
    """`trajectory_loglik` from an already computed `policy.prepare(level, params)`."""
    log_probs = action_log_probs_along(policy, cache, params, trajectory)
    chosen = jnp.take_along_axis(log_probs, trajectory.actions[:, None], axis=-1)[:, 0]
    return jnp.where(trajectory.valid, chosen, 0.0).sum()


def trajectory_loglik(policy: PolicyFamily, params: jax.Array, trajectory: Trajectory) -> jax.Array:
    """log p(tau | L, m, theta): sum of observed-action log-probabilities over the valid steps."""
    level = jax.tree.map(lambda x: x[0], trajectory.states.level)
    return trajectory_loglik_prepared(policy, policy.prepare(level, params), params, trajectory)


def dataset_loglik(policy: PolicyFamily, params: jax.Array, dataset: Dataset) -> jax.Array:
    per_trajectory = jax.vmap(lambda trajectory: trajectory_loglik(policy, params, trajectory))(dataset.trajectories)
    return jnp.where(dataset.mask, per_trajectory, 0.0).sum()


@struct.dataclass
class ParticlePosterior:
    particles: jax.Array  # (n_particles, C_m), equally weighted
    loglik: jax.Array  # (n_particles,) dataset log-likelihood of each particle
    log_evidence: jax.Array  # log Z_hat
    n_rungs: jax.Array
    acceptance: jax.Array  # mean random-walk acceptance rate


def _log_mean_exp(x: jax.Array) -> jax.Array:
    top = x.max()
    return top + jnp.log(jnp.mean(jnp.exp(x - top)))


def _ess_fraction(log_weights: jax.Array) -> jax.Array:
    return jnp.exp(2.0 * logsumexp(log_weights) - logsumexp(2.0 * log_weights)) / log_weights.shape[0]


def _tempering_increment(loglik: jax.Array, remaining: jax.Array, config: SMCConfig) -> jax.Array:
    """`remaining` if reweighting by it keeps ESS >= target, else the bisected increment where ESS = target."""

    def bisect(_, bracket):
        lo, hi = bracket
        mid = 0.5 * (lo + hi)
        keeps_ess = _ess_fraction(mid * loglik) >= config.ess_target
        return jnp.where(keeps_ess, mid, lo), jnp.where(keeps_ess, hi, mid)

    lo, hi = jax.lax.fori_loop(0, config.bisection_steps, bisect, (jnp.zeros_like(remaining), remaining))
    finishes = _ess_fraction(remaining * loglik) >= config.ess_target
    return jnp.where(finishes, remaining, 0.5 * (lo + hi))


def _systematic_resample(key: jax.Array, log_weights: jax.Array) -> jax.Array:
    n = log_weights.shape[0]
    cdf = jnp.cumsum(jax.nn.softmax(log_weights))
    positions = (jax.random.uniform(key, dtype=cdf.dtype) + jnp.arange(n)) / n
    return jnp.minimum(jnp.searchsorted(cdf, positions), n - 1)


@partial(jax.jit, static_argnames=("policy", "config"))
def param_posterior_smc(
    policy: PolicyFamily, dataset: Dataset, key: jax.Array, config: SMCConfig = SMCConfig()
) -> ParticlePosterior:
    """Adaptive-tempering SMC from the uniform prior (beta = 0) to the posterior (beta = 1).

    Each rung picks its increment by bisection (the last allowed rung jumps straight to
    beta = 1), accumulates log Z, resamples systematically and rejuvenates with
    `rejuv_steps` random-walk Metropolis moves (SD `proposal_scale * std(particles)`,
    out-of-bounds proposals rejected).
    """
    lower, upper = policy.bounds()
    n = config.n_particles
    min_step = MIN_STEP_FRACTION * (upper - lower)
    loglik_of = jax.vmap(lambda theta: dataset_loglik(policy, theta, dataset))

    def move(carry, step_key):
        particles, loglik, beta = carry
        k_proposal, k_accept = jax.random.split(step_key)
        scale = jnp.maximum(config.proposal_scale * particles.std(axis=0), min_step)
        proposal = particles + scale * jax.random.normal(k_proposal, particles.shape, particles.dtype)
        proposal_loglik = loglik_of(jnp.clip(proposal, lower, upper))
        log_u = jnp.log(jax.random.uniform(k_accept, (n,), loglik.dtype))
        accept = policy.in_bounds(proposal) & (log_u < beta * (proposal_loglik - loglik))
        particles = jnp.where(accept[:, None], proposal, particles)
        return (particles, jnp.where(accept, proposal_loglik, loglik), beta), accept.mean()

    def rung(state):
        key, k_resample, k_moves = jax.random.split(state["key"], 3)
        remaining = 1.0 - state["beta"]
        last_rung = state["rung"] == config.max_rungs - 1
        delta = jnp.where(last_rung, remaining, _tempering_increment(state["loglik"], remaining, config))
        log_weights = delta * state["loglik"]
        beta = jnp.where(delta >= remaining, 1.0, state["beta"] + delta)
        index = _systematic_resample(k_resample, log_weights)
        carry = (state["particles"][index], state["loglik"][index], beta)
        (particles, loglik, _), acceptance = jax.lax.scan(move, carry, jax.random.split(k_moves, config.rejuv_steps))
        return {
            "particles": particles,
            "loglik": loglik,
            "beta": beta,
            "log_z": state["log_z"] + _log_mean_exp(log_weights),
            "rung": state["rung"] + 1,
            "key": key,
            "acceptance": state["acceptance"] + acceptance.sum(),
        }

    key, k_init = jax.random.split(key)
    particles = jax.random.uniform(k_init, (n, policy.num_params), lower.dtype, minval=lower, maxval=upper)
    loglik = loglik_of(particles)
    zero = jnp.zeros((), loglik.dtype)
    init = {
        "particles": particles,
        "loglik": loglik,
        "beta": zero,
        "log_z": zero,
        "rung": jnp.array(0),
        "key": key,
        "acceptance": zero,
    }
    final = jax.lax.while_loop(lambda s: (s["beta"] < 1.0) & (s["rung"] < config.max_rungs), rung, init)
    return ParticlePosterior(
        particles=final["particles"],
        loglik=final["loglik"],
        log_evidence=final["log_z"],
        n_rungs=final["rung"],
        acceptance=final["acceptance"] / (final["rung"] * config.rejuv_steps),
    )


@struct.dataclass
class ModelPosterior:
    probs: jax.Array  # (N_m,) p(m | D) under the Occam structure prior
    log_evidence: jax.Array  # (N_m,) log Z_m
    log_posterior: jax.Array  # (N_m,) unnormalized log Z_m - occam_lambda * C_m
    fits: tuple[ParticlePosterior, ...]  # per-family parameter posteriors, in pool order


def compute_model_posterior(
    pool: Sequence[PolicyFamily], dataset: Dataset, key: jax.Array, config: SMCConfig = SMCConfig()
) -> ModelPosterior:
    """Fit every family on the full dataset and return the Occam-weighted model posterior."""
    keys = jax.random.split(key, len(pool))
    fits = tuple(param_posterior_smc(family, dataset, k, config) for family, k in zip(pool, keys))
    log_evidence = jnp.stack([fit.log_evidence for fit in fits])
    complexity = jnp.asarray([family.num_params for family in pool], log_evidence.dtype)
    log_posterior = log_evidence - config.occam_lambda * complexity
    return ModelPosterior(jax.nn.softmax(log_posterior), log_evidence, log_posterior, fits)
