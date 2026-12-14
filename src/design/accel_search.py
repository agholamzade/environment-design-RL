"""Vectorized QD-ACCEL level search: evolve solvable levels toward a scoring objective.

Each generation scores the population with `vmap`, keeps `n_elites` elites chosen by a
MAP-Elites archive over (shortest-path bucket, lava-count bucket), so the search cannot
collapse onto a single kind of probe, applies 1-`max_edits` local edits to each elite
(an edit that makes a level unsolvable is undone), and refills the population with fresh
random solvable levels. The whole search is one jit-compiled `lax.scan`.
"""

from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
from flax import struct

from src.env.minigrid_env import (
    DECOY,
    DOOR,
    FLOOR,
    GOAL,
    GRID_SIZE,
    KEY,
    LAVA,
    WALL,
    Level,
    cell_mask,
    is_solvable,
    sample_solvable_level,
    sample_solvable_levels,
    shortest_path_len,
)

UNSOLVABLE_SCORE = -1e9
_CHAMPION_BONUS = 1e7

_ROWS, _COLS = jnp.indices((GRID_SIZE, GRID_SIZE))
_INTERIOR = (_ROWS > 0) & (_ROWS < GRID_SIZE - 1) & (_COLS > 0) & (_COLS < GRID_SIZE - 1)


@dataclass(frozen=True)
class ACCELConfig:
    pop_size: int = 64
    generations: int = 15
    elite_fraction: float = 0.5
    max_edits: int = 4
    path_bucket_edges: tuple[int, ...] = (4, 8, 12)
    lava_buckets: int = 4
    bias_mode: str = "uniform"

    @property
    def n_elites(self) -> int:
        return max(1, round(self.pop_size * self.elite_fraction))

    @property
    def n_cells(self) -> int:
        return (len(self.path_bucket_edges) + 1) * self.lava_buckets

    @classmethod
    def from_settings(cls, settings: dict) -> "ACCELConfig":
        """Build from the `configs/default.yaml` keys."""
        return cls(pop_size=settings["accel_pop_size"], generations=settings["accel_generations"])


def level_descriptor(level: Level, config: ACCELConfig = ACCELConfig()) -> jax.Array:
    """MAP-Elites cell: shortest-path bucket x lava-count bucket (counts of 1, 2, 3, 4+; 0 joins 1)."""
    path_bucket = sum((shortest_path_len(level) > edge).astype(jnp.int32) for edge in config.path_bucket_edges)
    lava_bucket = jnp.clip((level.grid == LAVA).sum(), 1, config.lava_buckets) - 1
    return path_bucket * config.lava_buckets + lava_bucket


def select_elites(scores: jax.Array, cells: jax.Array, n_elites: int, n_cells: int) -> jax.Array:
    """Indices of `n_elites` levels: every occupied cell's best level first, then the best of the rest."""
    best_in_cell = jax.ops.segment_max(scores, cells, num_segments=n_cells)
    champion = (scores >= best_in_cell[cells]) & (scores > UNSOLVABLE_SCORE)
    return jax.lax.top_k(scores + _CHAMPION_BONUS * champion, n_elites)[1]


def _pick(key: jax.Array, mask: jax.Array) -> tuple[jax.Array, jax.Array]:
    """A uniform cell of `mask` and whether the mask was non-empty."""
    flat = jax.random.categorical(key, jnp.where(mask.ravel(), 0.0, -jnp.inf))
    return jnp.stack(jnp.divmod(flat, GRID_SIZE)).astype(jnp.int32), mask.any()


def _free_floor(level: Level) -> jax.Array:
    return _INTERIOR & (level.grid == FLOOR) & ~cell_mask(level.start_rc)


def _with_grid(level: Level, grid: jax.Array, ok: jax.Array) -> Level:
    return level.replace(grid=jnp.where(ok, grid, level.grid))


def _move_tile(key: jax.Array, level: Level, tile: int) -> Level:
    """Move one `tile` (a random one if several) to a random free floor cell."""
    k_source, k_target = jax.random.split(key)
    source, has_tile = _pick(k_source, level.grid == tile)
    target, has_room = _pick(k_target, _free_floor(level))
    grid = level.grid.at[source[0], source[1]].set(FLOOR).at[target[0], target[1]].set(tile)
    return _with_grid(level, grid, has_tile & has_room)


def toggle_wall(key: jax.Array, level: Level) -> Level:
    cell, ok = _pick(key, _INTERIOR & ((level.grid == WALL) | (level.grid == FLOOR)) & ~cell_mask(level.start_rc))
    current = level.grid[cell[0], cell[1]]
    return _with_grid(level, level.grid.at[cell[0], cell[1]].set(jnp.where(current == WALL, FLOOR, WALL)), ok)


def move_lava(key: jax.Array, level: Level) -> Level:
    return _move_tile(key, level, LAVA)


def move_decoy(key: jax.Array, level: Level) -> Level:
    return _move_tile(key, level, DECOY)


def relocate_goal(key: jax.Array, level: Level) -> Level:
    return _move_tile(key, level, GOAL)


def move_key_or_door(key: jax.Array, level: Level) -> Level:
    """Move the KEY to free floor, or swap the DOOR with a random interior wall (keeping it set in a wall)."""
    k_which, k_key, k_door, k_wall = jax.random.split(key, 4)
    moved_key = _move_tile(k_key, level, KEY)
    door, has_door = _pick(k_door, level.grid == DOOR)
    wall, has_wall = _pick(k_wall, _INTERIOR & (level.grid == WALL))
    grid = level.grid.at[door[0], door[1]].set(WALL).at[wall[0], wall[1]].set(DOOR)
    moved_door = _with_grid(level, grid, has_door & has_wall)
    return jax.tree.map(lambda a, b: jnp.where(jax.random.bernoulli(k_which), a, b), moved_key, moved_door)


def relocate_agent(key: jax.Array, level: Level) -> Level:
    cell, ok = _pick(key, _free_floor(level))
    return level.replace(start_rc=jnp.where(ok, cell, level.start_rc))


EDITS = (toggle_wall, move_lava, move_decoy, move_key_or_door, relocate_goal, relocate_agent)


def mutate_level(key: jax.Array, level: Level, max_edits: int = 4) -> Level:
    """Apply 1-`max_edits` random local edits; borders, tile counts and a FLOOR start are preserved."""
    k_count, k_edits = jax.random.split(key)
    n_edits = jax.random.randint(k_count, (), 1, max_edits + 1)

    def apply(i, level):
        k_op, k_edit = jax.random.split(jax.random.fold_in(k_edits, i))
        edited = jax.lax.switch(jax.random.randint(k_op, (), 0, len(EDITS)), EDITS, k_edit, level)
        return jax.tree.map(lambda new, old: jnp.where(i < n_edits, new, old), edited, level)

    return jax.lax.fori_loop(0, max_edits, apply, level)


def random_dr_level(key: jax.Array, bias_mode: str = "uniform") -> Level:
    """The Random-DR baseline: a fresh solvable level from the generator."""
    return sample_solvable_level(key, bias_mode)


@struct.dataclass
class EvolveResult:
    best_level: Level  # highest-scoring level seen in any generation
    best_score: jax.Array
    mean_scores: jax.Array  # (generations,) population mean score of solvable levels
    max_scores: jax.Array  # (generations,)
    population: Level  # last scored generation
    scores: jax.Array


@partial(jax.jit, static_argnames=("score_fn", "config"))
def evolve_level(score_fn, context, key: jax.Array, config: ACCELConfig = ACCELConfig()) -> EvolveResult:
    """Run the search; `score_fn(context, level, key) -> float` (e.g. a `scoring.LevelScorer`) is static."""
    k_init, k_generations = jax.random.split(key)
    n_fresh = config.pop_size - config.n_elites

    def generation(carry, key):
        population, best_level, best_score, _, _ = carry
        k_score, k_mutate, k_fresh = jax.random.split(key, 3)
        raw = jax.vmap(lambda level, k: score_fn(context, level, k))(
            population, jax.random.split(k_score, config.pop_size)
        )
        solvable = jax.vmap(is_solvable)(population)
        scores = jnp.where(solvable, raw, UNSOLVABLE_SCORE)

        top = jnp.argmax(scores)
        improved = scores[top] > best_score
        best_level = jax.tree.map(lambda x, b: jnp.where(improved, x[top], b), population, best_level)
        best_score = jnp.maximum(best_score, scores[top])

        cells = jax.vmap(lambda level: level_descriptor(level, config))(population)
        elite_index = select_elites(scores, cells, config.n_elites, config.n_cells)
        elites = jax.tree.map(lambda x: x[elite_index], population)
        children = jax.vmap(mutate_level, in_axes=(0, 0, None))(
            jax.random.split(k_mutate, config.n_elites), elites, config.max_edits
        )
        keep = jax.vmap(is_solvable)(children)
        children = jax.tree.map(
            lambda c, e: jnp.where(keep.reshape((-1,) + (1,) * (c.ndim - 1)), c, e), children, elites
        )
        fresh = sample_solvable_levels(k_fresh, n_fresh, config.bias_mode)
        next_population = jax.tree.map(lambda c, f: jnp.concatenate([c, f]), children, fresh)

        mean = jnp.where(solvable, scores, 0.0).sum() / jnp.maximum(solvable.sum(), 1)
        return (next_population, best_level, best_score, population, scores), (mean, scores.max())

    population = sample_solvable_levels(k_init, config.pop_size, config.bias_mode)
    first = jax.tree.map(lambda x: x[0], population)
    init = (population, first, jnp.array(-jnp.inf), population, jnp.zeros(config.pop_size))
    (_, best_level, best_score, scored, scores), (means, maxes) = jax.lax.scan(
        generation, init, jax.random.split(k_generations, config.generations)
    )
    return EvolveResult(best_level, best_score, means, maxes, scored, scores)
