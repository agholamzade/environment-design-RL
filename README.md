# Environment design for discovering agent mechanisms from behavior

This repository contains the code behind a small study of *active environment design*: to design RL environment to reveal AI agent's behaviour. The results, with
interactive figures, are described in the blog post
[Active Environment Design for Discovering Agent Mechanisms from Behavior](https://agholamzade.github.io/blog/2026/aed/).

Each round of the loop:

1. **Design.** An evolutionary search proposes gridworld levels and picks the one with the highest expected
   information gain (EIG) about which program in a library drives the agent.
2. **Play.** The agent plays that level once.
3. **Infer.** Sequential Monte Carlo fits every program's parameters to all trajectories so far and estimates
   its evidence; a penalty per parameter (Occam's razor) turns the evidences into a posterior over programs.
4. **Expand** (open-world runs only). When even the best program explains the agent poorly, a language model
   writes new candidate programs from the agent's trajectories, and they join the library.

Everything runs in JAX: the environment, value iteration, the inference and the level search are `jit`- and
`vmap`-compatible.

## Setup

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone <this repository> && cd active-environment-design
uv sync                    # CPU
uv sync --extra cuda12     # or: NVIDIA GPU (CUDA 12)
```

For other accelerators, install the matching JAX build ([JAX installation guide](https://docs.jax.dev/en/latest/installation.html)).
Run every command below from the repository root with `uv run`; the repository root is the import root
(`from src.env.minigrid_env import MiniGridEnv`).

### Weights & Biases

PPO training, the closed-world sweep and the open-world runs log to [Weights & Biases](https://wandb.ai).
Set the project (and optionally the entity) in `configs/default.yaml`, then either

```bash
export WANDB_API_KEY=<your key>    # from https://wandb.ai/authorize
# or: uv run wandb login
```

or turn logging off: `export WANDB_MODE=offline` keeps logs locally and `export WANDB_MODE=disabled` skips
them.

## The environment

A 9×9 gridworld (`src/env/minigrid_env.py`) with a fixed wall border:

| Tile | Effect |
| :-- | :-- |
| floor | free |
| wall | blocks movement |
| goal | +1, ends the episode |
| lava | −1, ends the episode |
| decoy coin | +0.2, once |
| key and door | the door blocks movement until the key is picked up |

There are five actions (up, down, left, right, stay). Every step costs 0.02 and episodes last at most 40
steps. Observations are `(9, 9, 9)` arrays: seven one-hot tile channels, the agent's position and whether it
holds the key.

The interface follows [gymnax](https://github.com/RobertTLange/gymnax) (without depending on it):

```python
import jax
from src.env.minigrid_env import RIGHT, MiniGridEnv, level_to_ascii, sample_solvable_level

env = MiniGridEnv()  # bias_mode="uniform" | "shortcut_biased" | "ood_conflict"
params = env.default_params
obs, state = env.reset(jax.random.key(0), params)  # a random solvable level
obs, state, reward, done, info = env.step(jax.random.key(1), state, RIGHT, params)  # auto-resets

level = sample_solvable_level(jax.random.key(2), "shortcut_biased")
obs, state = env.reset_to_level(level)  # start on a chosen level; step_env never auto-resets
print("\n".join(level_to_ascii(level)))  # . floor, w wall, g goal, L lava, c decoy, k key, D door, A start
```

Level generators: `uniform` (random walls, lava, a decoy, sometimes a key and door), `shortcut_biased` (goal on
the right with the decoy next to it, the PPO agents' biased training maps) and `ood_conflict` (goal on the
left, decoy on the right). Every sampled level passes a flood-fill solvability check; `level_to_vgdl` turns
a level into a plain-text description for the language model.

## Agents and hypotheses

**Agents** (`src/targets/`):

- Four programmed agents, each at a standard and a weak-bias setting: greedy, myopic (two-step lookahead),
  risk-averse (avoids cells next to lava) and decoy-proxy (overvalues the coin).
- A wall follower that keeps the wall on its left, which needs a memory of its heading.
- Five PPO agents trained with one controlled difference each: biased maps, discount 0.60 or 0.85, or a
  slippery floor.

**Hypothesis library** (`src/models/symbolic_pool.py`): ten parameterized programs. They are random play, two
greedy walkers, one- and two-step myopic planners, an optimal planner (value iteration), planners with a lava
penalty, an inflated decoy value or a pull toward the right edge, and a combined-bias planner with all three.
Apart from random play, each has an inverse temperature, its own constants and a lapse rate. The wall
follower and the PPO agents are not in the library.

## Repository layout

```text
configs/default.yaml        hyperparameters (search budget, SMC, level search, M-open, wandb project)
src/env/                    the JAX gridworld, level generators, solvability check, VGDL export
src/models/                 the policy interface, value iteration, the hypothesis library
src/targets/                programmed agents, PPO training, the agent registry
src/inference/smc.py        teacher-forced likelihoods, adaptive-tempering SMC, the model posterior
src/design/                 level scores (EIG, action entropy, solve-rate variance) and the evolutionary search
src/experiments/            held-out query levels, closed-world runs, sweep summary, open-world runs
src/mopen/                  sandbox for LLM-written programs and the proposer with its cache
src/analysis/               causal-edit audit, figure data, static figures and GIFs, method overview
```

## Development

```bash
uv sync                          # also installs the dev tools (ruff, pre-commit)
uv run pre-commit install        # lint and format on every commit
uv run ruff check . && uv run ruff format --check .
```

The CI workflow (`.github/workflows/ci.yml`) runs the same checks and imports every module.

## License

MIT; see [LICENSE](LICENSE).
