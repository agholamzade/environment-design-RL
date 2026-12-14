"""Disk-cached LLM proposer of executable policy hypotheses for M-open expansion.

The proposer only sees what the prompt builders put in front of it: the environment rules,
VGDL text of the worst-explained levels, step-by-step rows of the observed behaviour next to
the current best hypothesis' predictions, and the hypotheses tried so far with their
residuals. Targets appear under an anonymous id. Responses are cached under the SHA-256 of
(model id, temperature, system prompt, user prompt) in `artifacts/llm_cache/`, so reruns
make no calls and stay reproducible.

Backends:
* `ClaudeCodeBackend`: the local Claude Code CLI in headless mode (`claude -p`) with every
  tool, MCP server and customization disabled, run from an empty temporary directory outside
  the repository and without `ANTHROPIC_API_KEY`, so a logged-in subscription is used.
* `OpenAICompatibleBackend`: any OpenAI-style chat-completions endpoint (e.g. a local vLLM
  server) through the standard library.
* `Proposer(..., cache_only=True)` replays the cache and raises `CacheMiss` instead of calling.
"""

import hashlib
import json
import os
import subprocess
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

from src.mopen.sandbox import Hypothesis, SandboxError, validate

REPO_ROOT = Path(__file__).resolve().parents[2]
LLM_CACHE_DIR = REPO_ROOT / "artifacts" / "llm_cache"
N_NEW = 3
MAX_REPAIRS = 3
ACTION_NAMES = ("UP", "DOWN", "LEFT", "RIGHT", "STAY")

HYPOTHESES_SCHEMA = {
    "type": "object",
    "properties": {
        "hypotheses": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "rationale": {"type": "string"},
                    "code": {"type": "string"},
                    "params": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "lo": {"type": "number"},
                                "hi": {"type": "number"},
                            },
                            "required": ["name", "lo", "hi"],
                        },
                    },
                },
                "required": ["name", "rationale", "code", "params"],
            },
        }
    },
    "required": ["hypotheses"],
}

SYSTEM_PROMPT = """\
You reverse-engineer the decision rule of an unknown agent in a small gridworld from its observed behaviour, \
and express each guess as an executable JAX program.

Environment:
- 9x9 grid, outer border is WALL. Tiles: FLOOR=0, WALL=1, GOAL=2, KEY=3, DOOR=4, LAVA=5, DECOY=6.
- Actions: UP=0 (row-1), DOWN=1 (row+1), LEFT=2 (col-1), RIGHT=3 (col+1), STAY=4.
- Moving into a WALL, or into a DOOR without the key, leaves the agent in place. Stepping on the KEY picks it up.
- Stepping on GOAL gives +1 and ends the episode; LAVA gives -1 and ends it; DECOY gives +0.2 once; every \
other step costs 0.02; episodes last at most 40 steps. Tiles never change during an episode.

Write each hypothesis as Python defining exactly:

    def candidate_policy(level, state, carry, params):
        return logits, next_carry

- level.grid: int32 (9, 9) tile ids, row 0 at the top; level.start_rc: int32 (2,) start cell [row, col].
- state.agent_rc: int32 (2,) [row, col]; state.has_key: bool; state.decoy_taken: bool; state.time: int32 step.
- carry: float32 (4,), all zeros at the start of every episode; the next_carry you return is passed back at the \
next step, so it can hold memory (e.g. a heading or the previous position).
- params: float32 vector of the parameters you declare, in order, each with bounds lo < hi (at most 6). A lapse \
rate (occasional uniformly random actions) is added automatically: do not model random noise yourself.
- Return logits: float32 (5,) unnormalized log-probabilities over the 5 actions; next_carry: float32 (4,).
- Available names: jax, jnp, the tile and action constants above, GRID_SIZE, NUM_ACTIONS, HORIZON, \
manhattan_dist(a_rc, b_rc), adj_lava_mask(level) -> bool (9, 9) cells next to lava, and \
solve_vi(level, gamma, n_iters, r_decoy=0.2, w_adj=0.0, w_right=0.0) -> Q float32 (5, 2, 2, 9, 9) indexed \
[action, has_key, decoy_taken, row, col] (value iteration on the true dynamics; r_decoy, w_adj and w_right \
reshape the reward for the decoy, lava-adjacent cells and moving right).
- The function runs under jax.jit and jax.vmap: no imports, no I/O, no Python if/while on traced values (use \
jnp.where, jnp.select, jax.lax.cond or jax.lax.fori_loop). Keep it cheap: it is called at every step.

Answer with JSON {"hypotheses": [{"name", "rationale", "code", "params": [{"name", "lo", "hi"}]}]}. Make the \
hypotheses structurally different mechanisms, not parameter variations of one idea.
"""


class CacheMiss(Exception):
    """A replay-only proposer was asked a prompt that is not in the cache."""


class BackendError(RuntimeError):
    """The LLM backend failed or returned something that is not the requested JSON."""


class BackendTimeout(BackendError):
    """The LLM backend did not answer within its time limit (not retried)."""


DEFAULT_TIMEOUT_S = 1800


class ClaudeCodeBackend:
    """Headless Claude Code with no tools, no project context and no API key."""

    def __init__(self, model: str | None = None, executable: str = "claude", timeout_s: int = DEFAULT_TIMEOUT_S):
        self.model = model
        self.executable = executable
        self.timeout_s = timeout_s

    @property
    def model_id(self) -> str:
        return f"claude-code:{self.model or 'default'}"

    def command(self, system: str, schema: dict) -> list[str]:
        command = [
            self.executable,
            "-p",
            "--safe-mode",
            "--tools",
            "",
            "--strict-mcp-config",
            "--no-session-persistence",
            "--output-format",
            "json",
            "--json-schema",
            json.dumps(schema),
            "--system-prompt",
            system,
        ]
        return command + (["--model", self.model] if self.model else [])

    def complete(self, system: str, user: str, schema: dict) -> dict:
        env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
        with tempfile.TemporaryDirectory(prefix="proposer-") as workdir:
            try:
                proc = subprocess.run(
                    self.command(system, schema),
                    input=user,
                    capture_output=True,
                    text=True,
                    cwd=workdir,
                    env=env,
                    timeout=self.timeout_s,
                )
            except subprocess.TimeoutExpired as error:
                raise BackendTimeout(f"claude timed out after {self.timeout_s} s") from error
        if proc.returncode != 0:
            detail = (proc.stderr.strip() or proc.stdout.strip())[-500:]
            raise BackendError(f"claude exited with {proc.returncode}: {detail}")
        try:
            output = json.loads(proc.stdout)
            if output.get("is_error"):
                raise BackendError(f"claude reported an error: {str(output.get('result'))[:500]}")
            structured = output.get("structured_output")
            return structured if structured is not None else json.loads(output["result"])
        except (json.JSONDecodeError, KeyError, TypeError) as error:
            raise BackendError(f"unreadable claude output: {proc.stdout[-500:]}") from error


class OpenAICompatibleBackend:
    """OpenAI-style chat completions (e.g. `vllm serve <model>` on a GPU machine)."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key_env: str | None = None,
        temperature: float = 0.3,
        timeout_s: int = DEFAULT_TIMEOUT_S,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.temperature = temperature
        self.timeout_s = timeout_s

    @property
    def model_id(self) -> str:
        return f"openai:{self.model}"

    def complete(self, system: str, user: str, schema: dict) -> dict:
        body = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "hypotheses", "schema": schema}},
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key_env and os.environ.get(self.api_key_env):
            headers["Authorization"] = f"Bearer {os.environ[self.api_key_env]}"
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=json.dumps(body).encode(), headers=headers
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:  # noqa: S310 (configured URL)
                payload = json.load(response)
            return json.loads(payload["choices"][0]["message"]["content"])
        except TimeoutError as error:
            raise BackendTimeout(f"no answer within {self.timeout_s} s") from error
        except (OSError, json.JSONDecodeError, KeyError, IndexError, TypeError) as error:
            raise BackendError(f"{type(error).__name__}: {error}") from error


class Proposer:
    """Asks a backend for hypotheses through a SHA-256-keyed disk cache; `calls` counts uncached requests."""

    def __init__(
        self,
        backend,
        cache_dir: Path = LLM_CACHE_DIR,
        temperature: float = 0.3,
        cache_only: bool = False,
        retries: int = 1,
    ):
        self.backend = backend
        self.cache_dir = Path(cache_dir)
        self.temperature = temperature
        self.cache_only = cache_only
        self.retries = retries
        self.calls = 0

    def cache_key(self, system: str, user: str) -> str:
        material = json.dumps([self.backend.model_id, self.temperature, system, user])
        return hashlib.sha256(material.encode()).hexdigest()

    def ask(self, user: str, system: str = SYSTEM_PROMPT) -> dict:
        key = self.cache_key(system, user)
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            return json.loads(path.read_text())["response"]
        if self.cache_only:
            raise CacheMiss(f"no cached response {path.name}")
        for attempt in range(self.retries + 1):
            self.calls += 1
            try:
                response = self.backend.complete(system, user, HYPOTHESES_SCHEMA)
                break
            except BackendTimeout:
                raise
            except BackendError:
                if attempt == self.retries:
                    raise
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        record = {
            "model": self.backend.model_id,
            "temperature": self.temperature,
            "system": system,
            "user": user,
            "response": response,
        }
        path.write_text(json.dumps(record, indent=1))
        return response

    def propose(self, prompt: str, n_new: int = N_NEW, max_repairs: int = MAX_REPAIRS, validator=validate):
        """Validated `(hypothesis, family)` pairs and a log of every attempt, repairing failures via the LLM.

        A backend failure is logged as an attempt and yields no (further) candidates; it is never cached.
        """
        accepted, attempts = [], []
        try:
            candidates = self.ask(prompt).get("hypotheses", [])[:n_new]
        except BackendError as error:
            return accepted, [{"name": None, "repairs": 0, "status": "backend_error", "error": str(error)}]
        for raw in candidates:
            for repair in range(max_repairs + 1):
                try:
                    hypothesis = Hypothesis.from_dict(raw)
                    family = validator(hypothesis)
                    accepted.append((hypothesis, family))
                    attempts.append({"name": hypothesis.name, "repairs": repair, "status": "accepted"})
                    break
                except SandboxError as error:
                    attempts.append(
                        {
                            "name": str(raw.get("name")),
                            "repairs": repair,
                            "status": "rejected",
                            "error": str(error)[:2000],
                        }
                    )
                    if repair == max_repairs:
                        break
                    try:
                        fixed = self.ask(repair_prompt(raw, str(error))).get("hypotheses", [])
                    except BackendError as backend_error:
                        attempts.append(
                            {
                                "name": str(raw.get("name")),
                                "repairs": repair + 1,
                                "status": "backend_error",
                                "error": str(backend_error),
                            }
                        )
                        break
                    if not fixed:
                        break
                    raw = fixed[0]
        return accepted, attempts


def anonymous_id(target_name: str) -> str:
    """A stable label that reveals nothing about the target."""
    return "agent_" + hashlib.sha256(target_name.encode()).hexdigest()[:6]


def contrast_rows(
    states_rc: np.ndarray, has_key: np.ndarray, actions: np.ndarray, valid: np.ndarray, predicted: np.ndarray
) -> str:
    """One row per step: position, key, observed action and the predicted action probabilities."""
    header = "step | agent_rc | has_key | observed | predicted [UP, DOWN, LEFT, RIGHT, STAY]"
    rows = [header]
    for t in np.flatnonzero(valid):
        probs = ", ".join(f"{p:.2f}" for p in predicted[t])
        rows.append(
            f"{t:2d} | ({states_rc[t, 0]},{states_rc[t, 1]}) | {'yes' if has_key[t] else 'no'} | "
            f"{ACTION_NAMES[int(actions[t])]} | [{probs}]"
        )
    return "\n".join(rows)


def expansion_prompt(
    agent_id: str,
    e_star: float,
    threshold: float,
    map_name: str,
    tried: list[tuple[str, tuple[str, ...], float]],
    worst: list[tuple[str, str, float]],
    n_new: int = N_NEW,
) -> str:
    """User prompt for one expansion: residual summary, tried hypotheses and the worst-explained episodes."""
    lines = [
        f"Agent {agent_id}. The current best hypothesis, {map_name}, explains this agent's observed episodes poorly: "
        f"median per-step negative log-likelihood {e_star:.2f} nats (threshold {threshold:.2f}).",
        "",
        "Hypotheses already in the pool, with their median per-step NLL over all observed episodes "
        "(lower is better; each has a lapse rate):",
    ]
    lines += [f"- {name}({', '.join(params)}): {nll:.2f}" for name, params, nll in tried]
    for i, (vgdl, rows, nll) in enumerate(worst, 1):
        lines += [
            "",
            f"Worst-explained episode {i} (per-step NLL {nll:.2f}). Level:",
            vgdl.strip(),
            "",
            f"Observed behaviour vs. {map_name}'s predicted action probabilities:",
            rows,
        ]
    lines += ["", f"Propose {n_new} structurally distinct hypotheses that would explain this agent's behaviour better."]
    return "\n".join(lines)


def repair_prompt(raw: dict, error: str) -> str:
    return (
        f"Your hypothesis {raw.get('name')!r} failed validation with this error:\n{error}\n\n"
        f"Its code was:\n{raw.get('code')}\n\nParameters: {json.dumps(raw.get('params', []))}\n\n"
        'Return the corrected version as {"hypotheses": [one hypothesis]} keeping the same idea.'
    )
