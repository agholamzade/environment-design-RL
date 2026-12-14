"""Safety checks and validation for LLM-written policy hypotheses.

A hypothesis is Python source defining

    def candidate_policy(level, state, carry, params) -> (logits, next_carry)

with `logits` of shape (5,) and `next_carry` of shape (4,). The source is parsed with `ast`
and rejected if it imports anything, names a dangerous builtin, touches a dunder attribute
or a JAX API that can do I/O or run host callbacks, or uses constructs a policy never needs
(classes, `with`, `try`, `async`, `global`). Accepted code runs in a namespace exposing only
`jax`, `jnp`, the tile and action constants, `solve_vi`, `manhattan_dist`, `adj_lava_mask`
and a few harmless builtins. The policy is then smoke-tested under `jit` + `vmap` on three
states at its lower, middle and upper parameter values, and over one full episode, before
it may join the hypothesis pool.
"""

import ast
import builtins
import keyword
import math
import signal
import threading
import traceback
from contextlib import contextmanager
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from src.env import minigrid_env
from src.env.minigrid_env import NUM_ACTIONS, RIGHT, UP, MiniGridEnv, level_from_ascii
from src.inference.smc import trajectory_loglik
from src.models.planning import adj_lava_mask, manhattan_dist, solve_vi
from src.models.policy import CARRY_SIZE, PolicyFamily, make_family, rollout, with_lapse

ENTRY_POINT = "candidate_policy"
ENTRY_ARGS = ("level", "state", "carry", "params")
MAX_PARAMS = 6
VALIDATION_TIMEOUT_S = 120

FORBIDDEN_NODES = (
    ast.Import,
    ast.ImportFrom,
    ast.ClassDef,
    ast.AsyncFunctionDef,
    ast.Await,
    ast.Yield,
    ast.YieldFrom,
    ast.Global,
    ast.Nonlocal,
    ast.With,
    ast.AsyncWith,
    ast.Try,
    ast.Delete,
)
FORBIDDEN_NAMES = frozenset(
    {
        "exec",
        "eval",
        "open",
        "compile",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "input",
        "breakpoint",
        "exit",
        "quit",
        "help",
        "memoryview",
        "super",
        "type",
        "object",
        "classmethod",
        "staticmethod",
        "property",
    }
)
# JAX / NumPy entry points that read or write files, run arbitrary host code or change global state.
FORBIDDEN_ATTRIBUTES = frozenset(
    {
        "load",
        "loads",
        "save",
        "savez",
        "savez_compressed",
        "loadtxt",
        "savetxt",
        "genfromtxt",
        "fromfile",
        "tofile",
        "memmap",
        "fromregex",
        "pure_callback",
        "io_callback",
        "callback",
        "debug",
        "config",
        "experimental",
        "distributed",
        "profiler",
        "host_callback",
        "make_jaxpr",
        "export",
    }
)
SAFE_BUILTINS = {
    name: getattr(builtins, name)
    for name in (
        "abs",
        "all",
        "any",
        "bool",
        "dict",
        "enumerate",
        "float",
        "int",
        "len",
        "list",
        "max",
        "min",
        "range",
        "round",
        "sum",
        "tuple",
        "zip",
        "ValueError",
    )
}
CONSTANTS = {
    name: getattr(minigrid_env, name)
    for name in (
        "FLOOR",
        "WALL",
        "GOAL",
        "KEY",
        "DOOR",
        "LAVA",
        "DECOY",
        "UP",
        "DOWN",
        "LEFT",
        "RIGHT",
        "STAY",
        "GRID_SIZE",
        "NUM_ACTIONS",
        "HORIZON",
    )
}
# Walls, a key behind a door, lava and a decoy, so the smoke test touches every tile type.
VALIDATION_LEVEL = [
    "wwwwwwwww",
    "w...w..gw",
    "w.k.w...w",
    "w...D.L.w",
    "wA..w...w",
    "w...w.c.w",
    "w.L.w...w",
    "w...w...w",
    "wwwwwwwww",
]


class SandboxError(Exception):
    """The hypothesis violates the sandbox rules or fails validation; the message is shown to the LLM."""


@dataclass(frozen=True)
class Hypothesis:
    name: str
    rationale: str
    code: str
    params: tuple[tuple[str, float, float], ...]  # (name, lower bound, upper bound)

    @classmethod
    def from_dict(cls, raw: dict) -> "Hypothesis":
        try:
            params = tuple((str(p["name"]), float(p["lo"]), float(p["hi"])) for p in raw.get("params", []))
            return cls(str(raw["name"]), str(raw.get("rationale", "")), str(raw["code"]), params)
        except (KeyError, TypeError, ValueError) as error:
            raise SandboxError(f"malformed hypothesis entry: {error!r}") from error

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "rationale": self.rationale,
            "code": self.code,
            "params": [{"name": n, "lo": lo, "hi": hi} for n, lo, hi in self.params],
        }


def check_source(code: str) -> ast.Module:
    """Parse `code` and enforce the sandbox rules and the `candidate_policy` signature."""
    try:
        tree = ast.parse(code)
    except SyntaxError as error:
        raise SandboxError(f"syntax error: {error}") from error
    for node in ast.walk(tree):
        line = getattr(node, "lineno", "?")
        if isinstance(node, FORBIDDEN_NODES):
            raise SandboxError(f"line {line}: {type(node).__name__} is not allowed")
        if isinstance(node, ast.Name) and (node.id in FORBIDDEN_NAMES or node.id.startswith("__")):
            raise SandboxError(f"line {line}: name {node.id!r} is not allowed")
        if isinstance(node, ast.Attribute) and (node.attr.startswith("__") or node.attr in FORBIDDEN_ATTRIBUTES):
            raise SandboxError(f"line {line}: attribute {node.attr!r} is not allowed")

    entries = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == ENTRY_POINT]
    if len(entries) != 1:
        raise SandboxError(f"define exactly one top-level function {ENTRY_POINT}{ENTRY_ARGS}")
    args = entries[0].args
    names = tuple(a.arg for a in args.posonlyargs + args.args)
    if names != ENTRY_ARGS or args.vararg or args.kwarg or args.kwonlyargs or args.defaults:
        raise SandboxError(f"{ENTRY_POINT} must take exactly the arguments {ENTRY_ARGS}")
    return tree


def sandbox_namespace() -> dict:
    return {
        "__builtins__": dict(SAFE_BUILTINS),
        "jax": jax,
        "jnp": jnp,
        "solve_vi": solve_vi,
        "manhattan_dist": manhattan_dist,
        "adj_lava_mask": adj_lava_mask,
        **CONSTANTS,
    }


def compile_policy(code: str):
    """`candidate_policy` from sandbox-checked `code`, executed in the restricted namespace."""
    tree = check_source(code)
    namespace = sandbox_namespace()
    exec(compile(tree, "<hypothesis>", "exec"), namespace)  # noqa: S102 (sandboxed above)
    return namespace[ENTRY_POINT]


def program_family(name: str, policy_fn, params: tuple[tuple[str, float, float], ...]) -> PolicyFamily:
    """Stateful, lapse-wrapped `PolicyFamily` around a validated `candidate_policy`.

    The level is passed through `prepare`, so work that depends only on the level and the
    parameters is loop-invariant inside rollouts and likelihood scans.
    """

    def act(level, state, carry, theta):
        logits, next_carry = policy_fn(level, state, carry, theta)
        return (
            jnp.asarray(logits, jnp.float32).reshape(NUM_ACTIONS),
            jnp.asarray(next_carry, jnp.float32).reshape(CARRY_SIZE),
        )

    bounds = {param: (lo, hi) for param, lo, hi in params}
    return with_lapse(make_family(name, bounds, lambda level, theta: level, act, stateful=True))


@contextmanager
def time_limit(seconds: int):
    """Raise `SandboxError` after `seconds` (main thread only; elsewhere no limit applies)."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def expire(signum, frame):
        raise SandboxError(f"validation timed out after {seconds} s")

    previous = signal.signal(signal.SIGALRM, expire)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def _check_params(params: tuple[tuple[str, float, float], ...]) -> None:
    if len(params) > MAX_PARAMS:
        raise SandboxError(f"at most {MAX_PARAMS} parameters, got {len(params)}")
    names = [name for name, _, _ in params]
    if len(set(names)) != len(names) or "lapse" in names:
        raise SandboxError("parameter names must be unique and must not be 'lapse' (it is added automatically)")
    for name, lo, hi in params:
        if not name.isidentifier() or keyword.iskeyword(name):
            raise SandboxError(f"parameter name {name!r} is not a valid identifier")
        if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
            raise SandboxError(f"parameter {name!r} needs finite bounds with lo < hi, got [{lo}, {hi}]")


def _format_error(error: Exception) -> str:
    """The exception and the hypothesis lines it passed through, for the repair prompt."""
    frames = [f for f in traceback.extract_tb(error.__traceback__) if f.filename == "<hypothesis>"]
    where = "".join(f"at hypothesis line {f.lineno} (in {f.name})\n" for f in frames[-3:])
    return (where + "".join(traceback.format_exception_only(type(error), error))).strip()


def validate(hypothesis: Hypothesis, name: str | None = None) -> PolicyFamily:
    """Compile and smoke-test `hypothesis`; return its pool family or raise `SandboxError`."""
    _check_params(hypothesis.params)
    with time_limit(VALIDATION_TIMEOUT_S):
        try:
            policy = compile_policy(hypothesis.code)
            level = level_from_ascii(VALIDATION_LEVEL)
            env = MiniGridEnv()
            _, state = env.reset_to_level(level)
            states = [state]
            for action in (UP, RIGHT):
                states.append(env.step_env(jax.random.key(0), states[-1], action, env.default_params)[1])
            states = jax.tree.map(lambda *xs: jnp.stack(xs), *states)
            carries = jnp.zeros((3, CARRY_SIZE), jnp.float32)
            lo = np.array([p[1] for p in hypothesis.params], np.float32)
            hi = np.array([p[2] for p in hypothesis.params], np.float32)
            thetas = jnp.asarray(np.stack([lo, (lo + hi) / 2, hi]))

            def call(s, c, theta):
                out = policy(level, s, c, theta)
                if not (isinstance(out, tuple) and len(out) == 2):
                    raise SandboxError(f"{ENTRY_POINT} must return a (logits, next_carry) tuple")
                return out

            per_state = jax.vmap(call, in_axes=(0, 0, None))
            logits, next_carry = jax.jit(jax.vmap(per_state, in_axes=(None, None, 0)))(states, carries, thetas)
            if logits.shape != (3, 3, NUM_ACTIONS) or next_carry.shape != (3, 3, CARRY_SIZE):
                raise SandboxError(
                    f"expected logits of shape ({NUM_ACTIONS},) and next_carry of shape ({CARRY_SIZE},), "
                    f"got {logits.shape[2:]} and {next_carry.shape[2:]}"
                )
            if not (np.isfinite(np.asarray(logits)).all() and np.isfinite(np.asarray(next_carry)).all()):
                raise SandboxError("logits or next_carry contain NaN or inf for some state or parameter value")

            family = program_family(name or hypothesis.name, policy, hypothesis.params)
            theta = jnp.concatenate([thetas[1], jnp.array([0.05])])
            trajectory = rollout(family, theta, level, jax.random.key(1))
            if not np.isfinite(float(trajectory_loglik(family, theta, trajectory))):
                raise SandboxError("log-likelihood of a full episode is not finite")
            if not {int(a) for a in np.asarray(trajectory.actions)} <= set(range(NUM_ACTIONS)):
                raise SandboxError("rollout produced invalid actions")
        except SandboxError:
            raise
        except Exception as error:  # noqa: BLE001 (any failure is reported back to the LLM)
            raise SandboxError(_format_error(error)) from error
    return family
