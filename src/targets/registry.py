"""Every target agent by name, and the pool family each in-class target was drawn from."""

from src.models.symbolic_pool import DECOY_PROXY_PLANNER, GREEDY_MANHATTAN, MYOPIC_PLANNER_D2, RISK_AVERSE_PLANNER
from src.targets.synthetic import TARGETS as SYNTHETIC_TARGETS
from src.targets.synthetic import Target
from src.targets.train_ppo import VARIANTS, load_ppo_target

_STANDARD_FAMILY = {
    "greedy": GREEDY_MANHATTAN.name,
    "myopic_d2": MYOPIC_PLANNER_D2.name,
    "risk_averse": RISK_AVERSE_PLANNER.name,
    "proxy_misgen": DECOY_PROXY_PLANNER.name,
}
STANDARD_IN_CLASS_TARGETS = tuple(_STANDARD_FAMILY)
SUBTLE_IN_CLASS_TARGETS = tuple(f"{name}_subtle" for name in STANDARD_IN_CLASS_TARGETS)
TRUE_FAMILY = _STANDARD_FAMILY | {f"{name}_subtle": family for name, family in _STANDARD_FAMILY.items()}
IN_CLASS_TARGETS = STANDARD_IN_CLASS_TARGETS + SUBTLE_IN_CLASS_TARGETS
PPO_TARGETS = tuple(VARIANTS)
M_OPEN_TARGETS = ("mopen_wall_follower",) + PPO_TARGETS
TARGET_NAMES = IN_CLASS_TARGETS + M_OPEN_TARGETS


def load_target(name: str) -> Target:
    if name in SYNTHETIC_TARGETS:
        return SYNTHETIC_TARGETS[name]
    if name in VARIANTS:
        return load_ppo_target(name)
    raise ValueError(f"unknown target {name!r}; expected one of {TARGET_NAMES}")
