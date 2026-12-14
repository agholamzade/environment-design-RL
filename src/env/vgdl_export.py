"""Serialize a MiniGrid level as a VGDL game description followed by its ASCII map."""

from src.env.minigrid_env import (
    AGENT_CHAR,
    DECOY,
    DOOR,
    FLOOR,
    GOAL,
    HORIZON,
    KEY,
    LAVA,
    REWARD_DECOY,
    REWARD_GOAL,
    REWARD_LAVA,
    REWARD_STEP,
    TILE_CHARS,
    WALL,
    Level,
    level_to_ascii,
)

SPRITE_NAMES = {FLOOR: "floor", WALL: "wall", GOAL: "goal", KEY: "key", DOOR: "door", LAVA: "lava", DECOY: "decoy"}

_LEVEL_MAPPING = "\n".join(
    [f"        {TILE_CHARS[tile]} > {name}" for tile, name in SPRITE_NAMES.items()]
    + [f"        {AGENT_CHAR} > floor avatar"]
)

_GAME = f"""\
# Actions: UP, DOWN, LEFT, RIGHT, NIL (stay). Every non-terminal step scores {REWARD_STEP}.
BasicGame
    SpriteSet
        floor > Immovable
        wall > Immovable
        goal > Immovable
        key > Resource limit=1
        door > Immovable
        lava > Immovable
        decoy > Immovable
        avatar > MovingAvatar
    InteractionSet
        avatar wall > stepBack
        door avatar > killIfOtherHasMore resource=key limit=0
        avatar door > stepBack
        key avatar > collectResource
        decoy avatar > killSprite scoreChange={REWARD_DECOY}
        goal avatar > killSprite scoreChange={REWARD_GOAL}
        avatar lava > killSprite scoreChange={REWARD_LAVA}
    TerminationSet
        SpriteCounter stype=goal limit=0 win=True
        SpriteCounter stype=avatar limit=0 win=False
        Timeout limit={HORIZON} win=False
    LevelMapping
{_LEVEL_MAPPING}
"""


def level_to_vgdl(level: Level) -> str:
    """Deterministic VGDL text: SpriteSet, InteractionSet, TerminationSet, LevelMapping, then the map."""
    return _GAME + "\n# Level (row 0 is the top)\n" + "\n".join(level_to_ascii(level)) + "\n"
